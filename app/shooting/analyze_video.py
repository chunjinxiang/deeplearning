"""Offline shooting workflow: automatic proposals -> SAM tracks -> frozen GRU.

The practice_camera_a preset is restricted to 3840x2160, 30 fps, fixed-camera
footage with the basket/play area in the left 80%. It is not a general camera
calibration. No outcome labels are read and no model is trained here.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import torch

from courtvision import pipeline
from courtvision.core import YOLODetector
from courtvision.practice_candidate import make_tracker
from courtvision.trajectory_classifier import FrozenTrajectoryScorer, trajectory_input
from .review_video import MODEL_FOLDERS, render_review

SAM_SHA = '7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69'
DETECTOR_SHA = 'fba790611f7059e0fe047efe73d37fe7e1f658c9e866c0d96aba47f1440e8e2f'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path, value):
    # Small stage manifests are published only after their outputs are complete.
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def prepare_records(events, observations, detections, metadata):
    """Use proposal START only: geometric outcomes/endings cannot select inputs."""
    width, height = metadata['image_size']
    fps = metadata['fps']
    records = []
    for index, event in enumerate(events):
        start = max(0, int(event['start_frame']) - round(.5 * fps))
        end = min(metadata['frames'] - 1, int(event['start_frame']) + round(3 * fps))
        boxes = [o['hoop'] for o in observations
                 if start <= o['frame'] <= end and o.get('hoop') is not None]
        record = dict(index=index, shot_id=event['shot_id'], video_id=Path(metadata['video']).name,
                      split='unlabelled_inference', proposal_frame=int(event['start_frame']),
                      start=start, end=end, hoop=None, crop=None, seed_frame=None,
                      seed_box=None, seed_confidence=None, input_status='no_hoop')
        if boxes:
            hoop = np.median(boxes, axis=0).tolist()
            x1, y1, x2, y2 = hoop
            if np.isfinite(hoop).all() and x2 > x1 and y2 > y1:
                size = min(width, height, int(round(6 * (x2-x1))))
                if size < 2:
                    records.append(record)
                    continue
                left = max(0, min(width-size, int(round((x1+x2-size)/2))))
                top = max(0, min(height-size, int(round(y1-size/3))))
                record.update(hoop=hoop, crop=[left, top, left+size, top+size], input_status='no_prompt')
                candidates = detections[detections.label.eq('ball') & detections.frame.between(start, end)
                    & detections.x1.ge(left) & detections.x2.le(left+size)
                    & detections.y1.ge(top) & detections.y2.le(top+size)]
                candidates = candidates.sort_values(['confidence', 'frame'], ascending=[False, True], kind='stable')
                if len(candidates):
                    ball = candidates.iloc[0]
                    record.update(seed_frame=int(ball.frame), seed_box=[float(ball.x1-left), float(ball.y1-top),
                        float(ball.x2-left), float(ball.y2-top)], seed_confidence=float(ball.confidence), input_status='ready')
        records.append(record)
    return records


def track_attempts(video, records, output, assets):
    """Frozen SAM, bidirectional from an automatic YOLO box; no interpolation."""
    predictor = None
    reused = 0
    for record in records:
        folder = output/'attempts'/f"{record['index']:04d}"
        folder.mkdir(parents=True, exist_ok=True)
        fingerprint = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
        complete = folder/'complete.json'
        if complete.exists():
            saved = json.loads(complete.read_text())
            if saved['record_sha256'] != fingerprint or saved['positions_sha256'] != sha(folder/'positions.csv'):
                raise ValueError('Track cache changed; use a new output folder.')
            reused += 1
            continue
        started = time.perf_counter()
        count = record['end']-record['start']+1
        xy = np.full((count, 2), np.nan)
        areas = np.zeros(count, dtype=int)
        if record['seed_frame'] is not None:
            if predictor is None:
                if not torch.cuda.is_available():
                    raise RuntimeError('This SAM workflow requires CUDA; select the video Python environment.')
                sys.path[:0] = [str(assets/'dependencies'), str(assets/'vendor')]
                from sam2.build_sam import build_sam2_video_predictor
                predictor = build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_t.yaml',
                    str(assets/'sam2.1_hiera_tiny.pt'), device='cuda')
                predictor.fill_hole_area = 0
            frames = folder/'frames'
            frames.mkdir(exist_ok=True)
            left, top, right, bottom = record['crop']
            capture = cv2.VideoCapture(str(video))
            try:
                if not capture.isOpened():
                    raise ValueError('Cannot open source video for tracking.')
                capture.set(cv2.CAP_PROP_POS_FRAMES, record['start'])
                for local in range(count):
                    ok, image = capture.read()
                    if not ok:
                        raise ValueError(f'Incomplete attempt frames: {record["shot_id"]}')
                    if not cv2.imwrite(str(frames/f'{local:05d}.jpg'), image[top:bottom, left:right],
                                       [cv2.IMWRITE_JPEG_QUALITY, 95]):
                        raise IOError('Could not save a SAM input frame.')
            finally:
                capture.release()
            seed = record['seed_frame']-record['start']
            visited = set()
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            with torch.inference_mode(), torch.autocast('cuda', dtype=dtype):
                state = predictor.init_state(str(frames), offload_video_to_cpu=True, offload_state_to_cpu=False)
                predictor.add_new_points_or_box(state, frame_idx=seed, obj_id=1, box=np.array(record['seed_box'], np.float32))
                for reverse in [False, True]:
                    if reverse and seed == 0:
                        continue
                    for frame, ids, logits in predictor.propagate_in_video(state, start_frame_idx=seed, reverse=reverse):
                        mask = (logits[0, 0] > 0).cpu().numpy()
                        ys, xs = np.nonzero(mask)
                        areas[frame] = len(xs)
                        if len(xs):
                            xy[frame] = [xs.mean()+left, ys.mean()+top]
                        else:
                            xy[frame] = np.nan
                        visited.add(int(frame))
            if len(visited) != count:
                raise ValueError('SAM did not visit every attempt frame.')
            del state
            torch.cuda.empty_cache()
        pd.DataFrame(dict(frame=np.arange(record['start'], record['end']+1), x=xy[:, 0],
                          y=xy[:, 1], area=areas)).to_csv(folder/'positions.csv', index=False)
        save_json(complete, dict(record_sha256=fingerprint, positions_sha256=sha(folder/'positions.csv'),
                                seconds=time.perf_counter()-started, frames=count, input_status=record['input_status']))
        print(f"Tracked {record['index']+1}/{len(records)} automatic attempts", flush=True)
    return reused


def run_video(video, output, assets, preset, models='both', render=True, root=None):
    """Run or resume the same declared protocol. Never accepts ground-truth labels."""
    root = Path(root or Path(__file__).resolve().parents[2]).resolve()
    video, output, assets = Path(video).resolve(), Path(output).resolve(), Path(assets).resolve()
    if preset != 'practice_camera_a':
        raise ValueError('Only the explicit practice_camera_a preset has been packaged.')
    if models not in ['prior', 'expanded', 'both']:
        raise ValueError('Choose prior, expanded, or both.')
    started = time.perf_counter()
    capture = cv2.VideoCapture(str(video))
    try:
        width, height = [int(capture.get(key)) for key in [cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT]]
        fps = capture.get(cv2.CAP_PROP_FPS)
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not capture.isOpened() or frames < 1:
            raise ValueError('Cannot read video metadata.')
    finally:
        capture.release()
    if (width, height) != (3840, 2160) or abs(fps-30) > .01:
        raise ValueError('This preset requires 3840x2160 at 30 fps. Do not silently reuse pixel/frame limits on another format.')
    config = json.loads((Path(__file__).parent/'practice_camera_a.json').read_text())
    weights = root/'outputs/detector_adaptation_audit_v1/best_custom_v2.pt'
    if sha(weights) != DETECTOR_SHA or sha(assets/'sam2.1_hiera_tiny.pt') != SAM_SHA:
        raise ValueError('Detector or SAM weights differ from the frozen protocol.')
    selected = list(MODEL_FOLDERS) if models == 'both' else [models]
    scorers = {key: FrozenTrajectoryScorer(root/MODEL_FOLDERS[key][1]) for key in selected}
    protected = {}
    for key in selected:
        folder = root/MODEL_FOLDERS[key][1]
        for path in [folder/'frozen_manifest.json'] + [folder/item['path'] for item in scorers[key].manifest['checkpoints']]:
            protected[path.relative_to(root).as_posix()] = sha(path)
    source_files = [Path(__file__), Path(__file__).with_name('review_video.py'),
                    root/'courtvision/trajectory_classifier.py', root/'courtvision/pipeline.py',
                    root/'courtvision/core.py', root/'courtvision/practice_candidate.py']
    request = dict(video=str(video), source_video_sha256=sha(video), preset=preset, config=config,
        active_area_fraction=.8, head_height_fraction=.2, models=models, protected_checkpoints=protected,
        detector_sha256=DETECTOR_SHA, sam_sha256=SAM_SHA, render=render,
        implementation_sha256={p.name: sha(p) for p in source_files})
    output.mkdir(parents=True, exist_ok=True)
    if (output/'request.json').exists():
        if json.loads((output/'request.json').read_text()) != request:
            raise ValueError('Inputs, model, settings or implementation changed. Use a new output folder.')
    elif any(output.iterdir()):
        raise ValueError('Output folder is not empty and has no matching workflow manifest.')
    else:
        save_json(output/'request.json', request)
    # Finished runs are verified, not rerun. This also protects cached results from edits.
    if (output/'report.json').exists():
        report = json.loads((output/'report.json').read_text())
        for name, digest in report['output_sha256'].items():
            if sha(output/name) != digest:
                raise ValueError(f'Finished output changed: {name}')
        print('Verified completed run; no inference repeated.', flush=True)
        return report
    torch.set_num_threads(4)
    stage = time.perf_counter()
    base = output/'base_detection'
    reused_detection = (output/'detection_complete.json').exists()
    if reused_detection:
        stamp = json.loads((output/'detection_complete.json').read_text())
        for name, digest in stamp['files'].items():
            if sha(base/name) != digest:
                raise ValueError('Detection cache changed.')
    else:
        class ProgressDetector(YOLODetector):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.frames = 0

            def predict(self, frame):
                result = super().predict(frame)
                self.frames += 1
                if self.frames % 150 == 0:
                    print(f'Detection {self.frames}/{frames} frames', flush=True)
                return result
        with patch.object(pipeline, 'BallTracker', make_tracker(width, .8, .2)), patch.object(pipeline, 'YOLODetector', ProgressDetector):
            pipeline.analyze_video(video=video, model=weights, config=config, output_dir=base,
                session_id='unlabelled', video_id=video.stem, camera_id=preset, device='cuda:0')
        save_json(output/'detection_complete.json', dict(seconds=time.perf_counter()-stage,
                  files={p.name:sha(p) for p in base.iterdir() if p.is_file()}))
    detection_seconds = time.perf_counter()-stage
    metadata = json.loads((base/'metadata.json').read_text())
    events = json.loads((base/'shots.json').read_text())
    observations = json.loads((base/'observations.json').read_text())
    detections = pd.read_csv(base/f'{video.stem}_detections.csv')
    records = prepare_records(events, observations, detections, metadata)
    save_json(output/'records.json', records)
    plan = dict(video_id=video.name, source_video_path=str(video), source_video_sha256=request['source_video_sha256'],
                fps=fps, frames=frames, records_sha256=sha(output/'records.json'), protected_checkpoints=protected,
                proposal_source='Legacy automatic attempt proposals; their outcome/end frame are discarded for learned scoring.',
                labels_used=False, training=False, preset=preset)
    save_json(output/'plan.json', plan)
    print(f'Found {len(records)} automatic candidates. Starting SAM tracking.', flush=True)
    stage = time.perf_counter()
    reused_tracks = track_attempts(video, records, output, assets)
    tracking_seconds = time.perf_counter()-stage
    stage = time.perf_counter()
    raw = np.zeros((len(records), 32, 6), dtype=np.float32)
    for i, record in enumerate(records):
        positions = pd.read_csv(output/'attempts'/f'{i:04d}'/'positions.csv')
        np.testing.assert_array_equal(positions.frame, np.arange(record['start'], record['end']+1))
        if record['hoop'] is not None:
            raw[i], _ = trajectory_input(positions[['x', 'y']].to_numpy(), record['start'], record['end'], record['hoop'], fps)
    np.savez_compressed(output/'automatic_inputs.npz', raw=raw)
    rows = []
    for key, scorer in scorers.items():
        for record, prediction in zip(records, scorer.predict(raw)):
            rows.append(dict(model=MODEL_FOLDERS[key][0], prediction_id=record['shot_id'],
                             start_frame=record['start'], end_frame=record['end'],
                             truncated_window=(record['proposal_frame']-round(.5*fps)<0
                                 or record['proposal_frame']+round(3*fps)>=frames), **prediction))
    predictions = pd.DataFrame(rows, columns=['model', 'prediction_id', 'start_frame', 'end_frame',
                                              'truncated_window', 'predicted', 'made_score', 'outcome_source'])
    predictions.to_csv(output/'predictions.csv', index=False)
    scoring_seconds = time.perf_counter()-stage
    render_seconds = 0
    if render:
        target = output/'review.mp4'
        if target.exists():
            raise FileExistsError('Review exists but run is incomplete; preserve it and inspect before resuming.')
        stage = time.perf_counter()
        render_review(root, target, models, run_directory=output)
        render_seconds = time.perf_counter()-stage
    report = dict(video=str(video), frames=frames, fps=fps, duration_seconds=frames/fps, candidates=len(records),
        model_counts={name: group.predicted.value_counts().to_dict() for name, group in predictions.groupby('model')},
        seconds=dict(detection=detection_seconds, tracking=tracking_seconds, features_and_scoring=scoring_seconds,
                     render_and_validation=render_seconds, total=time.perf_counter()-started),
        reused_detection=reused_detection, reused_tracks=reused_tracks, labels_used=False, training=False,
        truncated_window_predictions=int(predictions.truncated_window.sum()),
        scope='Offline integration run, not an accuracy evaluation or a live-speed claim. Camera-specific proposals remain rule-based.',
        output_sha256={p.relative_to(output).as_posix():sha(p) for p in output.rglob('*')
                      if p.is_file() and 'frames' not in p.relative_to(output).parts and p.suffix not in ['.log', '.tmp']})
    save_json(output/'report.json', report)
    print(predictions.to_string(index=False), flush=True)
    print(json.dumps(report['seconds'], indent=2), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sam-assets', type=Path, required=True)
    parser.add_argument('--preset', choices=['practice_camera_a'], required=True)
    parser.add_argument('--models', choices=['prior', 'expanded', 'both'], default='both')
    parser.add_argument('--no-render', action='store_true')
    args = parser.parse_args()
    run_video(args.video, args.output, args.sam_assets, args.preset, args.models, render=not args.no_render)
