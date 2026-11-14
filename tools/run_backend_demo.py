"""Headless integration demo; reviewed Court A fixture, no training or label edits."""
import argparse
import base64
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import cv2
import jsonschema
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from courtvision.backend import CourtVisionService
from courtvision.backend.contracts import FRAME_RESULT_SCHEMA
from courtvision.video_paths import resolve_video_path
from courtvision.court_registration_v2.core import read_json, write_json, digest
from courtvision.court_registration_v2.video_tracking import NAMES

ANCHOR = ROOT / 'data/court_registration_v2/annotations/img_7e6dd54e9e1526bb877c.json'
PERMISSION = ROOT / 'data/court_registration_v2/provenance/court_a_user_attestation_20261109.json'


def render(frame, result):
    """Two panels: original camera pixels and explicit unitless paint coordinates."""
    height, width = frame.shape[:2]
    left = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
    right = np.full((540, 540, 3), (27, 32, 34), np.uint8)
    scale = np.array([960 / width, 540 / height])
    cv2.rectangle(left, (0, 0), (960, 65), (20, 20, 20), -1)
    status = result['registration']['status']
    cv2.putText(left, f"Frame {result['frame_index']} | {status}", (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
    cv2.putText(left, 'Numbers = detections in THIS frame, not persistent player IDs', (12, 51),
                cv2.FONT_HERSHEY_SIMPLEX, .48, (230, 230, 230), 1)
    cv2.putText(right, 'LOCAL PAINT: UNITLESS', (18, 27), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
    cv2.putText(right, 'No verified metric dimensions / full-court map', (18, 51), cv2.FONT_HERSHEY_SIMPLEX, .47, (210, 210, 210), 1)
    def canvas(p):
        return tuple(np.rint([160 + 210*p[0], 440 - 200*p[1]]).astype(int))
    if result['registration']['valid']:
        corners = np.asarray(result['registration']['paint_corners']) * scale
        cv2.polylines(left, [np.rint(corners[[0, 2, 3, 1]]).astype(np.int32)], True, (30, 235, 235), 2)
        for tag, p in zip(['B0', 'B1', 'F0', 'F1'], corners):
            cv2.circle(left, tuple(np.rint(p).astype(int)), 5, (30, 235, 235), -1)
            cv2.putText(left, tag, tuple(np.rint(p + [6, -8]).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, .5, (30, 235, 235), 2)
        cv2.rectangle(right, canvas([0, 1]), canvas([1, 0]), (150, 90, 40), -1)
        cv2.rectangle(right, canvas([0, 1]), canvas([1, 0]), (30, 235, 235), 2)
        cv2.putText(right, 'free throw v=1', (185, 229), cv2.FONT_HERSHEY_SIMPLEX, .5, (230, 230, 230), 1)
        cv2.putText(right, 'baseline v=0', (190, 461), cv2.FONT_HERSHEY_SIMPLEX, .5, (230, 230, 230), 1)
        cv2.putText(right, 'side_0   -- u -->   side_1', (145, 490), cv2.FONT_HERSHEY_SIMPLEX, .5, (230, 230, 230), 1)
    else:
        cv2.putText(right, 'STOP: REINITIALIZE', (55, 270), cv2.FONT_HERSHEY_SIMPLEX, .85, (40, 50, 255), 2)
    for index, player in enumerate(result['players']):
        if player['xyxy'] is None:
            continue
        mapped = player['court_xy'] is not None
        color = (80, 245, 70) if mapped else (40, 60, 240)
        box = (np.array(player['xyxy']) * np.tile(scale, 2)).astype(int)
        cv2.rectangle(left, tuple(box[:2]), tuple(box[2:]), color, 2)
        foot = tuple(np.rint(np.array(player['footpoint'])*scale).astype(int))
        cv2.circle(left, foot, 5, color, -1)
        cv2.putText(left, f"d{index}: {player['confidence']:.2f}", tuple(box[:2]+[0, -8]),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, color, 2)
        if mapped:
            point = canvas(player['court_xy'])
            cv2.circle(right, point, 7, color, -1)
            cv2.putText(right, f'd{index}', (point[0]+9, point[1]-9), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1)
    return np.hstack([left, right])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', default='IMG_3110.MOV')
    parser.add_argument('--end-frame', type=int, default=150)
    parser.add_argument('--weights', type=Path, help='Explicit existing person/player checkpoint; never downloaded')
    parser.add_argument('--output', type=Path, default=ROOT/'outputs'/('backend_demo_'+datetime.now().strftime('%Y%m%d_%H%M%S')))
    args = parser.parse_args()
    if not 0 <= args.end_frame <= 150:
        raise ValueError('This short reviewed-anchor integration demo supports frames 0..150.')
    # The demo is deliberately restricted to this authorized source, not stock/held-out video.
    if Path(args.video).name != 'IMG_3110.MOV':
        raise ValueError('Use the general service for other authorized inputs; this fixture belongs only to IMG_3110.MOV.')
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(4)
    if args.weights:
        import torch
        torch.set_num_threads(4)
    permission = read_json(PERMISSION)
    if permission['usage_status'] != 'cleared':
        raise ValueError('Court A permission record is not cleared.')
    seed = read_json(ANCHOR)
    if seed['review_status'] != 'reviewed' or not seed['reviewer'] or seed['orientation']['confirmed'] is not True:
        raise ValueError('Anchor must be independently reviewed with confirmed orientation.')
    points = {}
    for name in NAMES:
        feature = seed['features']['end_0.'+name]
        if feature['state'] != 'visible' or feature['confirmed'] is not True or len(feature['pixels']) != 1:
            raise ValueError('Anchor corner is not visible and confirmed: '+name)
        x, y = feature['pixels'][0]; points[name] = dict(x=x, y=y, visibility='visible')
    orientation = dict(visible_end='end_0', end_anchor=seed['orientation']['end_0_anchor'],
        side_0_anchor=seed['orientation']['side_0_anchor'],
        side_1_anchor='background wall/greenery side; opposite confirmed side_0 venue anchor')
    service = CourtVisionService(output/'service', player_weights=args.weights)
    started = time.perf_counter()
    try:
        session = service.create_session(args.video); sid = session['session_id']
        source = session['video']; expected = seed['image']['source']['video_sha256']
        evidence = [r for r in permission['source_checks'] if r['recording_id']=='IMG_3110.MOV']
        if source['video_sha256'] != expected or not evidence or evidence[0]['sha256'] != expected:
            raise ValueError('Selected video differs from authorized reviewed fixture.')
        native = service.get_frame(sid, 0, max_width=None)
        if [native['image']['original_width'], native['image']['original_height']] != [seed['image']['width'], seed['image']['height']]:
            raise ValueError('Native grid differs from annotation grid.')
        preview = service.preview_calibration(sid, 0, points, orientation)
        (output/'calibration_preview.jpg').write_bytes(base64.b64decode(preview['overlay_image']['base64']))
        confirmed = service.confirm_calibration(sid, preview_id=preview['preview_id'],
            reviewer=seed['reviewer']+' (existing reviewed anchor fixture)', orientation_confirmed=True)
        saved = service.save_calibration(sid)
        write_json(output/'requests.json', dict(create_session=dict(video_source=args.video),
            preview=dict(frame_index=0, four_points=points, orientation=orientation),
            confirm=dict(preview_id=preview['preview_id'],reviewer=seed['reviewer'],orientation_confirmed=True),
            process=dict(end_frame=args.end_frame)))
        write_json(output/'session.json', session)
        write_json(output/'frame_result.schema.json', FRAME_RESULT_SCHEMA)
        print(f"Processing native {source['width']}x{source['height']} frames 0..{args.end_frame}; detector={session['detector_configured']}", flush=True)
        service.process_video(sid, end_frame=args.end_frame, background=True)
        while True:
            run = service.get_session(sid)['processing']
            print(f"{run['status']}: {run['processed_frames']}/{args.end_frame+1} frames", flush=True)
            if run['status'] not in {'queued', 'processing'}: break
            time.sleep(5)
        capture = cv2.VideoCapture(str(resolve_video_path(args.video)))
        writer = cv2.VideoWriter(str(output/'court_players_demo.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), source['fps'], (1500, 540))
        if not writer.isOpened(): raise RuntimeError('Demo video encoder unavailable')
        mapped = Counter(); rejection = Counter(); detector = Counter(); snapshots = []
        schema = jsonschema.Draft202012Validator(FRAME_RESULT_SCHEMA)
        selected = {0, min(60, run['last_processed_frame']), run['last_processed_frame']}
        try:
            with (output/'frame_results.jsonl').open('x', encoding='utf-8') as stream:
                for index in range(run['processed_frames']):
                    ok, frame = capture.read()
                    if not ok: raise RuntimeError('Demo render decode failed')
                    result = service.get_frame_results(sid, index); schema.validate(result)
                    stream.write(json.dumps(result, allow_nan=False)+'\n')
                    detector[result['detection']['status']] += 1
                    for player in result['players']:
                        mapped[player['mapping_status']] += 1; rejection.update(player['reasons'])
                    shown = render(frame, result); writer.write(shown)
                    if index in selected:
                        cv2.imwrite(str(output/f'frame_{index:06d}.jpg'), shown); snapshots.append(shown)
                        write_json(output/f'frame_{index:06d}.json', result)
        finally:
            capture.release(); writer.release()
        if snapshots: cv2.imwrite(str(output/'contact_sheet.jpg'), np.vstack(snapshots))
        summary = dict(purpose='Backend integration test; not a new independent accuracy evaluation',
            run=run, source=source, anchor_annotation=str(ANCHOR.relative_to(ROOT)), anchor_sha256=digest(ANCHOR),
            permission_evidence=str(PERMISSION.relative_to(ROOT)), saved_calibration=saved,
            detector_weights=None if args.weights is None else str(args.weights),
            detector_weights_sha256=getattr(service.detector, 'sha256', None),
            detection_frame_statuses=dict(detector), player_detection_observations=sum(mapped.values()),
            player_mapping_statuses=dict(mapped), rejection_reasons=dict(rejection),
            stable_player_ids=False, schema_validated_frames=run['processed_frames'],
            elapsed_seconds=time.perf_counter()-started,
            prior_independent_accuracy_evidence='outputs/court_registration_v2/research_registration_baseline_20261109/video_tracking/summary.json',
            limitations=['Unitless projective paint coordinates only.', 'BBox bottom-center is an approximate footpoint.',
                         'Frame-local detection counts are not unique players.', 'No live-camera verification.'])
        write_json(output/'summary.json', summary)
        print(json.dumps({k:summary[k] for k in ['player_detection_observations','player_mapping_statuses','rejection_reasons','schema_validated_frames','elapsed_seconds']}, indent=2))
        print('Artifacts: '+str(output))
    finally:
        service.close()


if __name__ == '__main__':
    main()
