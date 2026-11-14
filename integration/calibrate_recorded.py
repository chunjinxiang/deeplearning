"""Replay confirmed paint calibration and join six existing release estimates.

No detector/model inference or training. The court teammate's unmodified
registration/identity/position logic receives cached native-pixel player boxes.
Run: python -m integration.calibrate_recorded
"""
from pathlib import Path
import argparse
import hashlib
import json
import time

import cv2
import numpy as np
import pandas as pd

from courtvision.backend.service import CourtVisionService
from courtvision.backend.detection import UnavailableDetector
from courtvision.backend.contracts import COORDINATES, BackendError
from courtvision.backend.shots import ShotContext
from integration.bridge import join_recorded, tick_to_source_frame
from integration.release_matching import match_release

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/integration_court_release_v1'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument('--calibration', default='integration/calibration_practice_v1.json')
    parser.add_argument('--output', default='outputs/integration_court_release_v1')
    args = parser.parse_args()
    OUT = ROOT / args.output
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'report.json').exists():
        for path, wanted in read(OUT / 'inputs.json').items():
            assert digest(ROOT / path) == wanted, f'Changed input: {path}; use a new output version.'
        for path, wanted in read(ROOT / 'outputs/integration_recorded_v1/shooting_verification.json')['protected_assets'].items():
            assert digest(ROOT / path) == wanted, path
        print('Completed run already exists; view its report instead of overwriting it.')
        return
    reviewed = read(ROOT / args.calibration)
    assert reviewed['confirmed'] is True, 'Confirm the actual court corners first.'
    replay = ROOT / 'outputs/live_development_replay_v1'
    old = ROOT / 'outputs/integration_recorded_v1'
    protocol = read(replay / 'protocol.json')
    complete = read(replay / 'complete.json')
    for name in ['protocol.json', 'all_frames_events.json']:
        assert digest(replay / name) == complete['files'][name]
    video = ROOT / reviewed['source_video']
    assert digest(video) == reviewed['source_sha256'] == protocol['video_sha256']
    assert reviewed['source_size'] == protocol['source_size']
    protected = read(old / 'shooting_verification.json')['protected_assets']
    for path, wanted in protected.items():
        assert digest(ROOT / path) == wanted, path
    events = read(replay / 'all_frames_events.json')[:6]
    poses = read(old / 'pose_sidecar.json')
    events = [e for e in events if tick_to_source_frame(e['start_tick'], protocol['source_fps']) >= reviewed['reference_frame']]
    poses = dict(poses, events=[p for p in poses['events'] if p['shot_id'] in {e['prediction_id'] for e in events}])
    assert {p['shot_id'] for p in poses['events']} == {e['prediction_id'] for e in events}
    end = max(tick_to_source_frame(e['emitted_tick'], protocol['source_fps']) for e in events)
    # Native-coordinate conversion is essential: cache boxes are 1280x720,
    # whereas pose boxes and the court service use the original 3840x2160.
    scale = np.array(protocol['source_size']) / np.array(protocol['replay_size'])
    external = {}
    with (replay / 'detections.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            frame = row['source_frame']
            if reviewed['reference_frame'] <= frame <= end:
                assert frame not in external, 'Duplicate source frame.'
                external[frame] = [dict(xyxy=(np.array(d['xyxy']) * np.tile(scale, 2)).tolist(),
                                        confidence=d['confidence'], player_id=None)
                                   for d in row['detections'] if d['label'] == 'player']
    assert set(external) == set(range(reviewed['reference_frame'], end + 1)), 'Missing cached frame; do not invent empty detections.'
    input_paths = [ROOT / args.calibration, replay / 'detections.jsonl',
                   old / 'pose_sidecar.json', replay / 'all_frames_events.json']
    input_paths += sorted((old / 'pose_keypoints').glob('all_frames_00[1-6].npz'))
    inputs = {str(p.relative_to(ROOT)): digest(p) for p in input_paths}
    save(OUT / 'inputs.json', inputs)
    service = CourtVisionService(OUT / 'backend', detector=UnavailableDetector('Cached detections only.'))
    try:
        session = service.create_session(video)
        sid = session['session_id']
        preview = service.preview_calibration(sid, reviewed['reference_frame'], reviewed['points'])
        service.confirm_calibration(sid, preview_id=preview['preview_id'], orientation_confirmed=True,
                                    reviewer=reviewed['reviewer'])
        service.save_calibration(sid)
        total = end - reviewed['reference_frame'] + 1
        print(f'Replaying {total} consecutive frames with cached player detections; no inference.', flush=True)
        service.process_video(sid, end_frame=end, external_detections=external, background=True)
        last = -1
        while True:
            run = service.get_session(sid)['processing']
            if run['processed_frames'] // 100 != last:
                print(f"Court frames: {run['processed_frames']}/{total}", flush=True)
                last = run['processed_frames'] // 100
            if run['status'] not in {'queued', 'processing'}:
                break
            time.sleep(1)
        save(OUT / 'processing.json', run)
        if run['status'] not in {'completed', 'reinitialization_required'}:
            raise RuntimeError(f"Court replay stopped safely: {run['status']}; {run.get('error')}")
        # Outcomes come from the complete saved shooting replay. Court evidence
        # is allowed to cover only a prefix. Do not import later outcomes into
        # the service's shorter processed run or pretend missing frames ran.
        def available_result(frame):
            try:
                return service.get_frame_results(sid, frame)
            except BackendError as exc:
                if exc.code != 'frame_not_processed':
                    raise
                return dict(frame_index=frame, registration=dict(valid=False,
                            reasons=['not_processed_after_registration_stop']), players=[])
        context = ShotContext(service._session(sid).video, reviewed['reference_frame'], end,
                              available_result, session_id=sid, run_id=run['run_id'])
        associations = {}
        release_rows = {}
        for p in poses['events']:
            with np.load(old / 'pose_keypoints' / (p['shot_id'] + '.npz'), allow_pickle=False) as z:
                boxes = {int(f): b for f, b in zip(z['frame_indices'], z['boxes'])}
            associations[p['shot_id']] = match_release(p, context, boxes)
            if p.get('release_frame') is not None:
                release_rows[p['shot_id']] = context.get_result(p['release_frame'])
        result = join_recorded(events, context, reviewed['source_sha256'], poses,
                               release_associations=associations)
        imported = dict(schema_version='1.1', source_sha256=reviewed['source_sha256'],
                        session_id=sid, run_id=context.run_id, events=result['events'],
                        coordinate_system=COORDINATES, outcome_frame_range=[reviewed['reference_frame'],end],
                        court_processed_frame_range=[reviewed['reference_frame'],run['last_processed_frame']],
                        court_processing_status=run['status'])
        assert result['duplicate_import']['added'] == 0
        assert [e['outcome'] for e in imported['events']] == [e['predicted'] for e in events]
        rows = []
        for e in imported['events']:
            a = associations[e['shot_id']]
            p = next(p for p in poses['events'] if p['shot_id'] == e['shot_id'])
            rows.append(dict(shot_id=e['shot_id'], outcome=e['outcome'], pose_player=p.get('player'),
                             release_frame=p.get('release_frame'), identity_status=a['status'],
                             court_track=a['shooter_track_id'], mapping_status=e['mapping_status'],
                             court_xy=e.get('release_court_xy'), reason=a.get('location_reason', a['reason'])))
        report = dict(source_sha256=reviewed['source_sha256'], calibration_review=reviewed,
                      processed_frames=run['processed_frames'], events=len(events), outcomes_changed=0,
                      associated=sum(a['status']=='associated_estimate' for a in associations.values()),
                      mapped=sum(e['mapping_status'] in {'mapped','mapped_extrapolated'} for e in imported['events']),
                      rows=rows, associations=associations, court_processing=run,
                      last_registration=available_result(run['last_processed_frame'])['registration'],
                      limitations=['Six-shot development integration check, not model accuracy or live speed.',
                                   'Pose identity is annotation-assisted; release frames are pose estimates, not user-verified timings.',
                                   'Confirmed paint corners define unitless local coordinates; no metres or three-point labels.',
                                   'Coordinates are bbox-based position estimates, not measured floor contact.'])
        save(OUT / 'joined_events.json', imported)
        save(OUT / 'release_frames.json', release_rows)
        for path, wanted in protected.items():
            assert digest(ROOT / path) == wanted, path
        for path, wanted in inputs.items():
            assert digest(ROOT / path) == wanted, path
        save(OUT / 'report.json', report)
        pd.DataFrame(rows).to_csv(OUT / 'summary.csv', index=False)
        print(pd.DataFrame(rows).to_string(index=False))
    finally:
        service.close()


if __name__ == '__main__':
    main()
