"""Apply the reviewed late calibration to shots 42-44 only.

Run: python -m integration.restart_recorded
Reuses cached detections and pose windows. No model inference or training.
The earlier result snapshots and the first 41 records remain unchanged.
"""
from copy import deepcopy
from types import SimpleNamespace
import json

import numpy as np
import pandas as pd

from integration.extend_recorded import ROOT, OUT, REPLAY, court, verify_inputs
from integration.calibrate_recorded import read, save, digest
from integration.bridge import join_recorded
from integration.combine_results import combine
from integration.release_matching import match_release

CALIBRATION = ROOT / 'integration/calibration_practice_restart_v2.json'
FOLDER = OUT / 'court_restart_9120'
TARGET_IDS = {f'all_frames_{i:03d}' for i in (42, 43, 44)}


def combine_restart():
    from courtvision.backend.shots import ShotContext

    protocol, events, protected = verify_inputs()
    previous_path = ROOT / 'integration/results/combined_recorded_v2.json'
    previous = read(previous_path)
    for path, wanted in previous['input_sha256'].items():
        assert digest(ROOT / path) == wanted, path
    for path, wanted in read(FOLDER / 'inputs.json').items():
        assert digest(ROOT / path) == wanted, path
    report = read(FOLDER / 'report.json')
    frames_path = ROOT / report['frames_path']
    assert digest(frames_path) == report['frames_sha256']
    assert report['source_sha256'] == protocol['video_sha256']
    frames = {}
    with frames_path.open() as stream:
        for line in stream:
            row = json.loads(line)
            assert row['source_sha256'] == protocol['video_sha256']
            assert row['frame_index'] not in frames
            frames[row['frame_index']] = row
    first = frames[min(frames)]
    def get_frame(frame):
        return frames.get(frame, dict(frame_index=frame, players=[], registration=dict(
            valid=False, reasons=['not_processed_after_registration_stop'])))
    context = ShotContext(
        SimpleNamespace(sha256=protocol['video_sha256'], fps=protocol['source_fps']),
        report['reference_frame'], report['requested_end_frame'], get_frame,
        session_id=first['session_id'], run_id=first['run_id'])
    poses = read(OUT / 'pose_sidecar.json')
    selected = [p for p in poses['events'] if p['shot_id'] in TARGET_IDS]
    assert {p['shot_id'] for p in selected} == TARGET_IDS
    associations = {}
    for p in selected:
        with np.load(OUT / 'pose_keypoints' / (p['shot_id'] + '.npz'), allow_pickle=False) as z:
            boxes = {int(f): b for f, b in zip(z['frame_indices'], z['boxes'])}
        associations[p['shot_id']] = match_release(p, context, boxes)
    joined = join_recorded(
        [e for e in events if e['prediction_id'] in TARGET_IDS], context, protocol['video_sha256'],
        dict(source_sha256=protocol['video_sha256'], events=selected), release_associations=associations)
    sidecar = deepcopy(read(OUT / 'court_sidecar.json'))
    by_pose = {p['shot_id']: p for p in selected}
    replacements = {}
    for event in joined['events']:
        sid = event['shot_id']; p = by_pose[sid]; a = associations[sid]
        replacements[sid] = dict(
            shot_id=sid, outcome=event['outcome'], pose_player=p.get('player'),
            release_frame=p.get('release_frame'), identity_status=a['status'],
            court_track=a['shooter_track_id'], mapping_status=event['mapping_status'],
            court_xy=event.get('release_court_xy'),
            reason=a.get('location_reason', a['reason']), identity_basis=p['identity_basis'])
    sidecar['rows'] = [replacements.get(r['shot_id'], r) for r in sidecar['rows']]
    sidecar['associations'].update(associations)
    sidecar['late_restart'] = dict(report=report, shot_ids=sorted(TARGET_IDS),
                                  session_id=context.session_id, run_id=context.run_id)
    # A court track ID is local to its run, not a global player identity.
    save(FOLDER / 'joined_events.json', joined)
    save(FOLDER / 'court_sidecar.json', sidecar)
    payload = combine(events, poses, sidecar, protocol['video_sha256'], protocol['source_fps'])
    assert payload['records'][:41] == previous['records'][:41]
    for before, after in zip(previous['records'], payload['records']):
        assert before['shooting'] == after['shooting']
        assert before['pose'] == after['pose']
    payload['court_run_scopes'] = {
        sid: dict(session_id=context.session_id, run_id=context.run_id,
                  calibration=CALIBRATION.relative_to(ROOT).as_posix()) for sid in sorted(TARGET_IDS)}
    payload['version'] = 'full_recorded_restart_v1'
    payload['limitations'] = [line for line in previous['limitations'] if not line.startswith('Court replay ended')]
    payload['limitations'] += [
        'Manual restart at frame 9120 uses user-selected, visually reviewed paint corners; not automatic recovery.',
        'Frames 9004-9119 remain without accepted court registration. Earlier shot results were not recomputed.',
        f"Restart ended at frame {report['processing']['last_processed_frame']}: {report['processing']['status']}.",
        'Court track IDs belong to their own run; a restart does not establish cross-run person identity.']
    paths = [previous_path, CALIBRATION, OUT / 'pose_sidecar.json', FOLDER / 'court_sidecar.json',
             FOLDER / 'report.json', frames_path, REPLAY / 'all_frames_events.json', REPLAY / 'protocol.json']
    payload['input_sha256'] = {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}
    for path, wanted in protected.items():
        assert digest(ROOT / path) == wanted, path
    target = ROOT / 'integration/results/combined_recorded_v3.json'
    if target.exists():
        assert read(target) == payload, 'Changed results require a new snapshot version.'
    else:
        save(target, payload)
    pd.DataFrame(list(replacements.values())).to_csv(FOLDER / 'summary.csv', index=False)
    print(pd.DataFrame(list(replacements.values())).to_string(index=False))
    print(json.dumps(payload['summary'], indent=2))
    print('First 41 records, all shooting outcomes and all pose feedback preserved.')


def main():
    court(CALIBRATION, FOLDER)
    combine_restart()


if __name__ == '__main__':
    main()
