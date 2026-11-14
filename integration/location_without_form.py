"""Use valid release evidence even when the longer form window is incomplete.

This adapter does not make an unavailable pose score valid. It reuses the
unchanged release matcher and an already accepted court position.
Run: python -m integration.location_without_form
"""
from copy import deepcopy
from types import SimpleNamespace
import json
import re

import numpy as np

from integration.calibrate_recorded import ROOT, read, save, digest
from integration.extend_recorded import OUT, verify_inputs
from integration.release_matching import match_release


def location_from_release(record, pose, quality, boxes, frames, fps):
    """Separate form-window completeness from release identity eligibility."""
    def withheld(reason):
        return dict(status='withheld', reason=reason)
    if record['court']['xy'] is not None:
        return dict(status='unchanged', reason='existing_location_preserved')
    if pose['source_sha256'] != record['source_sha256'] or pose['shot_id'] != record['shot_id']:
        raise ValueError('Pose source or shot mismatch.')
    if not (pose.get('status') == 'unavailable' and
            re.fullmatch(r'\d+% of window frames incomplete', pose.get('reason', ''))):
        return withheld('not_a_form_window_only_failure')
    if (quality.get('status') != 'ok' or quality.get('ambiguous') is not False or
            not pose.get('player') or pose.get('identity_basis') != 'annotation_assisted'):
        return withheld('release_identity_evidence_not_eligible')
    release = pose.get('release_frame')
    if type(release) is not int or release not in boxes:
        return withheld('observed_release_missing')
    if record['shooter']['release_frame'] != release:
        raise ValueError('Original release frame must remain unchanged.')
    box = np.asarray(boxes[release], dtype=float)
    if box.shape != (4,) or not np.isfinite(box).all() or (box[2:] <= box[:2]).any():
        return withheld('release_box_invalid')
    if not np.allclose(box, pose.get('shooter_box', [])):
        raise ValueError('Saved pose release box differs from the cached observation.')
    support = [frames.get(f) for f in range(release-2, release+1)]
    if any(r is None or r['frame_index'] != f or not r['registration']['valid']
           for f, r in zip(range(release-2, release+1), support)):
        return withheld('release_registration_gap')
    keys = ('source_sha256', 'session_id', 'run_id', 'calibration_id')
    scope = tuple(support[-1][k] for k in keys)
    if scope[0] != record['source_sha256']:
        raise ValueError('Court source mismatch.')
    if any(tuple(r[k] for k in keys) != scope for r in support):
        return withheld('registration_scope_changed')
    context = SimpleNamespace(video=SimpleNamespace(sha256=scope[0], fps=fps),
                              start_frame=release-2, get_result=lambda f: frames[f])
    # Only this temporary identity input is ready; the saved pose record stays unavailable.
    association = match_release(dict(pose, status='ready'), context, boxes)
    if association['status'] != 'associated_estimate':
        return withheld(association['reason'])
    if association['mapping_status'] not in {'mapped', 'mapped_extrapolated'}:
        return withheld('release_position_not_accepted')
    player = next(p for p in support[-1]['players']
                  if p['association']['id'] == association['shooter_track_id'])
    xy = player['position_estimate']['court_xy']
    if len(xy) != 2 or not np.isfinite(xy).all():
        return withheld('release_position_invalid')
    return dict(status='recovered', reason='valid_release_despite_incomplete_form_window',
                xy=deepcopy(xy), mapping_status=association['mapping_status'],
                association=association, position_frame=release,
                scope=dict(zip(keys, scope)), pose_status_preserved=True,
                measured_floor_contact=False)


def main():
    protocol, _, protected = verify_inputs()
    before_path = ROOT/'integration/results/combined_recorded_v4.json'
    before = read(before_path)
    for path, wanted in before['input_sha256'].items():
        assert digest(ROOT/path) == wanted, path
    report_path = OUT/'court/report.json'
    report = read(report_path)
    frame_path = ROOT/report['frames_path']
    assert digest(frame_path) == report['frames_sha256']
    with frame_path.open() as stream:
        frames = {r['frame_index']: r for r in map(json.loads, stream)}
    pose_path = OUT/'pose_sidecar.json'
    poses = {p['shot_id']: p for p in read(pose_path)['events']}
    paths = [before_path, report_path, frame_path, pose_path]
    after = deepcopy(before)
    audit = []
    for row in after['records']:
        sid = row['shot_id']
        boxes, quality = {}, {}
        if row['court']['xy'] is None:
            path = OUT/'pose_keypoints'/f'{sid}.npz'
            with np.load(path, allow_pickle=False) as z:
                quality = json.loads(str(z['quality']))
                boxes = {int(f): b for f, b in zip(z['frame_indices'], z['boxes'])}
            paths.append(path)
        result = location_from_release(row, poses[sid], quality, boxes, frames, protocol['source_fps'])
        audit.append(dict(shot_id=sid, original_pose_reason=poses[sid].get('reason', ''), **result))
        if result['status'] == 'recovered':
            row['shooter'].update(status='associated_estimate', track_id=result['association']['shooter_track_id'])
            row['court'].update(xy=result['xy'], status=result['mapping_status'], reason=result['reason'],
                                position_basis='release_with_incomplete_form_window',
                                position_frame=result['position_frame'], evidence=deepcopy(result))
    for old, new in zip(before['records'], after['records']):
        assert old['shooting'] == new['shooting'] and old['pose'] == new['pose']
        assert old['shooter']['release_frame'] == new['shooter']['release_frame']
        if old['court']['xy'] is not None:
            assert old == new
    after['version'] = 'location_without_form_v1'
    after['summary']['court_locations_available'] = sum(r['court']['xy'] is not None for r in after['records'])
    after['summary']['shooters_matched'] = sum(r['shooter']['track_id'] is not None for r in after['records'])
    after['limitations'].append('An incomplete form window need not block a valid release identity/location. Pose feedback remains unavailable; release matching is annotation-assisted and floor contact is not measured.')
    after['input_sha256'] = {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}
    target = ROOT/'integration/results/combined_recorded_v5.json'
    if target.exists():
        assert read(target) == after, 'Changed inputs require a new result version.'
    else:
        save(target, after)
    folder = ROOT/'outputs/integration_location_without_form_v1'
    folder.mkdir(parents=True, exist_ok=True)
    save(folder/'audit.json', audit)
    for path, wanted in protected.items():
        assert digest(ROOT/path) == wanted, path
    print(json.dumps(after['summary'], indent=2))
    print('Recovered:', [r['shot_id'] for r in audit if r['status'] == 'recovered'])
    print('No inference, training, changed pose scores or shooting predictions.')


if __name__ == '__main__':
    main()
