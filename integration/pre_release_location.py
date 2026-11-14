"""Use recent stable, accepted positions when release contact is uncertain.

This is an integration fallback, not a model or measured jump detector. It never
changes the backend's release-frame observation, shooting outcome or pose card.
Run: python -m integration.pre_release_location
"""
from copy import deepcopy
import json
import math
import numpy as np
import pandas as pd

from integration.calibrate_recorded import ROOT, read, save, digest
from integration.extend_recorded import OUT, REPLAY, verify_inputs
from integration.bridge import tick_to_source_frame
from integration.release_matching import match_box

POLICY = dict(max_age_seconds=.5, stable_seconds=.17,
              max_footpoint_span_body_heights=.04, max_local_span=.05)


def stable_pre_release(record, frames, pose_boxes, start_frame, fps, policy=POLICY):
    """Return an earlier accepted observation plus evidence, or a reason to abstain.

    Six consecutive observations at 30 fps; no missing/invalid frames, identity
    swaps, or use of later landing evidence. Thresholds are fixed for all shots.
    Coordinates are copied from an actual middle observation of the stable block.
    """
    def no(reason):
        return dict(status='withheld', reason=reason)
    if record['court']['xy'] is not None:
        return dict(status='unchanged', reason='existing_location_preserved')
    release = record['shooter']['release_frame']
    track = record['shooter']['track_id']
    if (not track or type(release) is not int or
            record['pose']['status'] not in {'ready', 'scored_provisional_profile'}):
        return no('eligible_pose_and_release_identity_required')
    release_row = frames.get(release)
    if not release_row or not release_row['registration']['valid']:
        return no('release_registration_unavailable')
    scope = (release_row['source_sha256'], release_row['session_id'],
             release_row['run_id'], release_row['calibration_id'])
    assert scope[0] == record['source_sha256'], 'Wrong source for location recovery.'

    def observed(frame):
        row = frames.get(frame)
        if (row is None or row['frame_index'] != frame or not row['registration']['valid'] or
                tuple(row[k] for k in ('source_sha256','session_id','run_id','calibration_id')) != scope or
                frame not in pose_boxes):
            return None
        candidates = [p for p in row['players'] if p.get('association', {}).get('id') == track
                      and p['association'].get('reliable')]
        if len(candidates) != 1:
            return None
        match = match_box(pose_boxes[frame], row['players'])
        if match['status'] != 'box_matched' or row['players'][match['player_index']] is not candidates[0]:
            return None
        return candidates[0]

    at_release = observed(release)
    if at_release is None:
        return no('release_identity_not_verified')
    estimate = at_release.get('position_estimate', {})
    if (estimate.get('status') != 'suppressed' or not
            {'abrupt_footpoint_change', 'floor_contact_uncertain'}.intersection(estimate.get('reasons', []))):
        return no('not_a_release_contact_suppression')
    count = max(3, math.ceil(policy['stable_seconds'] * fps))
    first = max(start_frame, release - math.floor(policy['max_age_seconds'] * fps))
    history = {}
    # Stop at the first continuity break: never jump over an occlusion or ID reset.
    for frame in range(release, first-1, -1):
        person = observed(frame)
        if person is None:
            break
        history[frame] = person
    for end in range(release-1, first+count-2, -1):
        block = list(range(end-count+1, end+1))
        if any(f not in history for f in block):
            continue
        people = [history[f] for f in block]
        if any(p.get('position_estimate', {}).get('status') != 'estimated' or
               p['position_estimate'].get('court_xy') is None or p.get('court_xy') is None or
               p['mapping_status'] not in {'mapped','mapped_extrapolated'} for p in people):
            continue
        foot = np.array([p['footpoint'] for p in people], dtype=float)
        raw = np.array([p['court_xy'] for p in people], dtype=float)
        height = np.median([p['xyxy'][3]-p['xyxy'][1] for p in people])
        if not np.isfinite(foot).all() or not np.isfinite(raw).all() or not height > 0:
            continue
        foot_span = float(np.linalg.norm(np.ptp(foot, axis=0)) / height)
        local_span = float(np.linalg.norm(np.ptp(raw, axis=0)))
        if (foot_span > policy['max_footpoint_span_body_heights'] or
                local_span > policy['max_local_span']):
            continue
        frame = block[len(block)//2]
        person = history[frame]
        xy = person['position_estimate']['court_xy']
        if len(xy) != 2 or not np.isfinite(xy).all():
            continue
        return dict(status='recovered', reason='recent_stable_pre_release_estimate',
                    xy=deepcopy(xy), mapping_status=person['mapping_status'],
                    position_frame=frame, release_frame=release,
                    seconds_before_release=(release-frame)/fps, stable_frames=block,
                    identity_verified_frames=[block[0],release],
                    footpoint_span_body_heights=foot_span, local_span=local_span,
                    source_sha256=scope[0], session_id=scope[1], run_id=scope[2], calibration_id=scope[3],
                    track_id=track, measured_floor_contact=False,
                    release_observation_replaced=False)
    return no('no_recent_stable_continuous_block')


def main():
    protocol, events, protected = verify_inputs()
    previous_path = ROOT/'integration/results/combined_recorded_v3.json'
    previous = read(previous_path)
    for path, wanted in previous['input_sha256'].items():
        assert digest(ROOT/path) == wanted, path
    paths = [previous_path, REPLAY/'protocol.json', REPLAY/'all_frames_events.json']
    # Keep each registration run separate; no association may cross a restart.
    runs = {}
    for name in ['court', 'court_restart_9120']:
        report_path = OUT/name/'report.json'
        report = read(report_path)
        source = ROOT/report['frames_path']
        assert digest(source) == report['frames_sha256']
        with source.open() as stream:
            runs[name] = {row['frame_index']:row for row in map(json.loads, stream)}
        paths.extend([report_path,source])
    by_event = {e['prediction_id']:e for e in events}
    payload = deepcopy(previous)
    audit = []
    for row in payload['records']:
        sid = row['shot_id']
        name = 'court_restart_9120' if sid in previous.get('court_run_scopes', {}) else 'court'
        boxes = {}
        if row['court']['xy'] is None and row['pose']['status'] == 'scored_provisional_profile':
            path = OUT/'pose_keypoints'/f'{sid}.npz'
            with np.load(path, allow_pickle=False) as z:
                boxes = {int(f):b for f,b in zip(z['frame_indices'],z['boxes'])}
            paths.append(path)
        result = stable_pre_release(row, runs[name], boxes,
            tick_to_source_frame(by_event[sid]['start_tick'],protocol['source_fps']), protocol['source_fps'])
        audit.append(dict(shot_id=sid, **result))
        if result['status'] == 'recovered':
            row['court'].update(xy=result['xy'], status=result['mapping_status'], reason=result['reason'],
                position_basis='pre_release_stable_estimate', position_frame=result['position_frame'],
                evidence={k:v for k,v in result.items() if k not in {'status','xy','mapping_status'}})
    for before, after in zip(previous['records'], payload['records']):
        for component in ['shooting','pose','shooter']:
            assert before[component] == after[component]
        if before['court']['xy'] is not None:
            assert before['court'] == after['court']
    payload['version'] = 'pre_release_location_v1'
    payload['summary']['court_locations_available'] = sum(r['court']['xy'] is not None for r in payload['records'])
    payload['limitations'] += [
        'Missing release-contact locations may use a stable estimate from the preceding half-second; labelled separately.',
        'Pre-release estimates are bbox-based, not measured take-off points or verified floor contact.',
        'The original release observations and all previously accepted locations remain unchanged.']
    payload['position_policy'] = POLICY
    payload['input_sha256'] = {p.relative_to(ROOT).as_posix():digest(p) for p in paths}
    folder = ROOT/'outputs/integration_pre_release_v1'; folder.mkdir(parents=True,exist_ok=True)
    save(folder/'audit.json',audit)
    pd.DataFrame([{k:v for k,v in a.items() if k in ['shot_id','status','reason','position_frame','seconds_before_release']} for a in audit]).to_csv(folder/'summary.csv',index=False)
    for path, wanted in protected.items():
        assert digest(ROOT/path) == wanted, path
    target = ROOT/'integration/results/combined_recorded_v4.json'
    if target.exists():
        assert read(target) == payload, 'Changed evidence requires a new result version.'
    else:
        save(target,payload)
    print(pd.read_csv(folder/'summary.csv').to_string(index=False))
    print(json.dumps(payload['summary'],indent=2))


if __name__ == '__main__':
    main()
