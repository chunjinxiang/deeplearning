"""Apply explicit recorded-video reviews to all previously unmapped attempts.

Models, backend observations and pose scores remain frozen. Selected positions
are review-assisted estimates, not automatic/live results or measured locations.
Run: python -m integration.batch_location_review
"""
from copy import deepcopy
from types import SimpleNamespace
import json
import numpy as np

from courtvision.pose.release import own_shot_release
from courtvision.pose.datasets import KNOWN_HAND
from integration.calibrate_recorded import ROOT, read, save, digest
from integration.extend_recorded import OUT, REPLAY, verify_inputs
from integration.release_matching import match_release, match_box


def reviewed_position(record, review, frames, boxes, fps, start_frame):
    """Check a manually reviewed frame without bypassing court/identity gates."""
    def no(reason, **extra):
        return dict(status='withheld', reason=reason, **extra)
    if record['court']['xy'] is not None:
        return dict(status='unchanged', reason='existing_location_preserved')
    if review['shot_id'] != record['shot_id'] or review['source_sha256'] != record['source_sha256']:
        raise ValueError('Review belongs to another source or shot.')
    if (review.get('selected_pose_track') != 'primary' or
            review.get('identity_basis') not in {'user_confirmed','assistant_visual_review'} or
            review.get('player') not in KNOWN_HAND):
        return no('reviewed_identity_required')
    release = review.get('release_frame')
    if type(release) is not int or release not in boxes or release < start_frame:
        return no('release_not_observed_in_attempt')
    window = [frames.get(f) for f in range(release-2, release+1)]
    if any(r is None or r['frame_index'] != f or not r['registration']['valid']
           for f,r in zip(range(release-2, release+1),window)):
        return no('release_registration_unavailable')
    keys = ('source_sha256','session_id','run_id','calibration_id')
    scope = tuple(window[-1][k] for k in keys)
    if scope[0] != record['source_sha256']:
        raise ValueError('Court source mismatch.')
    if any(tuple(r[k] for k in keys) != scope for r in window):
        return no('registration_scope_changed')
    context = SimpleNamespace(video=SimpleNamespace(sha256=scope[0]), start_frame=release-2,
                              get_result=lambda f:frames[f])
    association = match_release(dict(status='ready',source_sha256=scope[0],release_frame=release),context,boxes)
    if association['status'] != 'associated_estimate':
        return no(association['reason'], association=association)
    info = dict(association=association, release_frame=release, scope=dict(zip(keys,scope)))
    position = review.get('position_frame')
    if position is None:
        return no(review.get('remaining_reason','no_reviewed_position'), **info)
    if (review.get('position_review') != 'visually_grounded_estimate' or
            review.get('position_reviewer') not in {'assistant_visual_review','user_confirmed'}):
        return no('explicit_position_review_required', **info)
    if type(position) is not int or not start_frame <= position <= release or (release-position)/fps > .5:
        return no('position_outside_recent_attempt_window', **info)
    selected = None
    for f in range(position,release+1):
        r = frames.get(f)
        if (r is None or r['frame_index'] != f or f not in boxes or not r['registration']['valid'] or
                tuple(r[k] for k in keys) != scope):
            return no('position_to_release_continuity_broken', **info)
        match = match_box(boxes[f],r['players'])
        if match['status'] != 'box_matched':
            return no('position_to_release_box_match_ambiguous', **info)
        person = r['players'][match['player_index']]
        if (not person['association'].get('reliable') or
                person['association']['id'] != association['shooter_track_id']):
            return no('position_to_release_identity_changed', **info)
        if f == position:
            selected = person
    estimate = selected.get('position_estimate',{})
    if (estimate.get('status') != 'estimated' or estimate.get('court_xy') is None or
            selected.get('mapping_status') not in {'mapped','mapped_extrapolated'}):
        return no('reviewed_position_not_accepted_by_backend', **info)
    xy = np.asarray(estimate['court_xy'],float)
    if xy.shape != (2,) or not np.isfinite(xy).all():
        return no('invalid_position', **info)
    return dict(status='recovered',reason='visually_reviewed_pre_release_estimate',
                xy=xy.tolist(),mapping_status=selected['mapping_status'],position_frame=position,
                seconds_before_release=(release-position)/fps,
                identity_verified_frames=[position,release],measured_floor_contact=False,
                automatic_recovery=False, **info)


def main():
    protocol, _, protected = verify_inputs()
    review_path = ROOT/'integration/reviews/unmapped_batch_v1.json'
    review = read(review_path)
    for path,wanted in review['input_sha256'].items():
        assert digest(ROOT/path) == wanted, path
    assert digest(ROOT/'videos/practice_session_01_camera_a_first_330s.mov') == review['source_sha256']
    before_path = ROOT/'integration/results/combined_recorded_v5.json'
    before = read(before_path)
    for path,wanted in before['input_sha256'].items():
        assert digest(ROOT/path) == wanted, path
    expected = {r['shot_id'] for r in before['records'] if r['court']['xy'] is None}
    entries = {r['shot_id']:r for r in review['entries']}
    assert len(entries) == len(review['entries']) and set(entries) == expected
    report = read(OUT/'court/report.json')
    paths = [ROOT/report['frames_path']]
    prior_review = read(ROOT/'integration/reviews/shot_003_identity_v1.json')
    paths.append(ROOT/prior_review['court_frames_path'])
    # Different cached runs have different track IDs; never join them globally.
    runs = []
    for path in paths:
        with path.open() as stream:
            runs.append({r['frame_index']:r for r in map(json.loads,stream)})
    queries = {q['shot_uid']:q for q in read(OUT/'pose_selection.json')['queries']}
    after = deepcopy(before); audit = []
    for row in after['records']:
        sid = row['shot_id']
        if sid not in entries:
            continue
        entry = dict(entries[sid],source_sha256=review['source_sha256'])
        with np.load(OUT/'pose_keypoints'/f'{sid}.npz',allow_pickle=False) as z:
            boxes = {int(f):b for f,b in zip(z['frame_indices'],z['boxes'])}
            query = queries[sid]
            release = own_shot_release(z['frame_indices'],z['times'],z['keypoints'],
                                      query['start_frame'],query['end_frame'],side=entry['shooting_side'])
            assert release.found and int(z['frame_indices'][release.frame]) == entry['release_frame'], sid
        if row['shooter']['release_frame'] is not None:
            assert row['shooter']['release_frame'] == entry['release_frame'], sid
        frames = runs[1] if sid == prior_review['shot_id'] else runs[0]
        result = reviewed_position(row,entry,frames,boxes,protocol['source_fps'],query['start_frame'])
        audit.append(dict(shot_id=sid,shot_number=entry['shot_number'],player=entry['player'],
                          identity_basis=entry['identity_basis'],
                          reviewed_release_frame=entry['release_frame'],**result))
        # Identity review does not repair pose extraction or generate form feedback.
        if row['shooter']['track_id'] is None:
            association = result.get('association',{})
            row['shooter'].update(player=entry['player'],identity_basis=entry['identity_basis'],
                release_frame=entry['release_frame'],
                track_id=association.get('shooter_track_id'),
                status='associated_estimate' if association.get('shooter_track_id') else 'unassociated',
                review_id=review['review_id'])
        if result['status'] == 'recovered':
            row['court'].update(xy=result['xy'],status=result['mapping_status'],reason=result['reason'],
                position_basis='reviewed_pre_release_estimate',position_frame=result['position_frame'],
                evidence=dict(result,review_id=review['review_id'],position_reviewer=entry['position_reviewer']))
    for old,new in zip(before['records'],after['records']):
        assert old['shooting'] == new['shooting'] and old['pose'] == new['pose']
        if old['court']['xy'] is not None:
            assert old == new
    after['version'] = 'unmapped_batch_review_v1'
    after['summary']['court_locations_available'] = sum(r['court']['xy'] is not None for r in after['records'])
    after['summary']['shooters_matched'] = sum(r['shooter']['track_id'] is not None for r in after['records'])
    after['coverage_breakdown'] = dict(previous_locations_preserved=before['summary']['court_locations_available'],
        added_visual_review_locations=sum(r['status']=='recovered' for r in audit),
        automatic_locations_added=0,remaining_unmapped=sum(r['court']['xy'] is None for r in after['records']))
    after['limitations'] += [
        'Batch additions are assistant-visual-review-assisted pre-release estimates, not automatic or live model improvements.',
        'Justin confirmed red-shirted identity for shots 28 and 40; this does not confirm exact release timing or floor contact.',
        'Visual position review is separate from the automatic six-frame stability gate. Backend accepted-position, scope and continuous identity checks remain required.',
        'All previous locations, pose records, shooting outcomes and trained weights are preserved.']
    after['input_sha256'] = {**review['input_sha256'],review_path.relative_to(ROOT).as_posix():digest(review_path)}
    target = ROOT/'integration/results/combined_recorded_v6.json'
    if target.exists():
        assert read(target) == after,'Changed evidence requires a new version.'
    else:
        save(target,after)
    folder = ROOT/'outputs/integration_unmapped_batch_v1'; folder.mkdir(exist_ok=True)
    save(folder/'audit.json',audit)
    for path,wanted in protected.items():
        assert digest(ROOT/path) == wanted,path
    for r in audit:
        print(r['shot_number'],r['status'],r['reason'])
    print(json.dumps(after['summary'],indent=2))
    print(json.dumps(after['coverage_breakdown'],indent=2))


if __name__ == '__main__':
    main()
