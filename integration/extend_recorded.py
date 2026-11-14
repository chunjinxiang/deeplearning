"""Extend recorded integration with unchanged teammate runtimes and checkpoints.

Stages: pose (missing windows only), court (cached player detections), combine.
Old six-shot results remain untouched. No training or outcome changes.
"""
import argparse
from copy import deepcopy
from pathlib import Path
import shutil
import time
import json

import numpy as np
import pandas as pd

from integration.calibrate_recorded import ROOT, read, save, digest
from integration.bridge import tick_to_source_frame, join_recorded
from integration.release_matching import match_release

OUT = ROOT / 'outputs/integration_full_recorded_v1'
OLD = ROOT / 'outputs/integration_recorded_v1'
REPLAY = ROOT / 'outputs/live_development_replay_v1'
VIDEO = ROOT / 'videos/practice_session_01_camera_a_first_330s.mov'


def verify_inputs():
    protocol = read(REPLAY / 'protocol.json')
    complete = read(REPLAY / 'complete.json')
    for name in ['protocol.json', 'all_frames_events.json']:
        assert digest(REPLAY / name) == complete['files'][name], name
    protected = {**read(OLD / 'shooting_verification.json')['protected_assets'],
                 **read(OLD / 'preservation.json')['pose_assets_sha256']}
    for path, wanted in protected.items():
        assert digest(ROOT / path) == wanted, path
    return protocol, read(REPLAY / 'all_frames_events.json'), protected


def exclude_overlapping_references(rows, query):
    """Do not compare a query against itself when it was an earlier reference."""
    return rows[(rows.end_frame < query['start_frame']) | (rows.start_frame > query['end_frame'])]


def pose():
    from courtvision.pose import datasets, extract, live, release
    from app.pose.engine import frozen_scorer

    protocol, events, protected = verify_inputs()
    assert digest(VIDEO) == protocol['video_sha256']
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'pose_sidecar.json').exists():
        for path, wanted in read(OUT / 'pose_inputs.json').items():
            assert digest(ROOT / path) == wanted, path
        print('Completed full pose results reused.', flush=True)
        return
    index = pd.read_csv(ROOT / 'data/pose/shot_index.csv')
    index = index[index.video_id.str.lower().eq(VIDEO.name.lower())].copy()
    previous = read(OLD / 'pose_selection.json')
    references = index.set_index('shot_uid').loc[previous['reference_uids']].reset_index()
    queries, identities = [], {}
    for event in events:
        a, b = [tick_to_source_frame(event[k], protocol['source_fps']) for k in ['start_tick','end_tick']]
        matches = index[(index.start_frame <= b) & (index.end_frame >= a)]
        assert len(matches) == 1, f"Ambiguous annotation join: {event['prediction_id']}"
        label = matches.iloc[0]
        identities[event['prediction_id']] = None if pd.isna(label.player_id) else str(label.player_id)
        queries.append(dict(shot_uid=event['prediction_id'], video_id=VIDEO.name,
                            video_path=str(VIDEO.relative_to(ROOT)), fps=protocol['source_fps'],
                            start_frame=a, end_frame=b))
    paths = [ROOT/'data/pose/shot_index.csv', OLD/'pose_selection.json', OLD/'pose_sidecar.json',
             REPLAY/'all_frames_events.json', REPLAY/'protocol.json']
    paths += sorted((OLD/'pose_keypoints').glob('*.npz'))
    hashes = {p.relative_to(ROOT).as_posix():digest(p) for p in paths}
    if (OUT / 'pose_inputs.json').exists():
        assert read(OUT / 'pose_inputs.json') == hashes, 'Changed input; use a new version.'
    else:
        save(OUT / 'pose_inputs.json', hashes)
    save(OUT / 'pose_selection.json', dict(queries=queries, identity=identities,
        source_sha256=protocol['video_sha256'], reference_uids=previous['reference_uids'],
        reference_policy='Same provisional pool, excluding each query-overlapping reference.',
        unknown_identity_policy='Withhold personal feedback; do not guess player or hand.'))
    cache = OUT / 'pose_keypoints'
    cache.mkdir(exist_ok=True)
    for path in (OLD/'pose_keypoints').glob('*.npz'):
        target = cache/path.name
        if target.exists():
            assert digest(target) == digest(path), path.name
        else:
            shutil.copy2(path,target)
    to_extract = pd.concat([pd.DataFrame(queries),references],ignore_index=True)
    to_extract['fps'] = protocol['source_fps']
    extract.extract_shots(to_extract, out_dir=cache, quality_csv=OUT/'pose_quality.csv',
                          model_name='yolo11m-pose',device='cuda:0')

    def window(uid, a, b, player):
        if player not in datasets.KNOWN_HAND:
            return None,dict(status='unavailable',reason='reviewed_player_identity_missing')
        with np.load(cache/f'{uid}.npz',allow_pickle=False) as z:
            quality=json.loads(str(z['quality']))
            if quality['status']!='ok':
                return None,dict(status='unavailable',reason=quality.get('reason') or quality['status'])
            found=release.own_shot_release(z['frame_indices'],z['times'],z['keypoints'],a,b,
                                          side=datasets.KNOWN_HAND[player])
            if not found.found:
                return None,dict(status='unavailable',reason=found.reason)
            sequence,reason=live.shot_window(z['times'],z['keypoints'],found.time,datasets.KNOWN_HAND[player])
            frame=int(z['frame_indices'][found.frame])
            return sequence,dict(status='ready' if sequence is not None else 'unavailable',reason=reason,
                release_frame=frame,release_timestamp=float(found.time),shooter_box=z['boxes'][found.frame].tolist())

    model,calibration=frozen_scorer('v1-upper',device='cuda:0')
    assert model is not None
    reference_sequences={}
    for r in references.itertuples():
        sequence,_=window(r.shot_uid,r.start_frame,r.end_frame,r.player_id)
        if sequence is not None:reference_sequences[r.shot_uid]=sequence
    previous_events={p['shot_id']:p for p in read(OLD/'pose_sidecar.json')['events']}
    results=[]
    scorers={}
    for q in queries:
        uid=q['shot_uid']
        if uid in previous_events:
            results.append(deepcopy(previous_events[uid]));continue
        player=identities[uid]
        sequence,info=window(uid,q['start_frame'],q['end_frame'],player)
        candidates=references[references.player_id.eq(player)]
        eligible=exclude_overlapping_references(candidates,q)
        ids=[v for v in eligible.shot_uid if v in reference_sequences]
        row=dict(shot_id=uid,source_sha256=protocol['video_sha256'],player=player,
                 identity_basis='annotation_assisted' if player else 'unavailable',model='v1-upper',
                 reference_uids=ids,excluded_reference_uids=sorted(set(candidates.shot_uid)-set(eligible.shot_uid)),**info)
        if sequence is not None and len(ids)>=live.MIN_PROFILE_SHOTS:
            key=(player,tuple(ids))
            if key not in scorers:
                scorers[key]=live.FormScorer(np.array([reference_sequences[i] for i in ids]),
                    b2=model,calibration=calibration,legs=live.final_part('lower'),identity=live.final_b2())
            card=scorers[key].score(sequence);card.pop('map',None)
            row.update(status='scored_provisional_profile',card=card)
        elif sequence is not None:
            row.update(status='unavailable',reason='insufficient disjoint provisional references')
        results.append(row)
    for path,wanted in protected.items():assert digest(ROOT/path)==wanted,path
    save(OUT/'pose_sidecar.json',dict(source_sha256=protocol['video_sha256'],events=results,
         reference_policy='Original provisional references with query overlap excluded; original six outputs preserved.'))
    print(pd.DataFrame([dict(shot=r['shot_id'],player=r['player'],status=r['status'],reason=r.get('reason'),
        score=r.get('card',{}).get('score')) for r in results]).to_string(index=False),flush=True)


def court(calibration_path=None, folder=None):
    """Replay cached detections from the existing confirmed calibration frame."""
    from courtvision.backend.service import CourtVisionService
    from courtvision.backend.detection import UnavailableDetector
    protocol, events, protected = verify_inputs()
    folder=Path(folder) if folder is not None else OUT/'court'
    folder.mkdir(parents=True,exist_ok=True)
    calibration_path=Path(calibration_path) if calibration_path is not None else ROOT/'integration/calibration_practice_restart_v1.json'
    calibration=read(calibration_path)
    assert calibration['confirmed'] and digest(VIDEO)==calibration['source_sha256']==protocol['video_sha256']
    inputs={p.relative_to(ROOT).as_posix():digest(p) for p in
            [calibration_path,REPLAY/'detections.jsonl',REPLAY/'all_frames_events.json']}
    if (folder/'report.json').exists():
        assert read(folder/'inputs.json')==inputs
        report=read(folder/'report.json')
        assert digest(ROOT/report['frames_path'])==report['frames_sha256']
        print('Completed court replay reused.',flush=True);return
    if (folder/'inputs.json').exists():assert read(folder/'inputs.json')==inputs
    else:save(folder/'inputs.json',inputs)
    end=max(tick_to_source_frame(e['emitted_tick'],protocol['source_fps']) for e in events)
    scale=np.array(protocol['source_size'])/np.array(protocol['replay_size'])
    external={}
    with (REPLAY/'detections.jsonl').open() as stream:
        for line in stream:
            row=json.loads(line);frame=row['source_frame']
            if calibration['reference_frame']<=frame<=end:
                external[frame]=[dict(xyxy=(np.array(d['xyxy'])*np.tile(scale,2)).tolist(),
                    confidence=d['confidence'],player_id=None) for d in row['detections'] if d['label']=='player']
    missing_frames=sorted(set(range(calibration['reference_frame'],end+1))-set(external))
    # A missing cached frame is not an observed empty frame. The unchanged
    # backend records detector_unavailable when the dictionary has no entry.
    print(f'Cached detections missing at frames {missing_frames}; retain explicit unavailable status.',flush=True)
    service=CourtVisionService(folder/'backend',detector=UnavailableDetector('Cached detections only.'))
    try:
        sid=service.create_session(VIDEO)['session_id']
        preview=service.preview_calibration(sid,calibration['reference_frame'],calibration['points'])
        service.confirm_calibration(sid,preview_id=preview['preview_id'],orientation_confirmed=True,
                                    reviewer=calibration['reviewer'])
        service.save_calibration(sid)
        service.process_video(sid,end_frame=end,external_detections=external,background=True)
        last=-1
        while True:
            run=service.get_session(sid)['processing']
            if run['processed_frames']//300!=last:
                print(f"Court replay: {run['processed_frames']}/{end-calibration['reference_frame']+1}",flush=True)
                last=run['processed_frames']//300
            if run['status'] not in {'queued','processing'}:break
            time.sleep(1)
        if run['status'] not in {'completed','reinitialization_required'}:
            raise RuntimeError(f'Court replay failed: {run}')
        files=list((folder/'backend'/'sessions'/sid).rglob('frames.jsonl'))
        assert len(files)==1, files
        frames=files[0]
        for path,wanted in protected.items():assert digest(ROOT/path)==wanted,path
        save(folder/'report.json',dict(source_sha256=protocol['video_sha256'],processing=run,
             frames_path=frames.relative_to(ROOT).as_posix(),frames_sha256=digest(frames),
             calibration_path=calibration_path.relative_to(ROOT).as_posix(),
             requested_end_frame=end,reference_frame=calibration['reference_frame'],
             missing_detection_frames=missing_frames))
        print(f"Court status: {run['status']}; last frame {run['last_processed_frame']}",flush=True)
    finally:service.close()


def combine_full():
    from types import SimpleNamespace
    from courtvision.backend.shots import ShotContext
    from integration.combine_results import combine
    protocol, events, protected=verify_inputs()
    poses=read(OUT/'pose_sidecar.json')
    court_report=read(OUT/'court/report.json')
    frames_path=ROOT/court_report['frames_path']
    assert digest(frames_path)==court_report['frames_sha256']
    frames={}
    with frames_path.open() as stream:
        for line in stream:
            row=json.loads(line)
            assert row['source_sha256']==protocol['video_sha256']
            frames[row['frame_index']]=row
    first=frames[min(frames)]
    def get_frame(frame):
        return frames.get(frame,dict(frame_index=frame,registration=dict(valid=False,
            reasons=['not_processed_after_registration_stop']),players=[]))
    context=ShotContext(SimpleNamespace(sha256=protocol['video_sha256'],fps=protocol['source_fps']),
        court_report['reference_frame'],court_report['requested_end_frame'],get_frame,
        session_id=first['session_id'],run_id=first['run_id'])
    original=read(ROOT/'integration/results/court_release_v2.json')
    old_ids={r['shot_id'] for r in original['rows']}
    new_poses=[p for p in poses['events'] if p['shot_id'] not in old_ids]
    associations={}
    for p in new_poses:
        with np.load(OUT/'pose_keypoints'/f"{p['shot_id']}.npz",allow_pickle=False) as z:
            boxes={int(f):b for f,b in zip(z['frame_indices'],z['boxes'])}
        associations[p['shot_id']]=match_release(p,context,boxes)
    joined=join_recorded([e for e in events if e['prediction_id'] not in old_ids],context,
        protocol['video_sha256'],dict(source_sha256=protocol['video_sha256'],events=new_poses),
        release_associations=associations)
    by_pose={p['shot_id']:p for p in new_poses}
    rows=deepcopy(original['rows'])
    for event in joined['events']:
        p=by_pose[event['shot_id']];a=associations[event['shot_id']]
        rows.append(dict(shot_id=event['shot_id'],outcome=event['outcome'],pose_player=p.get('player'),
            release_frame=p.get('release_frame'),identity_status=a['status'],court_track=a['shooter_track_id'],
            mapping_status=event['mapping_status'],court_xy=event.get('release_court_xy'),
            reason=a.get('location_reason',a['reason']),identity_basis=p['identity_basis']))
    court=dict(source_sha256=protocol['video_sha256'],rows=rows,associations=associations,
        processing=court_report,original_first_six='integration/results/court_release_v2.json')
    save(OUT/'court_sidecar.json',court)
    payload=combine(events,poses,court,protocol['video_sha256'],protocol['source_fps'])
    payload['limitations']=[
        'All 44 attempts checked; unavailable results remain withheld. Coverage is not accuracy.',
        'Original first-six results and all shooting predictions are preserved.',
        'Player/hand labels are annotation-assisted; two player labels are missing.',
        'Provisional form references exclude the query itself; scores do not measure correctness.',
        'Pose feedback remains separate from the GRU outcome; no new fusion or training.',
        'Unitless paint coordinates are estimates, not metres or two/three-point labels.',
        'The existing confirmed calibration begins at frame 300; the earlier unmapped gap remains.',
        f"Court replay ended at frame {court_report['processing']['last_processed_frame']}: {court_report['processing']['status']}.",
        'Cached player detections are absent at frame 8253; the backend records that absence explicitly.',
    ]
    paths=[REPLAY/'all_frames_events.json',REPLAY/'protocol.json',OUT/'pose_sidecar.json',
           OUT/'court_sidecar.json',ROOT/'integration/results/court_release_v2.json']
    payload['input_sha256']={p.relative_to(ROOT).as_posix():digest(p) for p in paths}
    payload['version']='full_recorded_v1'
    previous=read(ROOT/'integration/results/combined_recorded_v1.json')
    assert payload['records'][:6]==previous['records'][:6], 'Original reviewed results changed.'
    assert [r['shooting'] for r in payload['records']]==[r['shooting'] for r in previous['records']]
    for path,wanted in protected.items():assert digest(ROOT/path)==wanted,path
    target=ROOT/'integration/results/combined_recorded_v2.json'
    if target.exists():assert read(target)==payload,'Use a new snapshot version for changed results.'
    else:save(target,payload)
    pd.DataFrame(rows).to_csv(OUT/'court_summary.csv',index=False)
    print(json.dumps(payload['summary'],indent=2),flush=True)
    print(pd.DataFrame(rows)[['shot_id','release_frame','identity_status','mapping_status','reason']].to_string(index=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['pose','court','combine','pick-restart'])
    args=parser.parse_args()
    {'pose':pose,'court':court,'combine':combine_full,'pick-restart':pick_restart}[args.stage]()


def pick_restart():
    """Let the user place exact corners with the teammate's existing picker.

    Enter saves an unconfirmed draft, not an applied calibration. The two
    rejected assistant proposals are not used to process any court frame.
    """
    import cv2
    from tools.calibration_picker import pick_corners, calibration_preview
    protocol,_,_=verify_inputs()
    assert digest(VIDEO)==protocol['video_sha256']
    capture=cv2.VideoCapture(str(VIDEO))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES,9120);ok,frame=capture.read()
        assert ok,'Could not decode the review frame.'
    finally:capture.release()
    print('Click A, B, C, D in perimeter order. Wheel zooms; U undoes; Enter saves a draft; Esc cancels.',flush=True)
    points=pick_corners(frame)
    if points is None:
        print('Cancelled; no calibration changed.');return
    OUT.mkdir(parents=True,exist_ok=True)
    draft=OUT/'calibration_restart_user_draft.json'
    if draft.exists():
        raise FileExistsError('A user draft already exists. Review it before creating another.')
    save(draft,dict(source_video=VIDEO.relative_to(ROOT).as_posix(),source_sha256=protocol['video_sha256'],
        reference_frame=9120,source_size=protocol['source_size'],confirmed=False,reviewer='Justin',points=points,
        status='User-selected draft; verify displayed preview before applying.'))
    cv2.imwrite(str(OUT/'calibration_restart_user_preview.jpg'),calibration_preview(frame,points))
    print(f'Draft saved: {draft}\nNo court replay or model changes were made.',flush=True)


if __name__=='__main__':main()
