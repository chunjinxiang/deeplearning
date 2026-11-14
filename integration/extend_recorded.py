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


def court():
    """Replay cached detections from the existing confirmed calibration frame."""
    from courtvision.backend.service import CourtVisionService
    from courtvision.backend.detection import UnavailableDetector
    protocol, events, protected = verify_inputs()
    folder=OUT/'court';folder.mkdir(parents=True,exist_ok=True)
    calibration_path=ROOT/'integration/calibration_practice_restart_v1.json'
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


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['pose','court'])
    args=parser.parse_args()
    {'pose':pose,'court':court}[args.stage]()


if __name__=='__main__':main()
