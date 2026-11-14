"""Small, annotation-assisted pose integration test, never outcome training.

Run with the isolated integration Python: python -m integration.pose_recorded
The first six AUTOMATIC shooting events are queries. Later, disjoint labelled
shots supply provisional per-player references. Outcomes never select references.
Player/hand assignment uses the teammate's reviewed index, not a new re-ID model.
"""
from pathlib import Path
import hashlib
import json
import time

import cv2
import numpy as np
import pandas as pd

from courtvision.pose import datasets, extract, live, release
from app.pose.engine import frozen_scorer
from app.pose import environment

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/integration_recorded_v1'
VIDEO = ROOT / 'videos/practice_session_01_camera_a_first_330s.mov'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    differences=environment.differences()
    save(OUT/'pose_environment.json',dict(differences_from_full_freeze=differences,
        note='Core inference/numerical pins match; optional exports are omitted. Full SPL fingerprint not checked.'))
    if differences:
        print('Integration runtime differs from the complete pose lock; see pose_environment.json. '
              'This is an integration check, not a frozen-test score-parity claim.',flush=True)
    replay = ROOT/'outputs/live_development_replay_v1'
    protocol = json.loads((replay/'protocol.json').read_text())
    assert sha(VIDEO) == protocol['video_sha256'], 'Different source recording.'
    assert sha(replay/'all_frames_events.json') == json.loads((replay/'complete.json').read_text())['files']['all_frames_events.json']
    events = json.loads((replay/'all_frames_events.json').read_text())[:6]
    fps = protocol['source_fps']
    index = pd.read_csv(ROOT/'data/pose/shot_index.csv')
    index = index[index.video_id.str.lower().eq(VIDEO.name.lower())].copy()
    queries, identity = [], {}
    for e in events:
        a,b = (round(e[k]/30*fps) for k in ('start_tick','end_tick'))
        matches = index[(index.start_frame <= b) & (index.end_frame >= a)]
        if len(matches)!=1:
            raise ValueError('Query identity must have exactly one reviewed annotation match.')
        label = matches.iloc[0]
        identity[e['prediction_id']] = str(label.player_id)
        queries.append(dict(shot_uid=e['prediction_id'],video_id=VIDEO.name,
                            video_path=str(VIDEO.relative_to(ROOT)),fps=fps,start_frame=a,end_frame=b))
    last_query = max(q['end_frame'] for q in queries)
    references = index[index.start_frame > last_query + 120].groupby('player_id',sort=True).head(10)
    assert references.groupby('player_id').size().min() >= 10
    # Freeze inputs before extraction; a restart cannot silently reuse stale caches.
    selected = dict(source_sha256=protocol['video_sha256'], queries=queries,
                    reference_uids=references.shot_uid.tolist(), identity=identity,
                    hands=datasets.KNOWN_HAND, identity_basis='teammate reviewed player labels',
                    reference_status='provisional integration references, not approved good-form examples',
                    detector_sha256=extract.MODELS['yolo11m-pose'],imgsz=1280,
                    index_sha256=sha(ROOT/'data/pose/shot_index.csv'))
    selection_path=OUT/'pose_selection.json'
    if selection_path.exists():
        assert json.loads(selection_path.read_text())==selected, 'Use a new output version if inputs change.'
    else:
        save(selection_path,selected)
    to_extract=pd.concat([pd.DataFrame(queries), references],ignore_index=True)
    to_extract['fps']=fps
    extract.extract_shots(to_extract,out_dir=OUT/'pose_keypoints',quality_csv=OUT/'pose_quality.csv',
                          model_name='yolo11m-pose',device='cuda:0')

    def window(uid, a, b, player):
        with np.load(OUT/'pose_keypoints'/f'{uid}.npz',allow_pickle=False) as z:
            quality=json.loads(str(z['quality']))
            if quality['status']!='ok':
                return None,dict(status='unavailable',reason=quality.get('reason') or quality['status'])
            found=release.own_shot_release(z['frame_indices'],z['times'],z['keypoints'],int(a),int(b),
                                          side=datasets.KNOWN_HAND[player])
            if not found.found:
                return None,dict(status='unavailable',reason=found.reason)
            sequence,reason=live.shot_window(z['times'],z['keypoints'],found.time,datasets.KNOWN_HAND[player])
            frame=int(z['frame_indices'][found.frame])
            return sequence,dict(status='ready' if sequence is not None else 'unavailable',reason=reason,
                                 release_frame=frame,release_timestamp=float(found.time),
                                 shooter_box=z['boxes'][found.frame].tolist())

    model,calibration=frozen_scorer('v1-upper',device='cuda:0')
    assert model is not None, 'Missing frozen model: do not fall back silently.'
    scorers,reference_report={},{}
    for player,rows in references.groupby('player_id'):
        usable,ids=[],[]
        for r in rows.itertuples():
            sequence,info=window(r.shot_uid,r.start_frame,r.end_frame,player)
            if sequence is not None:
                usable.append(sequence); ids.append(r.shot_uid)
        reference_report[player]=dict(selected=rows.shot_uid.tolist(),usable=ids)
        if len(usable)>=live.MIN_PROFILE_SHOTS:
            # The same fitted form model/calibration and feedback implementation as pose/dev.
            scorers[player]=live.FormScorer(np.array(usable),b2=model,calibration=calibration,
                                           legs=live.final_part('lower'),identity=live.final_b2())
    results=[]
    for q in queries:
        player=identity[q['shot_uid']]
        sequence,info=window(q['shot_uid'],q['start_frame'],q['end_frame'],player)
        row=dict(shot_id=q['shot_uid'],source_sha256=protocol['video_sha256'],player=player,
                 identity_basis='annotation_assisted',model='v1-upper',**info)
        if sequence is not None and player in scorers:
            start=time.perf_counter()
            card=scorers[player].score(sequence)
            card.pop('map',None)
            row.update(status='scored_provisional_profile',card=card,scoring_seconds=time.perf_counter()-start)
        elif sequence is not None:
            row.update(status='unavailable',reason='insufficient usable profile references')
        results.append(row)
    save(OUT/'pose_sidecar.json',dict(source_sha256=protocol['video_sha256'],references=reference_report,events=results,
         note='Consistency relative to provisional reference shots; not form correctness or made/missed accuracy.'))
    print(pd.DataFrame([dict(shot_id=r['shot_id'],player=r['player'],status=r['status'],
                            consistency_score=r.get('card',{}).get('score'),reason=r.get('reason')) for r in results]).to_string(index=False))


if __name__=='__main__':
    main()
