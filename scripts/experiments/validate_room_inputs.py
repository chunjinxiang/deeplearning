"""Replay the miniature input profile and protect all saved court baselines.

Needs original local logs/caches, not rerun detections from screen recordings.
Outcome labels are assistant visual reviews, not user-confirmed ground truth.
"""
from pathlib import Path
import argparse, hashlib, importlib.util, json, sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from courtvision.core import Detection
from app.live.regions import ShootingRegions

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--assets',type=Path,required=True)
    parser.add_argument('--logs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--court',action='store_true')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    spec=importlib.util.spec_from_file_location('room_profile_engine',ROOT/'live-demo/engine.py')
    engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine)
    engine.ASSETS=args.assets;models=engine.Models('cpu')
    report=dict(room=[],court=[],cutoffs=[],inputs={},frozen={})
    frozen=json.loads((ROOT/'docs/data/mini_room_tracking_v1/protected.json').read_text())
    for name,expected in frozen.items():
        path=ROOT/name
        if not path.is_file():path=args.assets.parents[1]/name
        assert digest(path)==expected,name
        report['frozen'][name]=expected
    labels=json.loads((ROOT/'docs/data/room_input_profile_v1/reviewed_outcomes.json').read_text())
    old_all=json.loads((ROOT/'outputs/room_tracking_recovery_v2/production/events.json').read_text())
    old_new=json.loads((ROOT/'outputs/room_outcome_diagnosis_20261121/events.json').read_text())
    all_events={}
    for dataset,stem in [('demo2','20261118T162258Z-1b5b7ff9'),('demo3','20261121T065316Z-3740e8c1')]:
        path=args.logs/(stem+'.jsonl');report['inputs'][str(path)]=digest(path)
        log=[json.loads(x) for x in path.read_text().splitlines()]
        obs=[(r['seconds'],[Detection(d['label'],d['confidence'],tuple(d['xyxy'])) for d in r['accepted_detections']]) for r in log if r['kind']=='frame']
        original=old_all['room::combined'] if dataset=='demo2' else old_new[stem+'::room_off']
        for model in ['gru','cnn']:
            session=engine.LiveSession(models,1280,model,room_recovery=True)
            for t,ds in obs:session.update_detections(ds,t)
            final=session.finish();assert final==session.finish() and final['pending']==0
            events=sorted(session.recovery.events,key=lambda e:e['anchor_tick'])
            assert len(events)==len(original)
            changes=[]
            for index,(e,old,truth) in enumerate(zip(events,original,labels[dataset]),1):
                assert e['anchor_tick']==old['anchor_tick'] and e['positions']==old['positions']
                assert abs(e['anchor_tick']/30-truth['log_basket_seconds'])<.8
                if dataset=='demo2':baseline=old['predictions'][model]['predicted']
                else:baseline=old['diagnosis'][model]['predicted']
                actual=truth['outcome'];pred=e['predictions'][model]
                changes.append(dict(shot=index,actual=actual,previous=baseline,updated=pred['predicted'],reason=pred['reason'],observed=pred['observed'],
                                    post_contact_observations=e['room_input']['post_contact_observations']))
            correct=lambda key:sum(x[key]==x['actual'] for x in changes)
            row=dict(dataset=dataset,model=model,attempts=len(events),previous_correct=correct('previous'),correct=correct('updated'),
                     unknown=sum(x['updated']=='unknown' for x in changes),
                     wrong=sum(x['updated'] not in ['unknown',x['actual']] for x in changes),
                     lost_correct=[x['shot'] for x in changes if x['previous']==x['actual']!=x['updated']],
                     made_correct=sum(x['actual']=='made' and x['updated']=='made' for x in changes),
                     missed_correct=sum(x['actual']=='missed' and x['updated']=='missed' for x in changes),
                     rows=changes)
            report['room'].append(row);all_events[dataset+'::'+model]=events
            print({k:v for k,v in row.items() if k!='rows'},flush=True)
        # Actual recording cutoffs: no artificial future ticks and idempotent Stop.
        for shot in [2,4]:
            anchor=original[shot-1]['anchor_tick']/30
            for delta in [.1,.7]:
                session=engine.LiveSession(models,1280,'cnn',room_recovery=True)
                for t,ds in obs:
                    if t>anchor+delta:break
                    session.update_detections(ds,t)
                final=session.finish();assert final==session.finish() and final['pending']==0
                recent=[e for e in session.recovery.events if abs(e['anchor_tick']/30-anchor)<.8]
                assert recent,(dataset,shot,delta)
                for e in recent:
                    assert e['end_tick']<=session.recovery.last_tick
                    if not e['ending_complete']:assert e['predictions']['cnn']['predicted']=='unknown'
                report['cutoffs'].append(dict(dataset=dataset,shot=shot,seconds_after_anchor=delta,results=[e['predictions']['cnn'] for e in recent]))
    if args.court:
        reference=json.loads((ROOT/'docs/data/room_tracking_recovery_v2/report.json').read_text())['verification']['baseline_fingerprints']
        datasets=[('court21',ROOT/'outputs/upload_long_clip_v1/detections.jsonl',3840),('court44',ROOT/'outputs/live_development_replay_v1/detections.jsonl',1280)]
        protocol=json.loads((ROOT/'outputs/new_visit_live_cnn_gru_v1/protocol.json').read_text())
        datasets += [(clip['clip_id'],ROOT/'outputs/new_visit_live_cnn_gru_v1'/clip['clip_id']/'detections.jsonl',1280) for clip in protocol['clips']]
        for name,path,width in datasets:
            report['inputs'][str(path)]=digest(path)
            rows=[json.loads(x) for x in path.read_text().splitlines()]
            region=ShootingRegions(name=='court21')
            if name=='court21':
                region.shape=(2160,3840);region.frame_id=0
                region.configure(dict(frame_id=0,confirmed=True,basket=[1230,690,1485,870],shooting=[0,0,3840,2160]))
            obs=[(r['seconds'],region.filter([Detection(d['label'],d['confidence'],tuple(d['xyxy'])) for d in r['detections']])) for r in rows]
            for fps,stride in ([(30,1)] if name.startswith('court') else [(30,1),(10,3),(5,6)]):
                s=engine.LiveSession(models,width,'gru')
                def both(xy,a,b,h):
                    return dict(predictions={m:dict(predicted=p if p in ['made','missed'] else 'unknown',reason='neural_model' if p in ['made','missed'] else 'insufficient_track',observed=n) for m in ['gru','cnn'] for p,n in [models.score(xy,a,b,h,m)]})
                s.recovery.score=both
                for t,ds in obs:
                    if round(t*30)%stride==0:s.update_detections(ds,t)
                final=s.finish();assert final==s.finish() and final['pending']==0
                key=f'{name}::baseline' if name.startswith('court') else f'{name}::{fps}::baseline'
                fingerprint=hashlib.sha256(json.dumps(s.recovery.events,sort_keys=True).encode()).hexdigest()
                assert fingerprint==reference[key],key
                report['court'].append(dict(dataset=name,fps=fps,events=len(s.recovery.events),both_models_exact=True,sha256=fingerprint))
                print('Unchanged',key,flush=True)
    (args.output/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    (args.output/'events.json').write_text(json.dumps(all_events,indent=2),encoding='utf8')

if __name__=='__main__':main()
