"""Controlled frozen-model before/after replay, including real recording prefixes."""
from pathlib import Path
import json,sys,importlib.util,hashlib,time
import numpy as np
ROOT=Path(__file__).resolve().parents[1];WORK=ROOT/'outputs'
sys.path.insert(0,str(ROOT))
from app.live.service import DashboardLiveService
from app.live.regions import ShootingRegions
from courtvision.core import Detection
from courtvision.uploads.evaluation import evaluate

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod.RecoverySession

def main():
    out=WORK/'window_completion_v1';out.mkdir(exist_ok=True)
    models,Session=DashboardLiveService('cpu')._load()
    classes={'before':load(ROOT/'docs/upload_validation/window_completion_v1/recovery_before.py','recovery_baseline'),
             'after':load(ROOT/'courtvision/live_recovery.py','recovery_candidate')}
    factory_globals=Session.__init__.__globals__;original=factory_globals['RecoverySession']
    manifest=json.loads((ROOT/'deploy/assets/ASSETS_MANIFEST.json').read_text());protected={e['path']:hashlib.sha256((ROOT/e['path']).read_bytes()).hexdigest() for e in manifest['files']}
    def observations(path,width,height,basket,key='detections'):
        region=ShootingRegions(True);region.frame_id=0;region.shape=(height,width)
        region.configure(dict(frame_id=0,confirmed=True,basket=basket,shooting=[0,0,width,height]))
        result=[]
        for row in map(json.loads,path.read_text().splitlines()):
            ds=region.filter([Detection(d['label'],d['confidence'],tuple(d['xyxy'])) for d in row[key]])
            result.append((row['seconds'],ds))
        return result
    long=observations(ROOT/'outputs/upload_long_clip_v1/detections.jsonl',3840,2160,[1230,690,1485,870])
    short=observations(ROOT/'outputs/upload_input_diagnosis_v1/detector_observations.jsonl',1280,720,[410,230,495,290],'native')
    oldreport=json.loads((ROOT/'docs/upload_validation/long_clip_v1/report.json').read_text())
    labels=[dict(id=r['shot_id'],start_seconds=int(r['start_frame'])/30,end_seconds=int(r['end_frame'])/30,outcome=r['outcome']) for r in oldreport['labels']]
    def run(rows,width,variant):
        factory_globals['RecoverySession']=classes[variant]
        sessions={model:Session(models,width,model) for model in ['gru','cnn']}
        factory_globals['RecoverySession']=original
        for t,ds in rows:
            for s in sessions.values():s.update_detections(ds,t)
        output={}
        for model,s in sessions.items():
            snapshot=s.finish();assert snapshot==s.finish() and snapshot['pending']==0
            events=sorted(s.recovery.events,key=lambda e:e['start_tick'])
            for e in events:
                assert e['end_tick']<=round(rows[-1][0]*30)
                assert all(p[0]<=e['end_tick'] for p in e['positions'])
                if variant=='after' and not e['ending_complete']:assert e['predictions'][model]['predicted']=='unknown'
            output[model]=events
        return output
    def records(events,model):
        return [dict(shot_id=str(e['event_id']),shooting=dict(outcome=e['predictions'][model]['predicted'] if e['ending_complete'] else 'unknown',
                    attempt_start_seconds=e['start_tick']/30,attempt_end_seconds=e['end_tick']/30),
                    playback=dict(start_seconds=e['start_tick']/30,end_seconds=e['end_tick']/30),
                    pose=dict(consistency_score=None),court=dict(xy=None)) for e in events]
    results={};rows=[];raw_arrays={};preservation=[]
    for variant in classes:
        results[variant]=run(long,3840,variant)
        for model,events in results[variant].items():
            m=evaluate(labels,records(events,model));lookup={r['label_id']:r for r in m['matches']}
            for label in labels:
                match=lookup.get(label['id']);event=next((e for e in events if str(e['event_id'])==(match or {}).get('shot_id')),None)
                row=dict(variant=variant,model=model,label_id=int(label['id']),actual=label['outcome'],predicted=match['predicted'] if match else 'not_detected',
                         event_id=event['event_id'] if event else None,correct=bool(match and match['predicted']==label['outcome']))
                if event:
                    a,b=event['start_tick'],event['end_tick'];xy=np.full((b-a+1,2),np.nan)
                    for t,x,y in event['positions']:xy[t-a]=[x,y]
                    fs,anchor,_=models.sampler.sample_basket_window(xy,a,b,event['hoop'],30,.75,1.25)
                    raw=models.sampler.trajectory_features(xy,a,fs,event['hoop'])
                    row.update(start=a,end=b,anchor=anchor,ending_complete=event['ending_complete'],terminal=event['terminal'],
                        emitted=event['emitted_tick'],made_score=models.classifiers[model].predict(raw[None])[0]['made_score'],
                        input_sha256=hashlib.sha256(raw.tobytes()).hexdigest())
                    raw_arrays[f'{variant}_{model}_{label["id"]}']=raw
                rows.append(row)
            print(variant,model,'correct',sum(r['correct'] for r in rows if r['variant']==variant and r['model']==model),
                  'unknown',m['unknown_matched'],'matched',m['matched_attempts'],'extras',m['extra_attempts'],flush=True)
    for model in ['gru','cnn']:
        before={r['label_id']:r for r in rows if r['variant']=='before' and r['model']==model}
        after={r['label_id']:r for r in rows if r['variant']=='after' and r['model']==model}
        lost=[sid for sid,r in before.items() if r['correct'] and not after[sid]['correct']]
        stable=[sid for sid,r in before.items() if r.get('ending_complete') and r['input_sha256']==after[sid]['input_sha256']]
        preservation.append(dict(model=model,lost_correct_ids=lost,unchanged_complete_input_ids=stable,
                                originally_complete=sum(r.get('ending_complete',False) for r in before.values())))
        assert not lost and len(stable)==20
    cutoffs=[('packaged_20s',short,1280,None),('native_20s',long[:600],3840,3)]
    for label_id in [11,12,15,18,19]:
        event=next(r for r in rows if r['variant']=='before' and r['model']=='gru' and r['label_id']==label_id)
        for delta in [-1,5,37,38,39]:
            last=event['anchor']+delta
            cutoffs.append((f'label_{label_id}_anchor_{delta:+d}',long[:last+1],3840,label_id))
    cutoff_results=[]
    for name,observed,width,target_id in cutoffs:
        for variant in ['before','after']:
            replay=run(observed,width,variant)
            for model,events in replay.items():
                if target_id is None:target=events[-1] if events else None
                else:
                    target_label=next(l for l in labels if int(l['id'])==target_id)
                    match=evaluate([target_label],records(events,model))['matches']
                    target=next((e for e in events if match and str(e['event_id'])==match[0]['shot_id']),None)
                cutoff_results.append(dict(case=name,variant=variant,model=model,last_tick=round(observed[-1][0]*30),
                    label_id=target_id,event_end=target['end_tick'] if target else None,anchor=target['anchor_tick'] if target else None,
                    ending_complete=target['ending_complete'] if target else False,
                    predicted=target['predictions'][model]['predicted'] if target and target['ending_complete'] else 'unknown',
                    reason=target['predictions'][model]['reason'] if target else 'not_detected',
                    no_future_points=all(p[0]<=round(observed[-1][0]*30) for e in events for p in e['positions'])))
        print('Cut-off checked:',name,flush=True)
    assert all(r['predicted']=='unknown' for r in cutoff_results if r['case'] in ['packaged_20s','native_20s'])
    assert all(r['no_future_points'] for r in cutoff_results)
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in protected.items())
    result=dict(per_shot=rows,preservation=preservation,cutoffs=cutoff_results,protected_unchanged=len(protected),
                policy='Extend only incomplete candidates, bounded by one existing post-anchor duration; no synthetic observations or learned-weight changes.')
    (out/'report.json').write_text(json.dumps(result,indent=2));(out/'events.json').write_text(json.dumps(results,indent=2))
    np.savez_compressed(out/'inputs.npz',**raw_arrays)
    print('Saved',out,flush=True)
if __name__=='__main__':main()
