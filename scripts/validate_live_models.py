"""Verify both selectable frozen models through the deployed LiveSession; no training.

Run from the project root with the video environment. Requires the previous
notebook experiment artifacts. This is an integration regression, not a new test set.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import sys
import time

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'live-demo'))
from engine import Models, LiveSession
from courtvision.core import Detection

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,value):path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')

def main():
    report=ROOT/'outputs/live_proposal_recovery_report_v1'
    out=ROOT/'outputs/live_model_options_integration_v1';out.mkdir(exist_ok=True)
    # The previous evidence remains immutable even while application code evolves.
    prior=json.loads((report/'complete.json').read_text(encoding='utf-8'))
    for name,digest in prior['files'].items():assert sha(report/name)==digest,name
    protected={str(p.relative_to(ROOT)):sha(p) for folder in [
        ROOT/'live-demo/assets/combined', ROOT/'live-demo/assets/cnn',
        ROOT/'outputs/gru_combined_reflected_long_v1', ROOT/'outputs/trajectory_architecture_comparison_v1']
        for p in folder.glob('*') if p.is_file()}
    detector=ROOT/'live-demo/assets/best_custom_v2.pt'
    protected[str(detector.relative_to(ROOT))]=sha(detector)
    expected=json.loads((report/'events.json').read_text(encoding='utf-8'))
    expected=[e for e in expected if e['variant']=='guarded_secondary']
    import torch
    torch.set_num_threads(2)
    model=Models('cpu')
    rows=[];ends=[];checked=0;changed=[];started=time.monotonic()
    for clip in sorted({e['clip_id'] for e in expected}):
        source=(ROOT/'outputs/live_development_replay_v1' if clip=='development' else
                ROOT/'outputs/new_visit_live_cnn_gru_v1'/clip)
        cache=[json.loads(line) for line in (source/'detections.jsonl').read_text().splitlines()]
        for mode,stride in [('all_frames',1),('every_3_ticks',3),('every_6_ticks',6)]:
            for model_name in ['gru','cnn']:
                session=LiveSession(model,1280,model_name);old_ids=set();retractions=0;frames=0
                for entry in cache:
                    if entry['tick']%stride:continue
                    dets=[Detection(d['label'],d['confidence'],tuple(d['xyxy'])) for d in entry['detections']]
                    view=session.update_detections(dets,entry['tick']/30)
                    ids={e['id'] for e in view['events']}
                    if old_ids-ids:
                        retractions+=len(old_ids-ids)
                        changed.append(dict(model=model_name,clip=clip,mode=mode,tick=entry['tick'],removed=sorted(old_ids-ids)))
                    assert sum(view['counts'].values())==len(ids)==len(view['events'])
                    old_ids=ids;frames+=1
                before=session.snapshot();final=session.finish()
                assert final==session.finish()
                assert final['closed'] and final['pending']==0 and final['model']==model_name
                original=[e for e in expected if e['clip_id']==clip and e['mode']==mode]
                actual=session.recovery.events
                assert len(original)==len(actual),(clip,mode,len(original),len(actual))
                for old,new in zip(original,actual):
                    for field in ['event_id','start_tick','end_tick','requested_end_tick','anchor_tick','source','terminal','ending_complete','emitted_tick']:
                        assert old[field]==new[field],(clip,mode,field)
                    np.testing.assert_array_equal(old['positions'],new['positions'])
                    np.testing.assert_array_equal(old['hoop'],new['hoop'])
                    pred=old['predictions']['original::'+{'gru':'Working GRU','cnn':'1D CNN'}[model_name]]
                    got=new['predictions'][model_name]
                    assert (pred['predicted'],pred['reason'])==(got['predicted'],got['reason']),(clip,mode,new['event_id'])
                    # Actual feature bytes must match the earlier frozen evaluation.
                    a,b=new['start_tick'],new['end_tick'];xy=np.full((b-a+1,2),np.nan)
                    for tick,x,y in new['positions']:xy[tick-a]=[x,y]
                    sampled,_,_=model.sampler.sample_basket_window(xy,a,b,new['hoop'],30,.75,1.25)
                    features=model.sampler.trajectory_features(xy,a,sampled,new['hoop'])
                    assert hashlib.sha256(features.tobytes()).hexdigest()==pred['feature_sha256']
                    checked+=1
                    if new['terminal']:
                        ends.append(dict(model=model_name,clip=clip,mode=mode,event_id=new['event_id'],
                            end_seconds=b/30,requested_seconds=new['requested_end_tick']/30,
                            predicted=got['predicted'],reason=got['reason']))
                rows.append(dict(model=model_name,clip=clip,mode=mode,frames=frames,events=len(actual),
                    pending_before_stop=before['pending'],pending_after_stop=final['pending'],
                    made=final['counts']['made'],missed=final['counts']['missed'],unknown=final['counts']['unknown'],
                    replaced_during_playback=retractions,identical_to_notebook=True))
                save(out/f'{model_name}_{clip}_{mode}_final.json',final)
                print(model_name,clip,mode,'parity passed;',len(actual),'events; pending',before['pending'],'->',final['pending'],flush=True)
    assert protected=={name:sha(ROOT/name) for name in protected}
    pd.DataFrame(rows).to_csv(out/'replays.csv',index=False)
    pd.DataFrame(ends).to_csv(out/'ending_events.csv',index=False)
    save(out/'replacements.json',changed)
    code=['courtvision/live_recovery.py','live-demo/engine.py','live-demo/run.py',
          'live-demo/camera.js','live-demo/session.js','live-demo/index.html','scripts/validate_live_models.py','courtvision/trajectory_cnn.py']
    result=dict(replays=len(rows),events_verified=checked,models=["gru","cnn"],feature_bytes_match=True,
        predictions_match=True,pending_after_stop=0,finish_idempotent=True,
        model_files_unchanged=True,model_hashes=protected,
        source_sha256={name:sha(ROOT/name) for name in code},
        previous_evidence_sha256=sha(report/'complete.json'),seconds=round(time.monotonic()-started,2))
    save(out/'verification.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['model_hashes','source_sha256']},indent=2))

if __name__=='__main__':main()
