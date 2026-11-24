"""Score fixed attempts after removing low-confidence measured inputs only."""
from pathlib import Path
import json,sys,importlib.util
import numpy as np
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'outputs/live_rehearsal_20261124_v1';sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('input_conf_engine',ROOT/'live-demo/engine.py');eng=importlib.util.module_from_spec(spec);spec.loader.exec_module(eng)
eng.ASSETS=ROOT/'outputs/room_observed_window_v4/package_check/CourtVision-dashboard/live-demo/assets';models=eng.Models('cpu')
from courtvision.room_inputs import score_room_input
files={'new':Path.home()/'Downloads/20261124T134010Z-0b6213fc.jsonl'}
if '--regression' in sys.argv:
 names={'demo2':'20261118T162258Z-1b5b7ff9','demo3':'20261121T065316Z-3740e8c1','demo4':'20261121T075632Z-0d923473','demo5':'20261121T084525Z-b4225e20','demo6':'20261121T092843Z-454fc3e7','demo7':'20261121T095906Z-f5ffc58e','demo8':'20261121T105250Z-79cfc9fb','demo9':'20261121T123524Z-2bbee7d2'}
 files={**{k:(Path.home()/'Downloads/Live_DemonstrationLogs')/(v+'.jsonl') for k,v in names.items()},**files}
cases=json.loads((OUT/'comparison_cases.json').read_text());truth=json.loads((OUT/'confirmed_outcomes.json').read_text());results=[]
for ds,path in files.items():
 cache={}
 for line in path.open():
  r=json.loads(line)
  if r['kind']!='frame':continue
  t=round(r['seconds']*30)
  if t not in cache:cache[t]=[(np.array([(d['xyxy'][0]+d['xyxy'][2])/2,(d['xyxy'][1]+d['xyxy'][3])/2]),d['confidence']) for d in r['accepted_detections'] if d['label']=='ball']
 def conf(p):
  vals=[v for xy,v in cache.get(p[0],[]) if np.linalg.norm(xy-np.array(p[1:]))<1.]
  return max(vals,default=1.) # Retain unmatched measurements rather than fabricate low confidence.
 for c in [c for c in cases if c['dataset']==ds]:
  actual=truth[c['shot']-1]['actual'] if ds=='new' else c['actual'];variants={}
  for threshold in [0,.2,.3,.4]:
   xy=np.full((c['end']-c['start']+1,2),np.nan)
   for p in c['positions']:
    if conf(p)>=threshold:xy[p[0]-c['start']]=p[1:]
   ps=[p for p in c['points'] if conf(p)>=threshold]
   result=score_room_input(models,xy,c['start'],c['end'],c['hoop'],c['anchor'],ps,'cnn')
   variants[str(threshold)]=result['predictions']['cnn']
  results.append(dict(dataset=ds,shot=c['shot'],actual=actual,variants=variants))
 for threshold in ['0','0.2','0.3','0.4']:
  rr=[r for r in results if r['dataset']==ds and r['actual']]
  lost=[r['shot'] for r in rr if r['variants']['0']['predicted']==r['actual']!=r['variants'][threshold]['predicted']]
  gain=[r['shot'] for r in rr if r['variants'][threshold]['predicted']==r['actual']!=r['variants']['0']['predicted']]
  print(ds,threshold,'correct',sum(r['variants'][threshold]['predicted']==r['actual'] for r in rr),'lost',lost,'gain',gain,flush=True)
(OUT/('input_confidence_regression.json' if '--regression' in sys.argv else 'input_confidence_trials.json')).write_text(json.dumps(results,indent=2))
