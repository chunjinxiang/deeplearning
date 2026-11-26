"""24 Nov rehearsal audit: test detector-confidence alternatives on the rehearsal log (and earlier logs with --regression)."""
from pathlib import Path
import json,sys,importlib.util
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'outputs/live_rehearsal_20261124_v1';sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('confidence_engine',ROOT/'live-demo/engine.py');eng=importlib.util.module_from_spec(spec);spec.loader.exec_module(eng)
eng.ASSETS=ROOT/'outputs/room_observed_window_v4/package_check/CourtVision-dashboard/live-demo/assets';models=eng.Models('cpu')
from courtvision.core import Detection
files={'new':Path.home()/'Downloads/20261124T134010Z-0b6213fc.jsonl'}
if '--regression' in sys.argv:
 names={'demo2':'20261118T162258Z-1b5b7ff9','demo3':'20261121T065316Z-3740e8c1','demo4':'20261121T075632Z-0d923473','demo5':'20261121T084525Z-b4225e20','demo6':'20261121T092843Z-454fc3e7','demo7':'20261121T095906Z-f5ffc58e','demo8':'20261121T105250Z-79cfc9fb','demo9':'20261121T123524Z-2bbee7d2'}
 files={**{k:(Path.home()/'Downloads/Live_DemonstrationLogs')/(v+'.jsonl') for k,v in names.items()},**files}
cases=json.loads((OUT/'comparison_cases.json').read_text());truth=json.loads((OUT/'confirmed_outcomes.json').read_text())
results={}
for ds,path in files.items():
 sessions={v:eng.LiveSession(models,1280,'cnn',room_recovery=True) for v in ['baseline','min_020','min_030','min_040','prefer_strong']}
 for line in path.open():
  r=json.loads(line)
  if r['kind']!='frame':continue
  detections=[Detection(d['label'],d['confidence'],tuple(d['xyxy'])) for d in r['accepted_detections']]
  for v,s in sessions.items():
   threshold={'baseline':.1,'min_020':.2,'min_030':.3,'min_040':.4,'prefer_strong':.25 if any(d.label=='ball' and d.confidence>=.5 for d in detections) else .1}[v]
   selected=[d for d in detections if d.label!='ball' or d.confidence>=threshold]
   s.update_detections(selected,r['seconds'])
 for s in sessions.values():s.finish()
 base=sorted(sessions['baseline'].recovery.events,key=lambda e:e['anchor_tick']);dsout={}
 for v,s in sessions.items():
  events=sorted(s.recovery.events,key=lambda e:e['anchor_tick']);used=set();rows=[]
  for i,b in enumerate(base,1):
   labels=([r for r in truth if r['shot']==i] if ds=='new' else [c for c in cases if c['dataset']==ds and abs(c['anchor']-b['anchor_tick'])<=30])
   assert len(labels)<=1,(ds,i)
   actual=labels[0]['actual'] if labels else None;shot=labels[0]['shot'] if labels else i
   near=[(j,e) for j,e in enumerate(events) if j not in used and abs(e['anchor_tick']-b['anchor_tick'])<=30]
   if near:j,e=min(near,key=lambda z:abs(z[1]['anchor_tick']-b['anchor_tick']));used.add(j);pred=e['predictions']['cnn']['predicted']
   else:pred='not_detected'
   rows.append(dict(dataset=ds,shot=shot,actual=actual,baseline=b['predictions']['cnn']['predicted'],predicted=pred))
  lost=[r['shot'] for r in rows if r['actual'] and r['baseline']==r['actual']!=r['predicted']]
  gained=[r['shot'] for r in rows if r['actual'] and r['predicted']==r['actual']!=r['baseline']]
  dsout[v]=dict(rows=rows,events=events,extra=len(events)-len(used),lost=lost,gained=gained)
  print(ds,v,'correct',sum(r['actual']==r['predicted'] for r in rows if r['actual']),'lost',lost,'gain',gained,'extra',len(events)-len(used),flush=True)
 results[ds]=dsout
 (OUT/('confidence_regression.json' if '--regression' in sys.argv else 'confidence_trials.json')).write_text(json.dumps(results,indent=2))
