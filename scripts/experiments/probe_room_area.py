"""Diagnostic only: selected-area and alternate-track ablations on a saved room log."""
from pathlib import Path
import sys,json,importlib.util,numpy as np
import argparse
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
parser=argparse.ArgumentParser(description='Diagnostic-only selected-area and alternate-track ablations.')
parser.add_argument('--log',type=Path,required=True)
parser.add_argument('--assets',type=Path,required=True)
parser.add_argument('--replay-output',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args();OUT=args.output;OUT.mkdir(parents=True,exist_ok=True)
from courtvision.core import Detection
from app.live.regions import ShootingRegions
spec=importlib.util.spec_from_file_location('region_probe_engine',ROOT/'live-demo/engine.py');e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
e.ASSETS=args.assets;models=e.Models('cpu')
rows=[json.loads(x) for x in args.log.read_text().splitlines()];frames=[r for r in rows if r['kind']=='frame']
base=json.loads((args.replay_output/'events.json').read_text())[args.log.stem+'::room_off'];basket=frames[0]['regions']['basket'];original=frames[0]['regions']['shooting'];w=basket[2]-basket[0]
results={}
for name,area in [('original',original),('expand_left', [max(0,original[0]-2*w),original[1],original[2],original[3]]),('full_frame',[0,0,1280,720])]:
 region=ShootingRegions(True);region.shape=(720,1280);region.frame_id=0;region.configure(dict(frame_id=0,confirmed=True,basket=basket,shooting=area))
 s=e.LiveSession(models,1280,'gru',room_recovery=True);history={}
 for r in frames:
  ds=[Detection(d['label'],d['confidence'],tuple(d['xyxy'])) for d in r['detections']];s.update_detections(region.filter(ds),r['seconds'])
  history.update({int(t):(x,y) for t,x,y in s.recovery.secondary.history})
 final=s.finish();used=set();out=[]
 for idx,old in enumerate(base,1):
  near=min(s.recovery.events,key=lambda z:abs(z['anchor_tick']-old['anchor_tick']),default=None)
  if near is None or abs(near['anchor_tick']-old['anchor_tick'])>24 or near['event_id'] in used:out.append(dict(shot=idx,matched=False));continue
  used.add(near['event_id']);a,b=near['start_tick'],near['end_tick'];row=dict(shot=idx,matched=True,event_id=near['event_id'],source=near['source'])
  for mode in ['selected','secondary_same_window']:
   xy=np.full((b-a+1,2),np.nan)
   points=near['positions'] if mode=='selected' else [[t,*history[t]] for t in sorted(history) if a<=t<=b]
   for t,x,y in points:xy[t-a]=[x,y]
   fs,anchor,_=models.sampler.sample_basket_window(xy,a,b,near['hoop'],30,.75,1.25);raw=models.sampler.trajectory_features(xy,a,fs,near['hoop'])
   row[mode]=dict(observed=int(raw[:,4].sum()),anchor_tick=anchor,**{m:models.classifiers[m].predict(raw[None])[0] for m in ['gru','cnn']})
  out.append(row)
 results[name]=dict(area=area,events=len(s.recovery.events),counts=final['counts'],final_primary_trail=final['trail'],final_secondary_trail=final['recovery_trail'],extra_unmatched_to_original=len(s.recovery.events)-len(used),attempts=out)
 print(name,'events',len(s.recovery.events),'counts',final['counts'],'matched',len(used),flush=True)
 print([(r['shot'],r['selected']['gru']['predicted'],round(r['selected']['gru']['made_score'],3),r['selected']['observed'],r['secondary_same_window']['gru']['predicted'],r['secondary_same_window']['observed']) for r in out if r['matched']],flush=True)
(OUT/'region_probe.json').write_text(json.dumps(results,indent=2))
