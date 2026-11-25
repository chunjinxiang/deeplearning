"""Isolated replay: test actual-detection recovery, never geometric outcomes."""
from pathlib import Path
import json,sys,importlib.util,math,collections
import numpy as np
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'outputs/live_rehearsal_20261124_v1'
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('tracking_engine',ROOT/'live-demo/engine.py');eng=importlib.util.module_from_spec(spec);spec.loader.exec_module(eng)
eng.ASSETS=ROOT/'outputs/room_observed_window_v4/package_check/CourtVision-dashboard/live-demo/assets'
models=eng.Models('cpu')
from courtvision.core import Detection
import courtvision.live_recovery as recovery
from courtvision.room_inputs import score_room_input
original=recovery.recovery_head_detections
base=json.loads((OUT/'baseline.json').read_text())
lines=[json.loads(l) for l in Path.home()/'Downloads/20261124T134010Z-0b6213fc.jsonl'.open()]
frames=[r for r in lines if r['kind']=='frame']
makes={2,3,4,7,10,11,15,16};unknown={6,12}
truth=[dict(shot=i,actual=None if i in unknown else 'made' if i in makes else 'missed',
            label_source='user confirmed from numbered full-action screen replay; uncertain explicitly excluded',
            event_id=e['event_id'],anchor_tick=e['anchor_tick'],screen_anchor_seconds=e['anchor_tick']/30+10.5)
       for i,e in enumerate(base['events'],1)]
(OUT/'confirmed_outcomes.json').write_text(json.dumps(truth,indent=2))

class Recover:
 def __init__(self,mode):self.mode=mode;self.tick=0;self.players=[]
 def __call__(self,detections,hoop):
  if self.mode=='baseline':return original(detections,hoop)
  w=hoop[2]-hoop[0];cx=(hoop[0]+hoop[2])/2;rim=hoop[1]
  self.players=[p for p in self.players if self.tick-p['last']<=6]
  remove=[]
  for d in detections:
   if d.label!='player' or d.confidence>=.5:continue
   x1,y1,x2,y2=d.xyxy
   if not(x1<=cx<=x2 and y1<=rim<=y2):continue
   if self.mode=='weak_basket':remove.append(d);continue
   # Persistent, low confidence box fixed around the selected basket.
   match=next((p for p in self.players if math.dist(p['origin'],d.center)<.2*w),None)
   if match is None:self.players.append(dict(origin=d.center,first=self.tick,last=self.tick,count=1));continue
   match['last']=self.tick;match['count']+=1
   if self.tick-match['first']>=30 and match['count']>=15:remove.append(d)
  return original([d for d in detections if d not in remove],hoop)

results={}
for mode in ['baseline','weak_basket','persistent_weak_basket']:
 filter=Recover(mode);recovery.recovery_head_detections=filter
 s=eng.LiveSession(models,1280,'cnn',room_recovery=True);cases=[]
 def capture(xy,a,b,h,t,ps):
  ps=tuple(ps);cases.append(dict(event_id=s.recovery.counter+1,start=a,end=b,hoop=list(h),anchor=t,positions=[[a+j,*map(float,p)] for j,p in enumerate(xy) if np.isfinite(p).all()],points=[list(p) for p in ps if a<=p[0]<=b]))
  return score_room_input(models,xy,a,b,h,t,ps,'cnn')
 s.recovery.room_score=capture
 for f in frames:
  filter.tick=round(f['seconds']*30)
  s.update_detections([Detection(d['label'],d['confidence'],tuple(d['xyxy'])) for d in f['accepted_detections']],f['seconds'])
 s.finish();events=sorted(s.recovery.events,key=lambda e:e['anchor_tick']);matched=set();rows=[]
 for tr in truth:
  near=[(j,e) for j,e in enumerate(events) if j not in matched and abs(e['anchor_tick']-tr['anchor_tick'])<=30]
  if near:
   j,e=min(near,key=lambda z:abs(z[1]['anchor_tick']-tr['anchor_tick']));matched.add(j);pred=e['predictions']['cnn']['predicted']
  else:pred='not_detected'
  rows.append(dict(**tr,predicted=pred))
 results[mode]=dict(rows=rows,events=events,cases=cases,extra=len(events)-len(matched))
 print(mode, 'correct',sum(r['actual']==r['predicted'] for r in rows if r['actual']), 'extra',len(events)-len(matched),[(r['shot'],r['predicted']) for r in rows],flush=True)
 (OUT/'tracking_trials.json').write_text(json.dumps(results,indent=2))
recovery.recovery_head_detections=original
