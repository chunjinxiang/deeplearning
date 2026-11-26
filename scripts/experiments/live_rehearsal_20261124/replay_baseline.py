"""24 Nov rehearsal audit: verify logged source/weight hashes and reproduce the logged live outcomes frame by frame."""
from pathlib import Path
import sys,json,hashlib,importlib.util
import numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
OUT=ROOT/'outputs/live_rehearsal_20261124_v1'
PKG=ROOT/'outputs/room_observed_window_v4/package_check/CourtVision-dashboard'
spec=importlib.util.spec_from_file_location('audit_engine',ROOT/'live-demo/engine.py');eng=importlib.util.module_from_spec(spec);spec.loader.exec_module(eng);eng.ASSETS=PKG/'live-demo/assets'
models=eng.Models('cpu')
from courtvision.core import Detection
from courtvision.room_inputs import score_room_input
path=Path.home()/'Downloads/20261124T134010Z-0b6213fc.jsonl'
rows=[json.loads(line) for line in path.open()];head=rows[0]
for name,h in head['sha256'].items():
 p=ROOT/name
 if not p.is_file():p=PKG/name
 assert hashlib.sha256(p.read_bytes()).hexdigest()==h,name
frames=[r for r in rows if r['kind']=='frame'];s=eng.LiveSession(models,frames[0]['shape'][1],head['model'],room_recovery=head['room_recovery'])
cases=[]
def capture(xy,a,b,h,t,ps):
 ps=tuple(ps)
 cases.append(dict(event_id=s.recovery.counter+1,start=a,end=b,hoop=list(h),anchor=t,positions=[[a+j,*map(float,p)] for j,p in enumerate(xy) if np.isfinite(p).all()],points=[list(p) for p in ps if a<=p[0]<=b]))
 return score_room_input(models,xy,a,b,h,t,ps,'cnn')
s.recovery.room_score=capture
diff=[]
for i,r in enumerate(frames):
 ds=[Detection(d['label'],d['confidence'],tuple(d['xyxy'])) for d in r['accepted_detections']]
 v=s.update_detections(ds,r['seconds'])
 # Scores can differ by a few float ULPs across machines. Check discrete outputs
 # and source evidence separately, do not demand bit-exact floating point scores.
 simple=lambda v: [(e['id'],e['predicted'],e['reason'],e['observed']) for e in v['events']]
 if simple(v)!=simple(r['view']):diff.append(i)
 if i%1500==0:print('Replayed',i,'/',len(frames),flush=True)
final=s.finish();assert not diff,diff[:10];assert simple(final)==simple(rows[-1]['view'])
assert final['counts']==rows[-1]['view']['counts'] and final['pending']==0
events=sorted(s.recovery.events,key=lambda e:e['anchor_tick'])
(OUT/'baseline.json').write_text(json.dumps(dict(log_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),frames=len(frames),reproduced=True,final=final,events=events,rejected=s.recovery.rejected,cases=cases),indent=2))
for i,e in enumerate(events,1):
 c=next(c for c in cases if c['event_id']==e['event_id']);xy=np.full((c['end']-c['start']+1,2),np.nan)
 for t,x,y in c['positions']:xy[t-c['start']]=[x,y]
 gru=score_room_input(models,xy,c['start'],c['end'],c['hoop'],c['anchor'],c['points'],'gru')['predictions']['gru']
 e['comparison_gru']=gru
 print(i,'id',e['event_id'],'anchor',round(e['anchor_tick']/30,3),'CNN',e['predictions']['cnn']['predicted'],'GRU',gru['predicted'],flush=True)
(OUT/'baseline.json').write_text(json.dumps(dict(log_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),frames=len(frames),reproduced=True,final=final,events=events,rejected=s.recovery.rejected,cases=cases),indent=2))
