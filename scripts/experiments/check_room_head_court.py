"""Court-mode guard: replay saved court detections and fail if any room-only scorer or head-recovery path is invoked."""
from pathlib import Path
import json,sys,hashlib,importlib.util
ROOT=Path(__file__).resolve().parents[2];PKG=ROOT/'outputs/room_observed_window_v4/package_check/CourtVision-dashboard';OUT=ROOT/'outputs/room_head_recovery_v1'
sys.path.insert(0,str(ROOT));import courtvision
from courtvision.core import Detection
from app.live.regions import ShootingRegions
spec=importlib.util.spec_from_file_location('court_engine',ROOT/'live-demo/engine.py');eng=importlib.util.module_from_spec(spec);spec.loader.exec_module(eng);eng.ASSETS=PKG/'live-demo/assets';models=eng.Models('cpu')
def forbidden(*args,**kwargs):raise AssertionError('Room scorer called in court mode')
eng.score_room_input=forbidden
import courtvision.live_recovery
courtvision.live_recovery.recovery_head_detections=forbidden
reference=json.loads((ROOT/'docs/data/room_tracking_recovery_v2/report.json').read_text())['verification']['baseline_fingerprints']
def load(path,basket=None):
 region=ShootingRegions(basket is not None)
 if basket:
  region.shape=(2160,3840);region.frame_id=0;region.configure(dict(frame_id=0,confirmed=True,basket=basket,shooting=[0,0,3840,2160]))
 rows=[]
 for line in path.read_text().splitlines():
  r=json.loads(line);rows.append((r['seconds'],region.filter([Detection(d['label'],d['confidence'],tuple(d['xyxy'])) for d in r['detections']])))
 return rows
results=[]
def check(name,rows,width,stride=1):
 s=eng.LiveSession(models,width,'cnn',room_recovery=False)
 def score(xy,a,b,h):
  return {'predictions':{m:{'predicted':p if p in ['made','missed'] else 'unknown','reason':'neural_model' if p in ['made','missed'] else 'insufficient_track','observed':n} for m in ['gru','cnn'] for p,n in [models.score(xy,a,b,h,m)]}}
 s.recovery.score=score;frames=0
 for t,ds in rows:
  if round(t*30)%stride==0:s.update_detections(ds,t);frames+=1
 final=s.finish();assert final==s.finish() and final['pending']==0
 events=s.recovery.events;digest=hashlib.sha256(json.dumps(events,sort_keys=True).encode()).hexdigest()
 assert digest==reference[name],name
 results.append(dict(case=name,frames=frames,events=len(events),exact_event_fingerprint=digest,unchanged=True))
 print(name,frames,len(events),'EXACT',flush=True)
check('court21::baseline',load(ROOT/'outputs/upload_long_clip_v1/detections.jsonl',[1230,690,1485,870]),3840)
check('court44::baseline',load(ROOT/'outputs/live_development_replay_v1/detections.jsonl'),1280)
protocol=json.loads((ROOT/'outputs/new_visit_live_cnn_gru_v1/protocol.json').read_text())
for clip in protocol['clips']:
 name=clip['clip_id'];rows=load(ROOT/f'outputs/new_visit_live_cnn_gru_v1/{name}/detections.jsonl')
 for fps,stride in [(30,1),(10,3),(5,6)]:check(f'{name}::{fps}::baseline',rows,1280,stride)
(OUT/'court_regression.json').write_text(json.dumps(dict(cases=len(results),models=['cnn','gru'],all_exact=True,results=results),indent=2)+'\n',encoding='utf8')
