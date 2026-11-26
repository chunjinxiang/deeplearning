"""Replay saved room diagnostics logs through the live session to reproduce tracking and association evidence."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'scripts/experiments'))
from app.live.service import DashboardLiveService
from app.live.regions import ShootingRegions
from courtvision.core import Detection
from mini_tracking_variants import session, ORIGINAL_STREAM
from courtvision import live_recovery as recovery
import math
import argparse
parser=argparse.ArgumentParser(description='Replay actual live logs using frozen assets; no training.')
parser.add_argument('--logs',nargs='+',type=Path,required=True)
parser.add_argument('--assets',type=Path,default=ROOT/'live-demo/assets')
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
OUT=args.output;OUT.mkdir(parents=True,exist_ok=True)
if not (args.assets/'best_custom_v2.pt').is_file():raise SystemExit('Pass --assets pointing to the verified Mac package live-demo/assets folder.')
import importlib.util
spec=importlib.util.spec_from_file_location('demo2_engine',ROOT/'live-demo/engine.py')
engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine)
engine.ASSETS=args.assets.resolve()
PACKAGE=engine.ASSETS.parents[1]
models,Session=engine.Models('cpu'),engine.LiveSession

class JitterTolerantStationary:
 def __init__(self):self.tracks=[]
 def filter(self,tick,ds):
  remaining=[r for r in self.tracks if tick-r['last']<=7];new=[];keep=[]
  for d in sorted((d for d in ds if d.label=='ball'),key=lambda d:-d.confidence):
   radius=max(6.,.75*max(d.xyxy[2]-d.xyxy[0],d.xyxy[3]-d.xyxy[1]))
   r=min(remaining,key=lambda r:math.dist(r['center'],d.center),default=None)
   if r is None or math.dist(r['center'],d.center)>radius:r=dict(center=d.center,start=tick,last=tick,seen=0)
   else:remaining.remove(r)
   r['last']=tick;r['seen']+=1;new.append(r)
   if not (tick-r['start']>=15 and r['seen']>=5):keep.append(d)
  self.tracks=new+remaining
  return [d for d in ds if d.label!='ball']+keep

def candidate_session(variant):
 if not variant.startswith('larger_stationary'):
  return session(models,Session,'baseline' if variant=='confident_hoop' else variant,1280)
 class Stream(ORIGINAL_STREAM):
  def __init__(self,*a,**kw):super().__init__(*a,**kw);self.noise=JitterTolerantStationary()
  def update(self,tick,ds):
   if self.secondary or variant.endswith('both'):ds=self.noise.filter(tick,ds)
   super().update(tick,ds)
 original=recovery.ProposalStream;recovery.ProposalStream=Stream
 try:return Session(models,1280,'gru')
 finally:recovery.ProposalStream=original

reports=[]
for p in sorted(args.logs):
 rows=[json.loads(x) for x in p.read_text().splitlines()];fs=[r for r in rows if r['kind']=='frame']
 h=rows[0]['sha256'];changed=[k for k,v in h.items() if hashlib.sha256(((ROOT/k) if (ROOT/k).is_file() else PACKAGE/k).read_bytes()).hexdigest()!=v]
 print(p.name,'hash mismatches',changed,flush=True)
 if changed:raise ValueError('Runtime or weights differ from the recorded run: '+str(changed))
 # Actual received detections are reused, not detector inference on screenshots.
 s=Session(models,fs[0]['shape'][1],rows[0]['model']);mismatches=[]
 for i,r in enumerate(fs):
  ds=[Detection(d['label'],d['confidence'],tuple(d['xyxy'])) for d in r['accepted_detections']]
  got=s.update_detections(ds,r['seconds'])
  norm=json.loads(json.dumps(got))
  if norm!=r['view']:mismatches.append(dict(frame=i,keys=[k for k in norm if norm[k]!=r['view'].get(k)]))
 final=s.finish();same=json.loads(json.dumps(final))==rows[-1]['view']
 if mismatches or not same:raise ValueError('Replay differs from recorded Mac outputs; investigate before comparing variants.')
 baseline_events=s.recovery.events
 report=dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),hash_mismatches=changed,
  frames=len(fs),view_mismatches=mismatches,finish_equal=same,final=final,events=baseline_events)
 reports.append(report);print('frame mismatches',len(mismatches),'finish_equal',same,'counts',final['counts'],flush=True)
 if len(fs)<1000:continue
 variants=[]
 for variant in ['baseline','static','narrow','narrow_static','confident_hoop','larger_stationary_secondary','larger_stationary_both']:
  s=candidate_session(variant)
  for r in fs:
   ds=[Detection(d['label'],d['confidence'],tuple(d['xyxy'])) for d in r['accepted_detections']]
   if variant=='confident_hoop':
    from app.live.regions import inside,intersection,area
    box=r['regions']['basket'];raw=[Detection(d['label'],d['confidence'],tuple(d['xyxy'])) for d in r['detections']]
    hoops=[d for d in raw if d.label=='hoop' and inside(d.center,box) and intersection(d.xyxy,box)/area(d.xyxy)>=.5]
    ds=[d for d in ds if d.label!='hoop']+([max(hoops,key=lambda d:d.confidence)] if hoops else [])
   s.update_detections(ds,r['seconds'])
  s.finish();variants.append(dict(variant=variant,events=s.recovery.events))
  print(variant, 'events:', len(s.recovery.events), flush=True)
 (OUT/(p.stem+'_variants.json')).write_text(json.dumps(variants,indent=2))
(OUT/'replay.json').write_text(json.dumps(reports,indent=2))
print('FINISHED',flush=True)
