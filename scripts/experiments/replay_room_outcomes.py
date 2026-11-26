"""Reproduce logged room outcomes with unchanged models; no detector rerun."""
from pathlib import Path
import sys,json,hashlib,importlib.util
import numpy as np
import argparse
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
parser=argparse.ArgumentParser(description='Reproduce logged room outcomes with unchanged models; no detector rerun.')
parser.add_argument('--logs',nargs='+',type=Path,required=True)
parser.add_argument('--assets',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args();OUT=args.output;OUT.mkdir(parents=True,exist_ok=True)
PACKAGE=args.assets.resolve().parents[1]
spec=importlib.util.spec_from_file_location('demo3_engine',ROOT/'live-demo/engine.py');engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine)
engine.ASSETS=PACKAGE/'live-demo/assets';models=engine.Models('cpu')
from courtvision.core import Detection
sessions=[];all_events={};all_inputs={}
for p in sorted(args.logs):
 rows=[json.loads(x) for x in p.read_text().splitlines()];frames=[r for r in rows if r['kind']=='frame'];h=rows[0]
 mismatched=[]
 for name,expected in h['sha256'].items():
  path=ROOT/name
  if not path.is_file():path=PACKAGE/name
  if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:mismatched.append(name)
 assert not mismatched,mismatched
 summary=dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),frames=len(frames),hashes_verified=len(h['sha256']),model=h['model'],room_recovery=h['room_recovery'],variants=[])
 for mode in [False,True]:
  s=engine.LiveSession(models,1280,h['model'],room_recovery=mode);differences=[]
  # Preserve this historical diagnosis: room tracking alone, original classifier inputs.
  s.recovery.room_score=None
  for i,r in enumerate(frames):
   ds=[Detection(d['label'],d['confidence'],tuple(d['xyxy'])) for d in r['accepted_detections']]
   got=s.update_detections(ds,r['seconds'])
   if not mode and json.loads(json.dumps(got))!=r['view']:differences.append(i)
  final=s.finish();assert final==s.finish() and final['pending']==0
  if not mode:assert not differences and json.loads(json.dumps(final))==rows[-1]['view'],(differences[:5],p.name)
  key=p.stem+('::room_on' if mode else '::room_off');events=s.recovery.events
  for e in events:
   a,b=e['start_tick'],e['end_tick'];xy=np.full((b-a+1,2),np.nan)
   for t,x,y in e['positions']:xy[t-a]=[x,y]
   fs,anchor,_=models.sampler.sample_basket_window(xy,a,b,e['hoop'],30,.75,1.25)
   raw=models.sampler.trajectory_features(xy,a,fs,e['hoop']);valid=raw[:,4].astype(bool)
   e['diagnosis']=dict(sample_ticks=fs.tolist(),raw=raw.tolist(),
    observed_before=int(sum(valid&(fs<anchor))),observed_after=int(sum(valid&(fs>anchor))),
    gru=models.gru.predict(raw[None])[0],cnn=models.cnn.predict(raw[None])[0],
    unique_observations=int(len(np.unique(fs[valid]))))
   all_inputs[key+'::'+str(e['event_id'])]=raw
  all_events[key]=events
  summary['variants'].append(dict(room_recovery=mode,events=len(events),counts=final['counts'],rejected=s.recovery.rejected,exact_logged_views=not mode and not differences,finish=final))
 sessions.append(summary);print(p.name,[(x['room_recovery'],x['counts'],len(x['rejected'])) for x in summary['variants']],flush=True)
(OUT/'replay.json').write_text(json.dumps(sessions,indent=2));(OUT/'events.json').write_text(json.dumps(all_events,indent=2));np.savez_compressed(OUT/'inputs.npz',**all_inputs)
print('Saved exact replay, event trajectories and both frozen model scores.')
