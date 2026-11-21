"""Reproduce room ablations and court regression with unchanged CNN/GRU weights.

Requires local cached detections and the supplied Mac JSONL; these are not in Git.
The public notebook reads the saved compact evidence and does not rerun inference.
"""
from pathlib import Path
import sys,json,importlib.util,csv
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from courtvision.core import Detection
from courtvision.uploads.evaluation import evaluate
from app.live.regions import ShootingRegions
import argparse, hashlib
parser=argparse.ArgumentParser(description='Frozen room/court replay. No training or outcome-label tuning.')
parser.add_argument('--assets',type=Path,required=True)
parser.add_argument('--room-log',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--cross-camera',action='store_true')
args=parser.parse_args()
inputs={}
def remember(path):
 inputs[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
def make_session(engine,models,width,variant):
 s=engine.LiveSession(models,width,'gru',room_recovery=variant=='combined')
 # Reproduce the original tracking-only experiment, not later room input profiles.
 s.recovery.room_score=None
 # Ablations isolate the two independently tested mechanisms.
 s.recovery.room_recovery=variant in ('guard_only','combined')
 s.recovery.secondary.room_recovery=variant in ('narrow_speed','combined')
 def score(xy,a,b,h):
  return {'predictions':{m:{'predicted':p if p in ['made','missed'] else 'unknown','reason':'neural_model' if p in ['made','missed'] else 'insufficient_track','observed':n} for m in ['gru','cnn'] for p,n in [models.score(xy,a,b,h,m)]}}
 s.recovery.score=score
 return s
spec=importlib.util.spec_from_file_location('v2engine',ROOT/'live-demo/engine.py');engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine)
engine.ASSETS=args.assets.resolve();models=engine.Models('cpu')
OUT=args.output;OUT.mkdir(parents=True,exist_ok=True)
def load(path,accepted=False,basket=None):
 remember(path)
 rows=[json.loads(x) for x in path.read_text().splitlines()];out=[]
 region=ShootingRegions(basket is not None)
 if basket:
  region.shape=(2160,3840);region.frame_id=0;region.configure(dict(frame_id=0,confirmed=True,basket=basket,shooting=[0,0,3840,2160]))
 for r in rows:
  if accepted and r['kind']!='frame':continue
  ds=[Detection(d['label'],d['confidence'],tuple(d['xyxy'])) for d in r['accepted_detections' if accepted else 'detections']]
  out.append((r['seconds'],region.filter(ds)))
 return out
datasets={'room':(load(args.room_log,True),1280),
 'court21':(load(ROOT/'outputs/upload_long_clip_v1/detections.jsonl',basket=[1230,690,1485,870]),3840),
 'court44':(load(ROOT/'outputs/live_development_replay_v1/detections.jsonl'),1280)}
labels={}
for name,path,fps in [('court21','data/practice_mlp_test_v1/shot_ground_truth_assistant_v1.csv',30),('court44','data/independent_test/shot_ground_truth_v2.csv',30.0018)]:
 remember(ROOT/path)
 labels[name]=[dict(id=r['shot_id'],start_seconds=int(r['start_frame'])/fps,end_seconds=int(r['end_frame'])/fps,outcome=r['outcome']) for r in csv.DictReader((ROOT/path).open())]
room=json.loads((ROOT/'docs/data/room_diagnostics_20261119/report.json').read_text())['occurrences']
results=[];events={};rejected={}
for name,(observations,width) in datasets.items():
 for variant in ['baseline','narrow_speed','guard_only','combined']:
  s=make_session(engine,models,width,variant)
  for t,ds in observations:s.update_detections(ds,t)
  final=s.finish();assert final==s.finish() and final['pending']==0
  es=s.recovery.events;events[name+'::'+variant]=es;rejected[name+'::'+variant]=s.recovery.rejected
  for model in ['gru','cnn']:
   if name=='room':
    paired={};extras=[]
    for ev in es:
     near=min(room,key=lambda x:abs(ev['anchor_tick']/30-x['log_basket_seconds']))
     if abs(ev['anchor_tick']/30-near['log_basket_seconds'])<=.8 and near['id'] not in paired:paired[near['id']]=ev['predictions'][model]['predicted']
     else:extras.append(ev['event_id'])
    row=dict(dataset=name,variant=variant,model=model,events=len(es),matched=len(paired),extras=len(extras),paired=paired)
   else:
    records=[dict(shot_id=str(e['event_id']),shooting=dict(outcome=e['predictions'][model]['predicted'],attempt_start_seconds=e['start_tick']/30,attempt_end_seconds=e['end_tick']/30),playback=dict(start_seconds=e['start_tick']/30,end_seconds=e['end_tick']/30),pose=dict(consistency_score=None),court=dict(xy=None)) for e in es]
    metric=evaluate(labels[name],records)
    row=dict(dataset=name,variant=variant,model=model,events=len(es),matched=metric['matched_attempts'],extras=metric['extra_attempts'],correct=metric['correct_classifications'],matches=metric['matches'])
   results.append(row);print({k:v for k,v in row.items() if k not in ['matches','paired']},flush=True)
 for fn,data in [('results.json',results),('events.json',events),('rejected.json',rejected)]:
  (OUT/fn).write_text(json.dumps(data,indent=2))
print('DONE',flush=True)

if args.cross_camera:
 protocol=json.loads((ROOT/'outputs/new_visit_live_cnn_gru_v1/protocol.json').read_text())
 results=[];all_events={}
 for clip in protocol['clips']:
  name=clip['clip_id'];pair=int(clip['pair_id'].split('_')[1]);camera=clip['camera']
  labelpath=ROOT/f'data/new_visit_20261106/shot_views_pair{pair:02}_{"v2" if pair==1 else "v1"}.csv'
  remember(labelpath)
  truth=[dict(id=r['physical_shot_id'],start_seconds=float(r['source_start_seconds'])-clip['source_start_seconds'],end_seconds=float(r['source_end_seconds'])-clip['source_start_seconds'],outcome=r['outcome']) for r in csv.DictReader(labelpath.open()) if r['camera']==camera]
  observations=load(ROOT/'outputs/new_visit_live_cnn_gru_v1'/name/'detections.jsonl')
  for fps,stride in [(30,1),(10,3),(5,6)]:
   baselines={}
   for variant in ['baseline','combined']:
    s=make_session(engine,models,1280,variant)
    for t,ds in observations:
     if round(t*30)%stride==0:s.update_detections(ds,t)
    final=s.finish();assert final==s.finish() and final['pending']==0
    es=s.recovery.events;all_events[f'{name}::{fps}::{variant}']=es
    for model in ['gru','cnn']:
     records=[dict(shot_id=str(e['event_id']),shooting=dict(outcome=e['predictions'][model]['predicted'],attempt_start_seconds=e['start_tick']/30,attempt_end_seconds=e['end_tick']/30),playback=dict(start_seconds=e['start_tick']/30,end_seconds=e['end_tick']/30),pose=dict(consistency_score=None),court=dict(xy=None)) for e in es]
     metric=evaluate(truth,records);matches=metric['matches']
     correct={r['label_id'] for r in matches if r['actual'] in ['made','missed'] and r['actual']==r['predicted']}
     if variant=='baseline':baselines[model]=correct
     row=dict(clip=name,fps=fps,variant=variant,model=model,events=len(es),matched=metric['matched_attempts'],extras=metric['extra_attempts'],correct=metric['correct_classifications'],lost_correct=sorted(baselines[model]-correct),matches=matches)
     results.append(row)
   print(name,fps,[(r['model'],r['variant'],r['matched'],r['extras'],r['correct'],len(r['lost_correct'])) for r in results[-4:]],flush=True)
  (OUT/'cross_camera.json').write_text(json.dumps(results,indent=2));(OUT/'cross_events.json').write_text(json.dumps(all_events,indent=2))
 print('DONE CROSS',flush=True)

(OUT/'input_sha256.json').write_text(json.dumps(inputs,indent=2),encoding='utf-8')
