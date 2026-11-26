"""Compare miniature-hoop tracking variants on saved room logs through the dashboard live session."""
from pathlib import Path
import sys,json,csv,hashlib,time,math
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from app.live.service import DashboardLiveService
from app.live.regions import ShootingRegions
from courtvision.core import Detection
from courtvision.uploads.evaluation import evaluate
from mini_tracking_variants import session
OUT=ROOT/'outputs/mini_room_tracking_v1'
models,Session=DashboardLiveService('cpu')._load()

def read_rows(path,width,height,basket=None,shooting=None,decimate=False):
 rows=[json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()]
 region=ShootingRegions(basket is not None)
 if basket:
  region.shape=(height,width);region.frame_id=0
  region.configure(dict(frame_id=0,confirmed=True,basket=basket,shooting=shooting or [0,0,width,height]))
 observations=[];used=set()
 for r in rows:
  if decimate:
   bucket=math.floor(r['seconds']*10+1e-7)
   if bucket in used:continue
   used.add(bucket)
  ds=region.filter([Detection(d['label'],d['confidence'],tuple(d['xyxy'])) for d in r['detections']])
  observations.append((r['seconds'],ds))
 return observations

datasets={
 'screen_proxy':(read_rows(OUT/'detections.jsonl',1280,720,[785,230,900,325],[210,25,1025,705],True),1280),
 'court_21':(read_rows(ROOT/'outputs/upload_long_clip_v1/detections.jsonl',3840,2160,[1230,690,1485,870]),3840),
 'court_44':(read_rows(ROOT/'outputs/live_development_replay_v1/detections.jsonl',1280,720),1280)}
times=[6,17,26,37,44.5,50.5,59,67,75.4,88.5,100.3,112.5,125.5,136.6,145,151.8,158.6,165.6,173.8,179.5]
labels={'screen_proxy':[dict(id=str(i+1),start_seconds=t-.8,end_seconds=t+2,outcome='unknown') for i,t in enumerate(times)]}
for name,path,fps in [('court_21','data/practice_mlp_test_v1/shot_ground_truth_assistant_v1.csv',30),('court_44','data/independent_test/shot_ground_truth_v2.csv',json.loads((ROOT/'outputs/live_development_replay_v1/protocol.json').read_text())['source_fps'])]:
 labels[name]=[dict(id=r['shot_id'],start_seconds=int(r['start_frame'])/fps,end_seconds=int(r['end_frame'])/fps,outcome=r['outcome']) for r in csv.DictReader((ROOT/path).open())]
(OUT/'reviewed_attempt_times.json').write_text(json.dumps(dict(scope='Assistant-reviewed visible shot occurrence intervals only; outcomes not annotated; screen timestamps approximate.',labels=labels['screen_proxy']),indent=2))
all_results=[];all_events={};traces={}
for name,(observations,width) in datasets.items():
 for variant in ['baseline','static','narrow','narrow_static']:
  s=session(models,Session,variant,width);trace=[];beg=time.monotonic()
  for t,ds in observations:
   s.update_detections(ds,t)
   if name=='screen_proxy':
    trace.append(dict(seconds=t,hoop=s.recovery.primary.hoop.box,
       primary=list(s.recovery.primary.history)[-1] if s.recovery.primary.history and s.recovery.primary.history[-1][0]==round(t*30) else None,
       secondary=list(s.recovery.secondary.history)[-1] if s.recovery.secondary.history and s.recovery.secondary.history[-1][0]==round(t*30) else None))
  final=s.finish();assert final==s.finish() and final['pending']==0
  events=s.recovery.events;all_events[name+'::'+variant]=events
  if trace:traces[variant]=trace
  for model in ['gru','cnn']:
   records=[dict(shot_id=str(e['event_id']),shooting=dict(outcome=e['predictions'][model]['predicted'],attempt_start_seconds=e['start_tick']/30,attempt_end_seconds=e['end_tick']/30),playback=dict(start_seconds=e['start_tick']/30,end_seconds=e['end_tick']/30),pose=dict(consistency_score=None),court=dict(xy=None)) for e in events]
   metric=evaluate(labels[name],records)
   row=dict(dataset=name,variant=variant,model=model,events=len(events),matched=metric['matched_attempts'],extras=metric['extra_attempts'],not_detected=metric['missed_attempts'],unknown=metric['unknown_matched'],correct=metric['correct_classifications'] if name!='screen_proxy' else None,matches=metric['matches'])
   if variant!='baseline':
    old=next(x for x in all_results if x['dataset']==name and x['variant']=='baseline' and x['model']==model)
    now={x['label_id']:x['predicted'] for x in metric['matches']}
    row['lost_correct_ids']=[x['label_id'] for x in old['matches'] if x['actual'] in ['made','missed'] and x['actual']==x['predicted'] and now.get(x['label_id'])!=x['actual']]
    row['lost_detected_ids']=[x['label_id'] for x in old['matches'] if x['label_id'] not in now]
   all_results.append(row);print({k:v for k,v in row.items() if k!='matches'},flush=True)
  print('seconds',round(time.monotonic()-beg,2),flush=True)
 for fn,value in [('comparison.json',all_results),('events.json',all_events),('traces.json',traces)]:
  (OUT/fn).write_text(json.dumps(value,indent=2),encoding='utf-8')
print('Finished comparison',flush=True)
