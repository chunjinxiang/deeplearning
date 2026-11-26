"""Regression check: replay the 44-shot development recording through the live session with and without bounded ending-window completion, and compare outcomes."""
from pathlib import Path
import sys,json,csv,importlib.util,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1];WORK=ROOT/'outputs'
sys.path.insert(0,str(ROOT))
from app.live.service import DashboardLiveService
from courtvision.core import Detection
from courtvision.uploads.evaluation import evaluate
from scripts.compare_window_completion import load
models,Session=DashboardLiveService('cpu')._load();glob=Session.__init__.__globals__;original=glob['RecoverySession']
protocol=json.loads((ROOT/'outputs/live_development_replay_v1/protocol.json').read_text())
rows=[json.loads(x) for x in (ROOT/'outputs/live_development_replay_v1/detections.jsonl').read_text().splitlines()]
observations=[(r['seconds'],[Detection(d['label'],d['confidence'],tuple(d['xyxy'])) for d in r['detections']]) for r in rows]
labels=[dict(id=r['shot_id'],start_seconds=int(r['start_frame'])/protocol['source_fps'],end_seconds=int(r['end_frame'])/protocol['source_fps'],outcome=r['outcome']) for r in csv.DictReader((ROOT/'data/independent_test/shot_ground_truth_v2.csv').open())]
result={};counts=[]
for variant,path in [('before','recovery_window_baseline.py'),('after','recovery_window_candidate.py')]:
 glob['RecoverySession']=load(ROOT/'docs/upload_validation/window_completion_v1/recovery_before.py' if variant=='before' else ROOT/'courtvision/live_recovery.py','reg_'+variant);sessions={m:Session(models,1280,m) for m in ['gru','cnn']};glob['RecoverySession']=original
 for time,ds in observations:
  for s in sessions.values():s.update_detections(ds,time)
 for m,s in sessions.items():
  s.finish();events=s.recovery.events
  records=[dict(shot_id=str(e['event_id']),shooting=dict(outcome=e['predictions'][m]['predicted'] if e['ending_complete'] else 'unknown',attempt_start_seconds=e['start_tick']/30,attempt_end_seconds=e['end_tick']/30),playback=dict(start_seconds=e['start_tick']/30,end_seconds=e['end_tick']/30),pose=dict(consistency_score=None),court=dict(xy=None)) for e in events]
  metric=evaluate(labels,records);bylabel={x['label_id']:x for x in metric['matches']};result[(variant,m)]=bylabel
  count=dict(variant=variant,model=m,correct=metric['correct_classifications'],unknown=metric['unknown_matched'],matched=metric['matched_attempts'],extras=metric['extra_attempts'])
  counts.append(count);print(count,flush=True)
preservation=[]
for m in ['gru','cnn']:
 before=result[('before',m)];after=result[('after',m)]
 lost=[sid for sid,row in before.items() if row['actual']==row['predicted'] and after.get(sid,{}).get('predicted')!=row['actual']]
 changed=[dict(label_id=sid,before=row['predicted'],after=after.get(sid,{}).get('predicted')) for sid,row in before.items() if after.get(sid,{}).get('predicted')!=row['predicted']]
 assert not lost
 preservation.append(dict(model=m,lost_correct_ids=lost,changes=changed))
(WORK/'window_completion_v1/regression_44.json').write_text(json.dumps(dict(frames=len(rows),scope='Additional fixed detections from recorded 44-shot development regression; not new inference.',counts=counts,preservation=preservation),indent=2))
