"""Read-only checks against archived evidence; does not train or change models."""
from pathlib import Path
import sys,json,hashlib,importlib.util
import argparse
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
parser=argparse.ArgumentParser(description='Verify room replay, frozen hashes and cutoff behaviour.')
parser.add_argument('--asset-source',type=Path,required=True,help='Verified extracted package root')
parser.add_argument('--logs',type=Path,required=True,help='Folder with the three original Mac JSONL files')
parser.add_argument('--replay-results',type=Path,required=True,help='Output of evaluate_room_recovery.py --cross-camera')
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
OUT=args.output;OUT.mkdir(parents=True,exist_ok=True);PROD=args.replay_results;PACKAGE=args.asset_source
reference=json.loads((ROOT/'docs/data/room_tracking_recovery_v2/report.json').read_text(encoding='utf-8'))
spec=importlib.util.spec_from_file_location('release_engine',ROOT/'live-demo/engine.py');e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e);e.ASSETS=PACKAGE/'live-demo/assets';models=e.Models('cpu')
from courtvision.core import Detection
report={}
protected=json.loads((ROOT/'docs/data/mini_room_tracking_v1/protected.json').read_text())
report['frozen_files_checked']=len(protected)
for name,expected in protected.items():
 p=ROOT/name
 if not p.is_file():p=PACKAGE/name
 assert hashlib.sha256(p.read_bytes()).hexdigest()==expected,name
report['frozen_sha256']=protected
report['baseline_fingerprints']={}
for name in ['events.json','cross_events.json']:
 after=json.loads((PROD/name).read_text())
 for key,events in after.items():
  if key.endswith('baseline'):
   fingerprint=hashlib.sha256(json.dumps(events,sort_keys=True).encode()).hexdigest()
   assert fingerprint==reference['verification']['baseline_fingerprints'][key],key
   report['baseline_fingerprints'][key]=fingerprint
report['log_replay']=[];main_frames=None
for p in sorted(args.logs.glob('*.jsonl')):
 rows=[json.loads(x) for x in p.read_text().splitlines()];frames=[r for r in rows if r['kind']=='frame'];s=e.LiveSession(models,frames[0]['shape'][1],rows[0]['model'])
 for r in frames:
  ds=[Detection(d['label'],d['confidence'],tuple(d['xyxy'])) for d in r['accepted_detections']]
  assert json.loads(json.dumps(s.update_detections(ds,r['seconds'])))==r['view'],(p,r['seconds'])
 assert json.loads(json.dumps(s.finish()))==rows[-1]['view'],p
 report['log_replay'].append(dict(file=p.name,frames=len(frames),all_views_equal=True,finish_equal=True))
 if len(frames)>1000:main_frames=frames
if main_frames is None:raise ValueError('The long room-session log is required.')
occurrences=json.loads((ROOT/'docs/data/room_diagnostics_20261119/report.json').read_text())['occurrences']
observations=[(r['seconds'],[Detection(d['label'],d['confidence'],tuple(d['xyxy'])) for d in r['accepted_detections']]) for r in main_frames]
report['room_sparse']=[];report['cutoffs']=[]
for fps,stride in [(30,1),(10,3),(5,6)]:
 for mode in [False,True]:
  s=e.LiveSession(models,1280,'gru',room_recovery=mode);n=0
  for t,ds in observations:
   if round(t*30)%stride==0:s.update_detections(ds,t);n+=1
  final=s.finish();assert final==s.finish() and final['pending']==0
  paired=set();extra=0
  for ev in s.recovery.events:
   near=min(occurrences,key=lambda x:abs(ev['anchor_tick']/30-x['log_basket_seconds']))
   if abs(ev['anchor_tick']/30-near['log_basket_seconds'])<=.8 and near['id'] not in paired:paired.add(near['id'])
   else:extra+=1
  report['room_sparse'].append(dict(target_fps=fps,observed_fps=round(n/(observations[-1][0]-observations[0][0]),2),room_recovery=mode,matched=len(paired),extras=extra,**final['counts']))
for o in occurrences:
 cutoff=o['log_basket_seconds']+.1;s=e.LiveSession(models,1280,'gru',room_recovery=True)
 for t,ds in observations:
  if t>cutoff:break
  s.update_detections(ds,t)
 pending=s.snapshot()['pending'];final=s.finish();assert final==s.finish() and final['pending']==0
 recent=[x for x in s.recovery.events if x['terminal'] and abs(x['anchor_tick']/30-o['log_basket_seconds'])<.8]
 for x in recent:
  assert x['end_tick']<=s.recovery.last_tick
  if not x['ending_complete']:assert x['predictions']['gru']['predicted']=='unknown'
 report['cutoffs'].append(dict(occurrence=o['id'],seconds=cutoff,pending_before_stop=pending,terminal_matches=len(recent),ending_unknown=sum(x['predictions']['gru']['reason']=='incomplete_recording_end' for x in recent)))
(OUT/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k not in ['frozen_sha256','baseline_fingerprints']},indent=2))
