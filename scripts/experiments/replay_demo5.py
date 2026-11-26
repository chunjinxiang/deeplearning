"""Replay the demo5 room log with its verified frozen package; no training or tuning."""
from pathlib import Path
import json,sys,importlib.util,hashlib
import argparse
parser=argparse.ArgumentParser(description='Replay demo5 with verified frozen package; no training or tuning.')
parser.add_argument('--package',type=Path,required=True)
parser.add_argument('--log',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args();PACKAGE=args.package.resolve();OUT=args.output;OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(PACKAGE))
log=args.log
rows=[json.loads(x) for x in log.read_text().splitlines()]
for n,v in rows[0]['sha256'].items():assert hashlib.sha256((PACKAGE/n).read_bytes()).hexdigest()==v
spec=importlib.util.spec_from_file_location('demo5_engine',PACKAGE/'live-demo/engine.py');engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine);models=engine.Models('cpu')
from courtvision.core import Detection
report={};events={}
for mode in [False,True]:
 s=engine.LiveSession(models,1280,'cnn',room_recovery=mode)
 for i,r in enumerate(rows):
  if r['kind']!='frame':continue
  view=s.update_detections([Detection(d['label'],d['confidence'],tuple(d['xyxy'])) for d in r['accepted_detections']],r['seconds'])
  if not mode:assert json.loads(json.dumps(view))==r['view'],i
 final=s.finish();assert final==s.finish()
 if not mode:assert json.loads(json.dumps(final))==rows[-1]['view']
 label='on' if mode else 'off';events[label]=sorted(s.recovery.events,key=lambda e:e['anchor_tick'])
 report[label]=dict(counts=final['counts'],events=len(events[label]),rejected=s.recovery.rejected,suppressed=s.recovery.suppressed)
 print(label,final['counts'],flush=True)
(OUT/'events.json').write_text(json.dumps(events,indent=2));(OUT/'replay.json').write_text(json.dumps(report,indent=2))
for i,e in enumerate(events['off'],1):
 n=min(events['on'],key=lambda x:abs(x['anchor_tick']-e['anchor_tick']))
 print(i,e['event_id'],round(e['anchor_tick']/30,3),e['predictions']['cnn'],n['predictions']['cnn'] if abs(n['anchor_tick']-e['anchor_tick'])<15 else 'not proposed',flush=True)
