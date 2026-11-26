"""Replay the frozen baseline and room-only approach head recovery on the same accepted detections (development evidence)."""
from pathlib import Path
import json,sys,importlib.util,types,hashlib
import numpy as np
import argparse
ROOT=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser(description='Replay frozen baseline and room-only approach head recovery on the same accepted detections.')
parser.add_argument('--baseline-package',type=Path,required=True)
parser.add_argument('--logs',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args();PKG=args.baseline_package.resolve()
sys.path.insert(0,str(ROOT))
from courtvision.core import Detection
from courtvision.room_inputs import score_room_input
spec=importlib.util.spec_from_file_location('guard_engine',ROOT/'live-demo/engine.py');eng=importlib.util.module_from_spec(spec);spec.loader.exec_module(eng);eng.ASSETS=PKG/'live-demo/assets';models=eng.Models('cpu')
old_spec=importlib.util.spec_from_file_location('baseline_recovery',PKG/'courtvision/live_recovery.py');old=importlib.util.module_from_spec(old_spec);old_spec.loader.exec_module(old)
OUT=args.output;OUT.mkdir(parents=True,exist_ok=True)
files={'demo2':'20261118T162258Z-1b5b7ff9.jsonl','demo3':'20261121T065316Z-3740e8c1.jsonl','demo4':'20261121T075632Z-0d923473.jsonl','demo5':'20261121T084525Z-b4225e20.jsonl','demo6':'20261121T092843Z-454fc3e7.jsonl','demo7':'20261121T095906Z-f5ffc58e.jsonl','demo8':'20261121T105250Z-79cfc9fb.jsonl'}
labels=json.loads((ROOT/'docs/data/room_observed_window_v4/inputs.json').read_text())
for r in json.loads((ROOT/'docs/data/room_demo6_review/report.json').read_text())['rows']:
 if r['room_on_anchor_log_seconds'] is None:continue
 labels.append(dict(dataset='demo6',shot=r['room_on_display_shot'],anchor=round(r['room_on_anchor_log_seconds']*30),label='made' if r['room_on_display_shot']==10 else r['provisional_visual_outcome']))
for i,e in enumerate(json.loads((ROOT/'docs/data/room_demo8_review/events.json').read_text())):
 r=json.loads((ROOT/'docs/data/room_demo8_review/report.json').read_text())['rows'][i]
 labels.append(dict(dataset='demo8',shot=i+1,anchor=e['anchor_tick'],label=r['actual']))
def score(xy,a,b,h,t,points):
 points=tuple(points);cnn=score_room_input(models,xy,a,b,h,t,points,'cnn');gru=score_room_input(models,xy,a,b,h,t,points,'gru')
 cnn['predictions'].update(gru['predictions']);return cnn
results=[];all_events={};summaries=[];input_cases={}
for ds,filename in files.items():
 sessions=[eng.LiveSession(models,1280,'cnn',room_recovery=True) for _ in range(2)]
 for index,s in enumerate(sessions):
  def capture(xy,a,b,h,t,points,index=index,s=s):
   points=tuple(points)
   key=f'{ds}:{index}:{s.recovery.counter+1}'
   input_cases[key]=dict(dataset=ds,variant='before' if index==0 else 'after',event_id=s.recovery.counter+1,
    start=a,end=b,hoop=list(h),anchor=t,positions=[[a+j,*p] for j,p in enumerate(xy) if np.isfinite(p).all()],
    points=[list(p) for p in points if a<=p[0]<=b])
   return score(xy,a,b,h,t,points)
  s.recovery.room_score=capture
 stream=sessions[0].recovery.secondary
 stream.update=types.MethodType(old.ProposalStream.update,stream)
 path=args.logs/filename;n=0
 for line in path.read_text().splitlines():
  r=json.loads(line)
  if r['kind']!='frame':continue
  dd=[Detection(d['label'],d['confidence'],tuple(d['xyxy'])) for d in r['accepted_detections']]
  for s in sessions:s.update_detections(dd,r['seconds'])
  assert list(sessions[0].recovery.primary.history)==list(sessions[1].recovery.primary.history)
  n+=1
 for s in sessions:
  final=s.finish();assert final==s.finish() and final['pending']==0
 before,after=[sorted(s.recovery.events,key=lambda e:e['anchor_tick']) for s in sessions]
 all_events[ds]=dict(before=before,after=after);used=set();dsrows=[]
 for i,b in enumerate(before):
  candidates=[j for j,e in enumerate(after) if j not in used and abs(e['anchor_tick']-b['anchor_tick'])<=30]
  j=min(candidates,key=lambda j:abs(after[j]['anchor_tick']-b['anchor_tick'])) if candidates else None
  if j is not None:used.add(j)
  near=[r for r in labels if r['dataset']==ds and abs(r['anchor']-b['anchor_tick'])<=30]
  if len(near)>1:raise AssertionError('Ambiguous label match')
  actual=near[0]['label'] if near else None
  label_source='existing reviewed label'
  if ds=='demo6' and near and near[0]['shot']==10:label_source='user confirmed made after full-action replay, 2026-11-21'
  if near and ((ds=='demo5' and near[0]['shot']==14) or (ds=='demo6' and near[0]['shot']==6)):
   actual='made';label_source='additional provisional assistant visual review, 2026-11-21'
  for model in ['cnn','gru']:
   bp=b['predictions'][model]['predicted'];ap=after[j]['predictions'][model]['predicted'] if j is not None else 'not_detected'
   dsrows.append(dict(dataset=ds,shot=near[0]['shot'] if near else i+1,baseline_ordinal=i+1,anchor=b['anchor_tick'],actual=actual,label_source=label_source,model=model,before=bp,after=ap))
 results+=dsrows
 summary=dict(dataset=ds,frames=n,before=len(before),after=len(after),extra=len(after)-len(used),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
  lost=[f"{r['model']}:{r['shot']}" for r in dsrows if r['actual'] is not None and r['before']==r['actual']!=r['after']],
  gained=[f"{r['model']}:{r['shot']}" for r in dsrows if r['actual'] is not None and r['after']==r['actual']!=r['before']],
  unlabelled_changes=[r for r in dsrows if r['actual'] is None and r['before']!=r['after']])
 summaries.append(summary);print(summary,flush=True)
 (OUT/'room_trial.json').write_text(json.dumps(dict(summaries=summaries,rows=results),indent=2))
 (OUT/'room_trial_events.json').write_text(json.dumps(all_events))
 (OUT/'input_cases.json').write_text(json.dumps(input_cases))


assert all(not r['lost'] and r['extra']==0 and r['before']==r['after'] for r in summaries)
assert all(not r['unlabelled_changes'] for r in summaries)
release=json.loads((PKG/'release_info.json').read_text())
for name,digest in release['frozen_sha256'].items():
 assert hashlib.sha256((PKG/name).read_bytes()).hexdigest()==digest
(OUT/'checks.json').write_text(json.dumps(dict(primary_history_unchanged=True,stop_idempotent=True,no_lost_reviewed_predictions=True,no_extra_proposals=True,frames=sum(s['frames'] for s in summaries),frozen_sha256=release['frozen_sha256']),indent=2))
