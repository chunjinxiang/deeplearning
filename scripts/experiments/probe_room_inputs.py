"""Diagnostic only: frozen input coverage and tail masking on a saved room log."""
from pathlib import Path
import json,sys,importlib.util,hashlib
import numpy as np
import argparse
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
parser=argparse.ArgumentParser(description='Diagnostic-only frozen input coverage and tail masking.')
parser.add_argument('--log',type=Path,required=True)
parser.add_argument('--assets',type=Path,required=True)
parser.add_argument('--replay-output',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args();OUT=args.output;OUT.mkdir(parents=True,exist_ok=True)
spec=importlib.util.spec_from_file_location('diagnosis_engine',ROOT/'live-demo/engine.py');engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine)
engine.ASSETS=args.assets;models=engine.Models('cpu')
events=json.loads((args.replay_output/'events.json').read_text())[args.log.stem+'::room_off']
rows=[json.loads(x) for x in args.log.read_text().splitlines()];by_tick={}
for r in rows:
 if r['kind']=='frame':by_tick.setdefault(round(r['seconds']*30),r)
results=[]
for index,e in enumerate(events,1):
 raw=np.array(e['diagnosis']['raw'],np.float32);ticks=np.array(e['diagnosis']['sample_ticks']);valid=raw[:,4].astype(bool)
 missing={k:0 for k in ['no_frame_at_sample_tick','no_raw_ball_detection','outside_selected_area','tracker_did_not_accept_ball']}
 for t in ticks[~valid]:
  r=by_tick.get(int(t))
  reason='no_frame_at_sample_tick' if r is None else 'no_raw_ball_detection' if not any(d['label']=='ball' for d in r['detections']) else 'outside_selected_area' if not any(d['label']=='ball' for d in r['accepted_detections']) else 'tracker_did_not_accept_ball'
  missing[reason]+=1
 scores={}
 for tail in [None,.6,.8]:
  x=raw.copy()
  if tail is not None:x[ticks>e['anchor_tick']+round(tail*30)]=0
  scores[str(tail)]={m:models.classifiers[m].predict(x[None])[0] for m in ['gru','cnn']}
 results.append(dict(shot=index,event_id=e['event_id'],screen_anchor=round(e['anchor_tick']/30-48.4,2),observed=int(sum(valid)),missing=missing,diagnostic_tail_mask_scores=scores))
trainfile=ROOT/'outputs/trajectory_architecture_comparison_v1/train_inputs.npz';train=np.load(trainfile);contract=json.loads((trainfile.parent/'training_contract.json').read_text())
assert contract['inputs_hash']==models.manifest['training_inputs_hash']
def stats(raw):
 mask=raw[:,:,4].astype(bool);adjacent=mask&np.concatenate([np.zeros((len(raw),1),bool),mask[:,:-1]],axis=1)
 return dict(attempts=len(raw),observed_slots_percentiles=np.percentile(mask.sum(1),[0,25,50,75,100]).tolist(),
  absolute_horizontal_velocity_percentiles=np.percentile(abs(raw[:,:,2][adjacent]),[50,90,95,99]).tolist(),
  vertical_velocity_percentiles=np.percentile(raw[:,:,3][adjacent],[1,5,50,95,99]).tolist())
comparison=dict(training=stats(train['raw']),room=stats(np.array([e['diagnosis']['raw'] for e in events])),training_npz_sha256=hashlib.sha256(trainfile.read_bytes()).hexdigest(),training_contract_matches_frozen_manifest=True)
(OUT/'input_diagnosis.json').write_text(json.dumps(dict(attempts=results,comparison=comparison),indent=2))
for r in results:print(r['shot'],r['observed'],r['missing'],[(tail,round(v['gru']['made_score'],3),round(v['cnn']['made_score'],3)) for tail,v in r['diagnostic_tail_mask_scores'].items()])
print('COMPARISON',json.dumps(comparison))
