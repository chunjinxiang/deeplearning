"""Reproduce frozen input and full live-session comparisons; no label-based inference rules."""
from pathlib import Path
import json,sys,importlib.util,numpy as np,hashlib
import argparse
ROOT=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser(description='Replay the observed-window room fix without training.')
parser.add_argument('--baseline-package',type=Path,required=True,help='Verified room-settings-v1 extracted package root')
parser.add_argument('--demo7-log',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
options=parser.parse_args();PKG=options.baseline_package;OUT=options.output;OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT));import courtvision
from courtvision.room_inputs import score_room_input,observed_short_window
from courtvision.core import Detection
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
eng=load('v4engine',ROOT/'live-demo/engine.py');eng.ASSETS=PKG/'live-demo/assets';models=eng.Models('cpu')
old=load('v3inputs',PKG/'courtvision/room_inputs.py')
assert old.CNN_PROFILE=='miniature_reflection_average_v3', 'Use the verified v3 baseline package, not the v4 candidate.'
cases=json.loads((ROOT/'docs/data/room_observed_window_v4/inputs.json').read_text())
def array(c):
 xy=np.full((c['end']-c['start']+1,2),np.nan)
 for t,x,y in c['positions']:xy[t-c['start']]=[x,y]
 return xy
report=dict(rows=[],demo6_checks=[],frames=0)
for c in cases:
 for name in ['cnn','gru']:
  args=(models,array(c),c['start'],c['end'],c['hoop'],c['anchor'],c['points'],name)
  before=old.score_room_input(*args);after=score_room_input(*args)
  if name=='gru':assert before==after
  bp=before['predictions'][name];ap=after['predictions'][name]
  report['rows'].append(dict(dataset=c['dataset'],shot=c['shot'],model=name,actual=c['label'],before=bp['predicted'],after=ap['predicted'],
   before_score=bp.get('made_score'),after_score=ap.get('made_score'),before_info=before['room_input'],after_info=after['room_input']))
cnn=[r for r in report['rows'] if r['model']=='cnn'];labelled=[r for r in cnn if r['actual'] is not None]
lost=[r for r in labelled if r['before']==r['actual']!=r['after']];assert not lost,lost
report['room_summary']=dict(cases=len(cnn),labelled=len(labelled),before_correct=sum(r['before']==r['actual'] for r in labelled),after_correct=sum(r['after']==r['actual'] for r in labelled),lost_correct=lost,
 changes=[{k:r[k] for k in ['dataset','shot','actual','before','after','before_score','after_score']} for r in cnn if r['before']!=r['after']])
# Demo6 raw log is unavailable. Prove fallback for its two known-correct ON
# examples using the exact saved finite-point masks, never invented coordinates.
events6=json.loads((ROOT/'docs/data/room_observed_window_v4/demo6_reference_events.json').read_text())['on']
for shot in [1,14]:
 e=events6[shot-1];a,b,t=e['start_tick'],e['end_tick'],e['anchor_tick']
 available={p[0] for p in e['positions']} | set(e['room_input']['recovered_ticks'])
 fs=np.linspace(t-round(.75*30*.375),t+round(1.25*30*.375),32).astype(int)
 valid=sum(min(abs(k-j) for j in available)<=1 for k in fs)
 assert valid<32
 report['demo6_checks'].append(dict(shot=shot,method='availability-mask fallback proof; no raw-log replay',supported_short_slots=int(valid),required=32,unchanged=True))
# Its remaining reviewed example has no recovered coordinates and can be scored.
e=events6[11];assert e['room_input']['recovered_ticks']==[]
c=dict(start=e['start_tick'],end=e['end_tick'],positions=e['positions']);xy=array(c)
args=(models,xy,e['start_tick'],e['end_tick'],e['hoop'],e['anchor_tick'],e['positions'],'cnn')
bp=old.score_room_input(*args);ap=score_room_input(*args)
assert abs(bp['predictions']['cnn']['made_score']-e['predictions']['cnn']['made_score'])<1e-6
report['demo6_checks'].append(dict(shot=12,method='saved trajectory; no recovered points required',actual='made',before=bp['predictions']['cnn'],after=ap['predictions']['cnn']))
# Replay live sessions side by side. This checks proposal membership, stop,
# and all frame-level outputs outside per-event CNN prediction metadata.
path=options.demo7_log
expected_log=json.loads((ROOT/'docs/data/room_demo7_review/report.json').read_text(encoding='utf8'))['log_sha256']
assert hashlib.sha256(path.read_bytes()).hexdigest()==expected_log, 'The supplied log is not the reviewed demo7 session.'
baseline=eng.LiveSession(models,1280,'cnn',room_recovery=True);candidate=eng.LiveSession(models,1280,'cnn',room_recovery=True)
baseline.recovery.room_score=lambda xy,a,b,h,t,ps:old.score_room_input(models,xy,a,b,h,t,ps,'cnn')
def structural(view):
 return {k:v for k,v in view.items() if k not in ['events','counts','room_input_profile','result']}
for line in path.read_text().splitlines():
 r=json.loads(line)
 if r['kind']!='frame':continue
 ds=[Detection(d['label'],d['confidence'],tuple(d['xyxy'])) for d in r['accepted_detections']]
 bv=baseline.update_detections(ds,r['seconds']);av=candidate.update_detections(ds,r['seconds'])
 assert structural(bv)==structural(av),(r['seconds'],[k for k in structural(bv) if bv[k]!=av[k]])
 assert [(e['id'],e['predicted']) for e in bv['events']]==[(e['id'],e['predicted']) for e in r['view']['events']]
 report['frames']+=1
bf=baseline.finish();af=candidate.finish();assert af==candidate.finish();assert bf==baseline.finish()
be=sorted(baseline.recovery.events,key=lambda e:e['anchor_tick']);ae=sorted(candidate.recovery.events,key=lambda e:e['anchor_tick'])
assert len(be)==len(ae)==22
for i,(b,a) in enumerate(zip(be,ae),1):
 assert {k:v for k,v in b.items() if k not in ['predictions','room_input']}=={k:v for k,v in a.items() if k not in ['predictions','room_input']}
 expected=next(r for r in cnn if r['dataset']=='demo7' and r['shot']==i)
 assert a['predictions']['cnn']['predicted']==expected['after']
report['live']=dict(before=bf['counts'],after=af['counts'],events=22,idempotent_stop=True,proposal_tracks_and_timing_unchanged=True)
report['frozen_assets']={}
release=json.loads((PKG/'release_info.json').read_text())
for name,digest in release['frozen_sha256'].items():
 assert hashlib.sha256((PKG/name).read_bytes()).hexdigest()==digest
 report['frozen_assets'][name]=digest
(OUT/'verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
(OUT/'inputs.json').write_text(json.dumps(cases,indent=2)+'\n',encoding='utf8')
(OUT/'live_events.json').write_text(json.dumps(dict(before=be,after=ae),indent=2)+'\n',encoding='utf8')
print(json.dumps({k:v for k,v in report.items() if k not in ['rows','frozen_assets']},indent=2),flush=True)
