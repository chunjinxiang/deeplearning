"""24 Nov rehearsal audit: compare frozen room-mode CNN inputs and reflected-average scores on saved cases."""
from pathlib import Path
import sys,json,importlib.util
import numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT));OUT=ROOT/'outputs/live_rehearsal_20261124_v1'
spec=importlib.util.spec_from_file_location('candidate_engine',ROOT/'live-demo/engine.py');eng=importlib.util.module_from_spec(spec);spec.loader.exec_module(eng);eng.ASSETS=ROOT/'outputs/room_observed_window_v4/package_check/CourtVision-dashboard/live-demo/assets';models=eng.Models('cpu')
from courtvision.room_inputs import score_room_input,prepare_cnn_room_input,prepare_room_input
def array(c):
 xy=np.full((c['end']-c['start']+1,2),np.nan)
 for t,x,y in c['positions']:xy[t-c['start']]=[x,y]
 return xy
def cnn(raw):
 other=raw.copy();other[:,[0,2]]*=-1
 return float(np.mean([p['made_score'] for p in models.cnn.predict(np.stack([raw,other]))]))
cases=[]
old=json.loads((ROOT/'outputs/room_head_recovery_v1/input_cases.json').read_text())
ev=json.loads((ROOT/'outputs/room_head_recovery_v1/room_trial_events.json').read_text())
labels=json.loads((ROOT/'outputs/room_head_recovery_v1/room_trial.json').read_text())['rows']
for ds,versions in ev.items():
 for e in versions['after']:
  cc=next((c for c in old.values() if c['dataset']==ds and c['variant']=='after' and c['event_id']==e['event_id']),None)
  if cc is None:continue
  ls=[r for r in labels if r['dataset']==ds and r['model']=='cnn' and abs(r['anchor']-e['anchor_tick'])<=30]
  assert len(ls)<=1
  cases.append(dict(**cc,shot=ls[0]['shot'] if ls else e['event_id'],actual=ls[0]['actual'] if ls else None,label_source=ls[0]['label_source'] if ls else 'unreviewed',source='earlier rooms'))
review9=json.loads((ROOT/'docs/data/room_demo9_review/report.json').read_text())['rows'];inp9=json.loads((ROOT/'outputs/room_demo9_review/current_inputs.json').read_text())
for r in review9:
 c=inp9[r['event_id']-1];c=dict(c,positions=[[c['start']+j,*p] for j,p in enumerate(c['xy']) if np.isfinite(p).all()],points=c['recovery_points']);cases.append(dict(**c,dataset='demo9',shot=r['shot'],actual=r['actual'],label_source=r['label_source'],source='earlier rooms'))
new=json.loads((OUT/'baseline.json').read_text())
for i,e in enumerate(new['events'],1):
 c=next(c for c in new['cases'] if c['event_id']==e['event_id']);cases.append(dict(**c,dataset='new',shot=i,actual=None,label_source='pending confirmation',source='new rehearsal'))
results=[]
for c in cases:
 xy=array(c);a,b,h,t,ps=c['start'],c['end'],c['hoop'],c['anchor'],c['points']
 baseline=score_room_input(models,xy,a,b,h,t,ps,'cnn');bp=baseline['predictions']['cnn'];info=baseline['room_input']
 raw,_=prepare_cnn_room_input(models.sampler,xy,a,b,h,t,ps)
 gru=score_room_input(models,xy,a,b,h,t,ps,'gru')['predictions']['gru']
 scores={'cnn_baseline':bp.get('made_score'),'gru':gru.get('made_score')}
 # All variants preserve the current observation gate. They never guess unknowns.
 xy=xy.copy();recovery={int(k):(x,y) for k,x,y in ps}
 for k in info['recovered_ticks']:xy[k-a]=recovery[k]
 obs=np.flatnonzero(np.isfinite(xy).all(axis=1))+a
 if bp['predicted']!='unknown':
  for scale,shift in [(.375,0),(.5,0),(.75,0),(1.,0),(.5,3),(.5,6)]:
   lo=max(a,t+shift-round(.75*30*scale));hi=min(b,t+shift+round(1.25*30*scale))
   ff=np.linspace(lo,hi,32).astype(int)
   for j,k in enumerate(ff):
    n=obs[np.argmin(abs(obs-k))]
    if abs(n-k)<=1:ff[j]=n
   rr=models.sampler.trajectory_features(xy,a,ff,h);rr[:,2:4]*=scale
   seen=np.unique(ff[rr[:,4].astype(bool)])
   key=f'cnn_scale_{scale}_shift_{shift}'
   scores[key]=cnn(rr) if len(seen)>=6 and sum(seen<t)>0 and sum(seen>t)>0 else scores['cnn_baseline']
  scores['cnn_multiscale']=np.mean([scores['cnn_scale_0.375_shift_0'],scores['cnn_scale_0.5_shift_0'],scores['cnn_scale_0.75_shift_0']]).item()
  scores['cnn_gru_average']=(scores['cnn_baseline']+scores['gru'])/2 if scores['gru'] is not None else scores['cnn_baseline']
 results.append(dict(dataset=c['dataset'],shot=c['shot'],actual=c['actual'],label_source=c['label_source'],source=c['source'],baseline=bp['predicted'],scores=scores,predictions={k:('unknown' if v is None else 'made' if v>=.5 else 'missed') for k,v in scores.items()}))
keys=list(dict.fromkeys(k for r in results for k in r['predictions']))
for k in keys:
 old=[r for r in results if r['source']=='earlier rooms' and r['actual'] in ['made','missed']];lost=[];gain=[]
 for r in old:
  p=r['predictions'].get(k,r['baseline'])
  if r['baseline']==r['actual']!=p:lost.append(f"{r['dataset']}:{r['shot']}")
  if p==r['actual']!=r['baseline']:gain.append(f"{r['dataset']}:{r['shot']}")
 print(k,'old_correct',sum(r['predictions'].get(k,r['baseline'])==r['actual'] for r in old),'/',len(old),'lost',lost,'gain',gain,flush=True)
 print(' new',[(r['shot'],r['predictions'].get(k,r['baseline'])) for r in results if r['dataset']=='new'],flush=True)
(OUT/'candidate_comparison.json').write_text(json.dumps(results,indent=2))
(OUT/'comparison_cases.json').write_text(json.dumps(cases))
