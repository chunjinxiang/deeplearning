"""Validate live shot-to-shooter matching: replay retained detections with feedback off/on and check protected hashes."""
from pathlib import Path
import sys,json,importlib.util,hashlib,copy
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from app.live.form import sequence_for_event,LiveFormFeedback
from app.live.service import DashboardLiveService
from courtvision.core import Detection
FOLDER=ROOT/'outputs/live_shooter_matching_v2'

def main():
 spec=importlib.util.spec_from_file_location('baseline_form',FOLDER/'baseline_form.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
 labels=['before_normal','after_normal_1','after_buffer_normal_2','after_buffer_cnn','final_cnn','final_gru','final_gru_checked','wrong_player']
 summaries=[];details=[];same_inputs=[]
 for label in labels:
  p=FOLDER/label/'capture.json'
  if not p.exists():continue
  data=json.loads(p.read_text(encoding='utf-8'));events=data['final']['events'];raw={e['event_id']:e for e in data['events']}
  feedback=data['final']['feedback']['events'];scores=[e for e in feedback if e.get('card')]
  times=np.array([r['time'] for r in data['rows']]);summaries.append(dict(run=label,model=data['final']['model'],frames=len(times),observed_fps=round((len(times)-1)/(times[-1]-times[0]),1),shots=len(events),associated=sum(e['status']=='associated_estimate' for e in feedback),scored=len(scores),withheld=len(events)-len(scores)))
  counts=[]
  for name,fn in [('Previous matcher',old.sequence_for_event),('Observed release chain',sequence_for_event)]:
   outcomes=[]
   for event in events:
    result=fn(data['rows'],event,raw[event['id']]['positions'],'left');window=result.pop('window');result['usable_window']=window is not None;outcomes.append(result)
   counts.append(dict(run=label,matcher=name,usable_windows=sum(e['usable_window'] for e in outcomes),associated=sum(e['status']=='associated_estimate' for e in outcomes)))
  same_inputs+=counts
  for number,e in enumerate(feedback,1):
   card=e.get('card') or {};details.append(dict(run=label,shot=number,event_id=e['event_id'],status=e['status'],score=card.get('score'),card=card,release_seconds=e.get('release_seconds'),contact_ticks=e.get('contact_ticks',[]),anchor_ticks=e.get('anchor_ticks',[]),release_chain=e.get('release_chain',[]),reason=e.get('pose_reason') or e['reason']))
 # Identical original YOLO observations through the unchanged shooting pipeline.
 service=DashboardLiveService('cpu');models,Session=service._load();parity=[]
 capture=json.loads((FOLDER/'after_buffer_normal_2/capture.json').read_text())
 for model in ['gru','cnn']:
  states=[]
  for enabled in [False,True]:
   session=Session(models,1280,model);feedback=LiveFormFeedback(enabled=enabled,hand='left');snapshots=[]
   for row in capture['rows']:
    ds=[Detection(d['label'],d['conf'],tuple(d['xyxy'])) for d in row['detections']]
    view=session.update_detections(ds,row['time'])
    if enabled:
     feedback.history.append(copy.deepcopy(row));feedback.snapshot(view['events'],session.recovery.events)
    snapshots.append(copy.deepcopy(view))
   final=session.finish()
   if enabled:feedback.snapshot(final['events'],session.recovery.events,True)
   snapshots.append(final);states.append(snapshots)
  assert states[0]==states[1],model
  expected={k:v for k,v in capture['final'].items() if k not in ['pose','feedback']}
  if model==capture['final']['model']:assert json.dumps(states[1][-1],sort_keys=True)==json.dumps(expected,sort_keys=True),'Cache did not reproduce browser shooting'
  parity.append(dict(model=model,frames=len(capture['rows']),all_snapshots_identical=True,counts=states[1][-1]['counts'],pending_after_stop=states[1][-1]['pending']))
 protected=json.loads((FOLDER/'protected_before.json').read_text());assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in protected.items())
 report=dict(browser_runs=summaries,same_input_matcher_comparison=same_inputs,details=details,shooting_parity=parity,protected_files=len(protected),protected_unchanged=True,matcher_sha256=hashlib.sha256((ROOT/'app/live/matching.py').read_bytes()).hexdigest(),frame_buffer_sha256=hashlib.sha256((ROOT/'live-demo/frame-buffer.js').read_bytes()).hexdigest(),
  limits='Same 20-second development sample, explicit single selection; not independent accuracy. Windows RTX 4070 Ti SUPER. Mac/iPhone and miniature hoop still require rehearsal. Browser scheduling changes observed frames; shooting parity applies to identical cached detections, not different live runs.')
 (FOLDER/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 (ROOT/'integration/results/live_shooter_matching_v2.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 print(json.dumps(summaries,indent=2));print(json.dumps(same_inputs,indent=2));print('Parity and protected files verified.')
if __name__=='__main__':main()
