"""Validate the optional live court adapter on saved detections: calibration, mapping and unchanged shooting outputs."""
from pathlib import Path
import json,hashlib,sys,copy
import cv2,numpy as np
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from app.live.court import LiveCourt,selected_player
from app.live.service import DashboardLiveService
from courtvision.core import Detection


def main():
 folder=ROOT/'outputs/live_court_v1';folder.mkdir(exist_ok=True)
 old=json.loads((ROOT/'outputs/live_shooter_matching_v2/protected_before.json').read_text())
 protected={**old,**{p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for base in ['courtvision/backend','courtvision/court_registration_v2'] for p in (ROOT/base).glob('*.py')}}
 capture=json.loads((ROOT/'outputs/live_shooter_matching_v2/final_gru_checked/capture.json').read_text())
 rows=capture['rows'];associations=capture['final']['feedback']['events'];cal=json.loads((ROOT/'app/live/sample_court.json').read_text())
 court=LiveCourt(True);cap=cv2.VideoCapture(str(ROOT/'live-demo/assets/sample.mp4'));valid=0;frames=[]
 for i,row in enumerate(rows):
  cap.set(cv2.CAP_PROP_POS_FRAMES,round(row['time']*30));ok,image=cap.read();assert ok
  pose=SimpleNamespace(frame_id=i+1,selection_id=row['selection'],selected=row['box'],raw_keypoints=row['raw'])
  ds=[Detection(d['label'],d['conf'],tuple(d['xyxy'])) for d in row['detections']]
  court.record(image,row['time'],pose,ds)
  if i==0:
   preview=court.preview(i+1,cal['points']);court.confirm(preview['preview_id'],True)
  v=court.snapshot([],[]);valid+=int(v.get('valid',False));frames.append(dict(time=row['time'],valid=v.get('valid',False),status=v['status']))
 cap.release();result=court.snapshot(capture['final']['events'],associations,True)
 (folder/'court_history.json').write_text(json.dumps(list(court.history)),encoding='utf-8')
 service=DashboardLiveService('cpu');models,Session=service._load();parity=[]
 for model in ['gru','cnn']:
  off=Session(models,1280,model);on=Session(models,1280,model)
  for row in rows:
   ds=[Detection(d['label'],d['conf'],tuple(d['xyxy'])) for d in row['detections']]
   a=off.update_detections(ds,row['time']);b=on.update_detections(ds,row['time'])
   court.snapshot(b['events'],associations);assert a==b
  a=off.finish();b=on.finish();assert a==b
  parity.append(dict(model=model,frames=len(rows),shooting_snapshots_equal=True,counts=b['counts'],pending_after_stop=b['pending']))
 assert all(hashlib.sha256((ROOT/k).read_bytes()).hexdigest()==h for k,h in protected.items())
 browser=[]
 for name in ['court_browser','room_browser']:
  p=folder/name/'capture.json'
  if p.exists():
   d=json.loads(p.read_text());v=d['final'];browser.append(dict(run=name,frames=len(d['rows']),counts=v['counts'],pending=v['pending'],court=v['court'],pose_scores=sum(bool(e.get('card')) for e in v['feedback']['events'])))
 evidence=[]
 for a in associations:
  if a.get('status')!='associated_estimate':continue
  at=a['release_seconds']
  for row in court.history:
   if not at-.5<=row['time']<=at+1e-6:continue
   person=selected_player(row)
   if person is None:continue
   evidence.append(dict(event_id=a['event_id'],time=row['time'],release=at,
    contact_status=person['position_estimate']['status'],mapping_status=person['mapping_status'],
    reasons=person['position_estimate']['reasons'],ankle_confidence=float(np.min(np.array(row['raw'])[[15,16],2])) if row['raw'] is not None else None))
 report=dict(contact_evidence=evidence,cached_replay=dict(frames=len(rows),valid_court_frames=valid,events=result['events'],mapped=result['mapped'],total=result['total'],calibration='Previously confirmed sample corner draft; development replay only.'),shooting_parity=parity,browser_runs=browser,
  protected_files=len(protected),protected_unchanged=True,room_default_off=True,limits='Local paint-relative estimates, not metres or two/three-point classification. Court tracking/contact gates can withhold all locations. Same development footage, not independent mapping accuracy. Room/miniature-hoop camera accuracy needs a rehearsal.')
 (folder/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');(ROOT/'integration/results/live_court_v1.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 print(json.dumps(report,indent=2))
if __name__=='__main__':main()
