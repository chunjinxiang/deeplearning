"""Same-frame shooting parity and historical shooter association with frozen form feedback."""
from pathlib import Path
import sys,json,time,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cv2,torch
from fastapi.testclient import TestClient
from app.recorded.server import create_app
from app.live.service import DashboardLiveService


def main():
    folder=ROOT/'outputs/live_form_feedback_v1';folder.mkdir(exist_ok=True)
    protected=json.loads((folder/'protected_before.json').read_text())
    service=DashboardLiveService('cuda' if torch.cuda.is_available() else 'cpu')
    reports=[]
    with TestClient(create_app(live_service=service)) as client:
        saved=client.get('/api/review').json()
        for model in ['gru','cnn']:
            finals=[]
            for enabled in [False,True]:
                response=client.post('/api/live/start',headers={'X-Model':model,'X-Pose':'on' if enabled else 'off'},json={'enabled':enabled,'source':'sample','profile_id':'sample_navy_v1'})
                response.raise_for_status();token=response.json()['token']
                if enabled:assert response.json()['pose']['available'],response.text
                cap=cv2.VideoCapture(str(ROOT/'live-demo/assets/sample.mp4'));fps=cap.get(cv2.CAP_PROP_FPS)
                frames=skeleton_frames=selected_frames=0;selection_done=False;first_lost=None;samples=[];begin=time.monotonic()
                while True:
                    ok,image=cap.read()
                    if not ok:break
                    jpeg=cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,90])[1].tobytes()
                    response=client.post('/api/live/frame',headers={'X-Session':token,'X-Time':str(frames/fps)},content=jpeg)
                    response.raise_for_status();view=response.json();pose=view['pose']
                    if pose['selected_box'] is not None:selected_frames+=1
                    if enabled and frames%100==0:
                        (folder/(model+'_progress.json')).write_text(json.dumps(view,indent=2),encoding='utf-8')
                    if any(pose['keypoints']):
                        skeleton_frames+=1
                    if enabled and frames%100==0:
                        (folder/(model+'_progress.json')).write_text(json.dumps(view,indent=2),encoding='utf-8')
                        if len(samples)<3 and frames%15==0:
                            samples.append({'frame':frames,'seconds':frames/fps,'pose':pose})
                    if enabled and not selection_done and pose['people']:
                        # Harness choice only: largest visible box in this already reviewed single-shooter sample.
                        # The live interface requires an explicit user choice instead.
                        p=max(pose['people'],key=lambda p:(p['box'][2]-p['box'][0])*(p['box'][3]-p['box'][1]))
                        r=client.post('/api/live/shooter',headers={'X-Session':token,'X-Pose-Frame':str(pose['frame_id']),'X-Person':str(p['id'])})
                        r.raise_for_status();selection_done=True
                    if enabled and 'lost or ambiguous' in pose['status'] and first_lost is None:first_lost=frames
                    frames+=1
                    if enabled and frames%100==0:
                        (folder/(model+'_progress.json')).write_text(json.dumps(view,indent=2),encoding='utf-8')
                    if frames%200==0:print(model,'pose',enabled,frames,'frames',flush=True)
                cap.release();end=client.post('/api/live/stop',headers={'X-Session':token});end.raise_for_status()
                final=end.json();
                if enabled:
                    import numpy as np
                    history=list(service.feedback.history)
                    np.savez_compressed(folder/(model+'_history.npz'),times=[r['time'] for r in history],selections=[r['selection'] or -1 for r in history],keypoints=[r['raw'] if r['raw'] is not None else np.full((17,3),np.nan) for r in history])
                    (folder/(model+'_raw_events.json')).write_text(json.dumps(service.session.recovery.events,default=lambda a:a.tolist()),encoding='utf-8')
                assert final['pending']==0 and final['pose']['keypoints']==[]
                finals.append({k:v for k,v in final.items() if k not in ['pose','feedback']})
                reports.append(dict(model=model,pose_enabled=enabled,frames=frames,seconds=round(time.monotonic()-begin,2),
                    skeleton_frames=skeleton_frames,selected_frames=selected_frames,first_selection_lost_frame=first_lost,
                    counts=final['counts'],pending_after=final['pending'],samples=samples,events=final['events'],feedback=final['feedback']))
                if enabled:assert skeleton_frames>0
            assert finals[0]==finals[1],f'{model}: shooting changed on identical input frames'
        assert saved==client.get('/api/review').json()
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in protected.items())
    result=dict(reports=reports,same_frame_shooting_parity=True,weights_and_results_unchanged=True,protected=protected,
        device=service.device,pose_model='Existing YOLO11m-pose',pose_feedback_imgsz=1280,
        limitations='Sequential JPEG API replay on Windows; not live camera accuracy or Mac performance. Selection is geometric, not person re-identification. Association is an estimate; feedback compares with disjoint provisional navy references, not correct technique.')
    (folder/'report.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps([{k:v for k,v in r.items() if k!='samples'} for r in reports],indent=2))
if __name__=='__main__':main()
