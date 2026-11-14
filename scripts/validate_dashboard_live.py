"""Actual JPEG -> dashboard API -> frozen YOLO/model smoke test, both model options."""
from pathlib import Path
import hashlib,json,time,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import cv2
import torch,ultralytics
from fastapi.testclient import TestClient
from app.recorded.server import create_app
from app.live.service import DashboardLiveService

ROOT=Path(__file__).resolve().parents[1]

def main():
    out=ROOT/'outputs/live_dashboard_integration_v1';out.mkdir(exist_ok=True)
    paths=[p for folder in [ROOT/'live-demo/assets/combined',ROOT/'live-demo/assets/cnn',ROOT/'integration/results']
           for p in folder.glob('*') if p.is_file()]
    paths += [ROOT/'live-demo/assets/best_custom_v2.pt']
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    before={str(p.relative_to(ROOT)):sha(p) for p in paths}
    service=DashboardLiveService('cuda' if torch.cuda.is_available() else 'cpu')
    reports=[]
    with TestClient(create_app(live_service=service)) as client:
        recorded_before=client.get('/api/review').json()
        for model in ['gru','cnn']:
            response=client.post('/api/live/start',headers={'X-Model':model});response.raise_for_status()
            token=response.json()['token'];cap=cv2.VideoCapture(str(ROOT/'live-demo/assets/sample.mp4'))
            fps=cap.get(cv2.CAP_PROP_FPS);count=0;begin=time.monotonic();updates=[];revision=-1
            while True:
                ok,frame=cap.read()
                if not ok:break
                jpeg=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,90])[1].tobytes()
                response=client.post('/api/live/frame',headers={'X-Session':token,'X-Time':str(count/fps)},content=jpeg)
                response.raise_for_status();view=response.json()
                assert view['model']==model
                assert sum(view['counts'].values())==len(view['events'])
                if revision!=view['revision']:
                    updates.append(dict(frame=count,counts=view['counts'],events=view['events']))
                    revision=view['revision']
                count+=1
                if count%150==0:print(model,count,'real frames passed',flush=True)
            cap.release()
            pending=view['pending'];response=client.post('/api/live/stop',headers={'X-Session':token});response.raise_for_status()
            final=response.json()
            assert final['closed'] and final['pending']==0
            assert final==client.post('/api/live/stop',headers={'X-Session':token}).json()
            assert client.post('/api/live/frame',headers={'X-Session':token,'X-Time':'21'},content=jpeg).status_code==409
            reports.append(dict(model=model,frames=count,pending_before=pending,pending_after=0,
                counts=final['counts'],seconds=round(time.monotonic()-begin,2),updates=updates,final=final))
        assert recorded_before==client.get('/api/review').json()
    assert before=={str(p.relative_to(ROOT)):sha(p) for p in paths}
    result=dict(reports=reports,weights_and_saved_results_unchanged=True,protected=before,
        device=service.device,torch_version=torch.__version__,ultralytics_version=ultralytics.__version__,
        recorded_result_count=len(recorded_before['records']),recorded_map_count=recorded_before['summary']['court_locations_available'],
        limitation='Integration smoke test on previously viewed sample. Not new accuracy or Mac/iPhone timing evidence.')
    (out/'api_smoke.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({**result,'protected':len(before),'reports':[{k:v for k,v in r.items() if k not in ['updates','final']} for r in reports]},indent=2))

if __name__=='__main__':main()
