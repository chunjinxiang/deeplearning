"""Opt-in localhost test server capturing observations for reproducible matching audits.
No raw video or model weights are written. Use a separate port from the user's app.
"""
from pathlib import Path
import argparse,sys,json,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from app.live.service import DashboardLiveService
from app.recorded.server import create_app
import uvicorn

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--label',required=True);parser.add_argument('--port',type=int,default=8768)
    args=parser.parse_args()
    if not args.label.replace('_','').isalnum():raise ValueError('Use an alphanumeric run label.')
    folder=ROOT/'outputs/live_shooter_matching_v2'/args.label;folder.mkdir(parents=True,exist_ok=False)
    class AuditService(DashboardLiveService):
        def start(self,*args,**kwargs):
            result=super().start(*args,**kwargs);self.audit_rows=[];self.audit_start=time.monotonic()
            if not hasattr(self,'audit_predict'):
                self.audit_predict=self.models.detector.predict
                def predict(image):
                    detections=self.audit_predict(image)
                    self.audit_detections=[dict(label=d.label,xyxy=list(map(float,d.xyxy)),conf=float(d.confidence)) for d in detections]
                    return detections
                self.models.detector.predict=predict
            return result
        def frame(self,token,when,payload):
            view=super().frame(token,when,payload)
            self.audit_rows.append(dict(time=float(when),selection=self.pose.selection_id if self.pose.selected is not None else None,
                raw=self.pose.raw_keypoints,box=self.pose.selected,boxes=view['boxes'],detections=self.audit_detections,frame_id=self.pose.frame_id))
            return view
        def stop(self,token):
            result=super().stop(token)
            if self.session is not None:
                data=dict(rows=self.audit_rows,events=self.session.recovery.events,final=result,wall_seconds=time.monotonic()-self.audit_start)
                (folder/'capture.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
            return result
    uvicorn.run(create_app(live_service=AuditService('cuda')),host='127.0.0.1',port=args.port)
if __name__=='__main__':main()

