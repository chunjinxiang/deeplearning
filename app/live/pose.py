"""Opt-in frozen pose preview and conservative, explicitly selected person tracking.

No form scores, court positions or shooter-to-shot associations are produced here.
"""
from pathlib import Path
import hashlib
import math

ROOT=Path(__file__).resolve().parents[2]
POSE_SHA256='29b17eaf3a3117cbea906090dbedf9159f7c6a49db58ec8b99ed2dfde1cf6eb2'
POSE_IMGSZ=640  # Preview only; recorded form extraction used 1280.


def overlap(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0]))
    y=max(0,min(a[3],b[3])-max(a[1],b[1]))
    inter=x*y
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/union if union>0 else 0


class FrozenPoseDetector:
    def __init__(self,device):
        from ultralytics import YOLO
        path=ROOT/'.cache/models/yolo11m-pose.pt'
        if not path.is_file():
            raise ValueError('Pose weights are missing. Use the pose-enabled package or restore .cache/models/yolo11m-pose.pt.')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=POSE_SHA256:
            raise ValueError('Pose checkpoint hash differs from the recorded integration model.')
        self.model=YOLO(str(path));self.device=device;self.imgsz=POSE_IMGSZ
        import numpy as np
        self.predict(np.zeros((640,640,3),dtype=np.uint8))

    def predict(self,image):
        import torch
        with torch.inference_mode():
            result=self.model.predict(image,imgsz=self.imgsz,conf=.25,device=self.device,verbose=False)[0]
        if result.keypoints is None:return []
        boxes=result.boxes.xyxy.cpu().numpy()
        points=result.keypoints.data.cpu().numpy()
        return [{'box':b.tolist(),'keypoints':p.tolist()} for b,p in zip(boxes,points)]


class SelectedPersonPreview:
    """Tracks only the selected box; loss/overlap revokes selection, never re-identifies."""
    def __init__(self,detector=None,enabled=False,error=None):
        self.detector=detector;self.enabled=enabled;self.error=error
        self.frame_id=0;self.people=[];self.selected=None;self.last_time=None
        self.raw_keypoints=None;self.selection_id=0
        self.keypoints=[];self.status='Choose Select shooter to mark a person.'

    def select(self,frame_id,person):
        if not self.enabled or self.error:raise ValueError('Pose preview is not available for this session.')
        if frame_id!=self.frame_id:raise ValueError('The selection frame changed. Select a person in the latest paused image.')
        if person is None:
            self.selected=None;self.keypoints=[];self.status='Selection cleared. Choose Select shooter.'
        else:
            match=next((p for p in self.people if p['id']==person),None)
            if match is None:raise ValueError('That person is no longer in this frame.')
            # Do not choose through an overlapping pair of detections.
            if any(p['id']!=person and overlap(p['box'],match['box'])>.2 for p in self.people):
                raise ValueError('People overlap here. Resume until they separate, then select again.')
            self.selected=match['box'][:];self.keypoints=[];self.raw_keypoints=None;self.last_time=None;self.selection_id+=1
            self.status='Person selected. Waiting for the next frame.'
        return self.snapshot()

    def update(self,image,seconds,boxes):
        self.frame_id+=1;self.keypoints=[];self.raw_keypoints=None
        self.people=[{'id':i+1,'box':list(b[1:])} for i,b in enumerate(
            b for b in boxes if b[0]=='player' and len(b)==5 and all(math.isfinite(v) for v in b[1:])
            and b[3]>b[1] and b[4]>b[2])]
        if not self.enabled or self.error:return self.snapshot()
        if self.selected is not None:
            ranked=sorted([(overlap(self.selected,p['box']),p) for p in self.people],key=lambda x:x[0],reverse=True)
            ambiguous=len(ranked)>1 and (ranked[0][0]-ranked[1][0]<.15 or overlap(ranked[0][1]['box'],ranked[1][1]['box'])>.2)
            gap=self.last_time is not None and seconds-self.last_time>.5
            if not ranked or ranked[0][0]<.3 or ambiguous or gap:
                self.selected=None;self.status='Selection lost or ambiguous. Select the shooter again.'
            else:
                self.selected=ranked[0][1]['box'][:]
                try:
                    poses=self.detector.predict(image)
                    matches=sorted([(overlap(self.selected,p['box']),p) for p in poses],key=lambda x:x[0],reverse=True)
                    if not matches or matches[0][0]<.3 or (len(matches)>1 and matches[0][0]-matches[1][0]<.15):
                        self.status='Selected person tracked; pose is not clear in this frame.'
                    else:
                        points=matches[0][1]['keypoints']
                        if len(points)==17 and all(len(p)==3 and all(math.isfinite(v) for v in p) for p in points):
                            self.raw_keypoints=[list(map(float,p)) for p in points]
                        self.keypoints=[([float(x),float(y),float(c)] if all(math.isfinite(v) for v in (x,y,c)) and c>=.5 and x>0 and y>0
                                         else None) for x,y,c in points] if len(points)==17 else []
                        self.status='Selected person · live skeleton' if any(self.keypoints) else 'Selected person tracked; joints are not clear.'
                except Exception as error:
                    # Disable only the preview. Shooting inference and Stop remain available.
                    self.error='Pose preview unavailable; shooting continues. '+str(error)
                    self.keypoints=[]
        self.last_time=seconds
        return self.snapshot()

    def snapshot(self,closed=False):
        return dict(enabled=self.enabled,available=self.enabled and not self.error,
                    model='Frozen YOLO11m-pose',preview_imgsz=getattr(self.detector,'imgsz',POSE_IMGSZ),frame_id=self.frame_id,selection_id=self.selection_id,
                    people=self.people if self.enabled and not closed else [],
                    selected_box=self.selected if not closed and not self.error else None,
                    keypoints=self.keypoints if not closed and not self.error else [],
                    status=('Session stopped. Select the shooter again after starting.' if closed else self.error or self.status)
                           if self.enabled else 'Skeleton preview is off.')
