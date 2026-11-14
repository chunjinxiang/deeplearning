"""Adapters for existing detector objects, explicit local YOLO weights, or external boxes."""
from dataclasses import dataclass,field
from pathlib import Path
import importlib
import os
import threading
import cv2
import numpy as np
from courtvision.court_registration_v2.core import digest


@dataclass
class DetectionBatch:
    detections:list=field(default_factory=list)
    status:str='available'
    source:str='external'
    detail:str=''


class UnavailableDetector:
    def __init__(self,detail='No explicit detector configured.'):self.detail=detail
    def detect(self,frame,frame_index,timestamp_seconds):
        return DetectionBatch(status='detector_unavailable',source='none',detail=self.detail)


class ExistingDetectorAdapter:
    """Accept the existing courtvision.core.YOLODetector.predict interface unchanged."""
    def __init__(self,detector):self.detector=detector;self.lock=threading.Lock()
    def detect(self,frame,frame_index,timestamp_seconds):
        with self.lock:rows=self.detector.predict(frame)
        return DetectionBatch([dict(xyxy=list(d.xyxy),confidence=float(d.confidence),player_id=None)
            for d in rows if d.label in {'person','player'}],source='existing_detector')


class LocalYoloDetector:
    """Same safe local YOLO inference used by the successful baseline; no downloads.

    Inputs/outputs are native pixels. Detection uses the baseline's 1280px
    working frame before 640px model inference. IDs are deliberately absent.
    """
    def __init__(self,weights,*,settings_directory,confidence=.25):
        path=Path(weights).resolve()
        if not path.is_file():raise FileNotFoundError('Explicit local player weights unavailable: '+str(path))
        import torch
        os.environ['YOLO_CONFIG_DIR']=str(Path(settings_directory).resolve())
        os.environ['YOLO_OFFLINE']='true';os.environ['YOLO_AUTOINSTALL']='false'
        from ultralytics.models.yolo.detect.predict import DetectionPredictor
        self.sha256=digest(path);self.path=str(path);self.lock=threading.Lock()
        names=torch.serialization.get_unsafe_globals_in_checkpoint(path)
        allowed=('torch.nn.modules.','ultralytics.nn.modules.','ultralytics.nn.tasks.')
        if not all(n.startswith(allowed) for n in names):raise ValueError('Unexpected detector checkpoint globals.')
        classes=[getattr(importlib.import_module(n.rsplit('.',1)[0]),n.rsplit('.',1)[1]) for n in names]
        with torch.serialization.safe_globals(classes):saved=torch.load(path,map_location='cpu',weights_only=True)
        self.model=saved['model'].float().eval();self.model.requires_grad_(False)
        labels=self.model.names
        labels=labels.items() if isinstance(labels,dict) else enumerate(labels)
        people=[i for i,n in labels if str(n).lower() in {'person','player'}]
        if not people:raise ValueError('Checkpoint has no person/player class.')
        self.predictor=DetectionPredictor(overrides=dict(imgsz=640,conf=confidence,classes=people,device='cpu',save=False,verbose=False))

    def detect(self,frame,frame_index,timestamp_seconds):
        import torch
        h,w=frame.shape[:2];dw=min(w,1280);dh=round(h*dw/w)
        im=cv2.resize(frame,(dw,dh),interpolation=cv2.INTER_AREA) if dw<w else frame
        with self.lock,torch.inference_mode():results=self.predictor(source=im,model=self.model,stream=False)
        boxes=results[0].boxes
        if boxes is None:return DetectionBatch(source='local_yolo')
        scale=np.array([w/dw,h/dh,w/dw,h/dh])
        return DetectionBatch([dict(xyxy=(b*scale).tolist(),confidence=float(c),player_id=None)
            for b,c in zip(boxes.xyxy.cpu().numpy(),boxes.conf.cpu().numpy())],source='local_yolo')


def optional_local_detector(weights,settings_directory):
    if weights is None:return UnavailableDetector()
    try:return LocalYoloDetector(weights,settings_directory=settings_directory)
    except Exception as exc:
        # A missing/incompatible local checkpoint must not disable court tracking.
        # Never fetch another checkpoint or use an unlabelled fallback detector.
        return UnavailableDetector(str(exc))
