"""Session adapter for the dashboard; delegates all inference to live-demo/engine.py."""
import importlib.util
import math
import os
from pathlib import Path
import secrets
import threading
from .pose import FrozenPoseDetector, SelectedPersonPreview

ROOT = Path(__file__).resolve().parents[2]
MODEL_LABELS = {'gru':'Combined GRU', 'cnn':'Trajectory 1D CNN'}


class LiveError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class DashboardLiveService:
    """One active local camera session, serialized frames and idempotent Stop."""
    def __init__(self, device='auto', loader=None, pose_loader=None):
        self.device = device
        self.loader = loader or self._load
        self.lock = threading.Lock()
        self.models = self.session_factory = None
        self.token = self.session = self.shape = self.final = None
        self.model_name = 'gru'
        self.closed = True
        self.pose_loader = pose_loader or FrozenPoseDetector
        self.pose_detector = None
        self.pose = SelectedPersonPreview()

    def _load(self):
        os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1')
        import numpy as np
        import torch
        spec = importlib.util.spec_from_file_location('courtvision_dashboard_live_engine', ROOT/'live-demo/engine.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        device = self.device
        if device == 'auto':
            device = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
        models = module.Models(device)
        models.detector.predict(np.zeros((720,1280,3),np.uint8))
        self.device = device
        return models, module.LiveSession

    def start(self, model_name, pose_enabled=False):
        if model_name not in MODEL_LABELS:
            raise LiveError(400,'Choose Combined GRU or Trajectory 1D CNN.')
        with self.lock:
            if self.models is None:
                try:
                    self.models, self.session_factory = self.loader()
                except Exception as error:
                    print(f'Live model loading failed: {error}', flush=True)
                    raise LiveError(503,'Live models could not load. Check Terminal and prepared live-demo assets; try --device cpu for an accelerator error.') from error
            if self.session is not None and not self.closed:
                self.session.finish()
            pose_error=None
            if pose_enabled and self.pose_detector is None:
                try:self.pose_detector=self.pose_loader(self.device)
                except Exception as error:pose_error=str(error)
            self.pose=SelectedPersonPreview(self.pose_detector,pose_enabled,pose_error)
            self.token = secrets.token_hex(16)
            self.model_name = model_name
            self.session = self.shape = self.final = None
            self.closed = False
            return dict(token=self.token,device=self.device,model=model_name,model_label=MODEL_LABELS[model_name],pose=self.pose.snapshot())

    def _authenticate(self, token):
        if not token or token != self.token:
            raise LiveError(409,'Session ended. Press Start again.')

    def frame(self, token, when, payload):
        import cv2
        import numpy as np
        with self.lock:
            self._authenticate(token)
            if self.closed:
                raise LiveError(409,'Recording finished. Press Start again.')
            try:
                seconds = float(when)
                if not math.isfinite(seconds) or seconds < 0 or not 0 < len(payload) <= 3_000_000:
                    raise ValueError('Invalid frame or timestamp.')
                image = cv2.imdecode(np.frombuffer(payload,np.uint8),cv2.IMREAD_COLOR)
                if image is None or max(image.shape[:2]) > 1920:
                    raise ValueError('Could not decode camera frame.')
                if self.session is None:
                    self.session = self.session_factory(self.models,image.shape[1],self.model_name)
                    self.shape = image.shape
                if image.shape != self.shape:
                    raise ValueError('Camera orientation changed. Stop and restart.')
                view=self.session.update(image,seconds)
                return {**view,'pose':self.pose.update(image,seconds,view['boxes'])}
            except (ValueError,TypeError) as error:
                raise LiveError(400,str(error)) from error
            except Exception as error:
                print(f'Live inference failed: {error}',flush=True)
                raise LiveError(500,'Inference failed. Check Terminal; try --device cpu for an accelerator error.') from error

    def select_shooter(self, token, frame_id, person):
        with self.lock:
            self._authenticate(token)
            if self.closed:raise LiveError(409,'Start a live session before selecting a shooter.')
            try:
                if isinstance(frame_id,bool) or not isinstance(frame_id,int):raise ValueError('Invalid selection frame.')
                if person is not None and (isinstance(person,bool) or not isinstance(person,int)):raise ValueError('Invalid person.')
                return self.pose.select(frame_id,person)
            except ValueError as error:raise LiveError(409,str(error)) from error

    def stop(self, token):
        with self.lock:
            self._authenticate(token)
            if not self.closed:
                session = self.session or self.session_factory(self.models,1280,self.model_name)
                self.final = {**session.finish(),'pose':self.pose.snapshot(closed=True)}
                self.closed = True
            return self.final

    def shutdown(self):
        with self.lock:
            if self.session is not None and not self.closed:
                self.final = self.session.finish()
                self.closed = True
