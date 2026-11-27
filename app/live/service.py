"""Session adapter for the dashboard; delegates all inference to live-demo/engine.py."""
import importlib.util
import math
import os
from pathlib import Path
import secrets
import threading
import courtvision  # Keep the shared root package available before the portable shooting engine loads.
from .form import ReferenceStore, FrozenFormRuntime, LiveFormFeedback, SCORERS, DEFAULT_SCORER
from .pose import FrozenPoseDetector, SelectedPersonPreview
from .court import LiveCourt
from .regions import ShootingRegions
from .diagnostics import LiveDiagnostics
from courtvision.room_inputs import profile_for_model

ROOT = Path(__file__).resolve().parents[2]
MODEL_LABELS = {'gru':'Combined GRU', 'cnn':'Trajectory 1D CNN'}


class LiveError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class DashboardLiveService:
    """One active local camera session, serialized frames and idempotent Stop."""
    def __init__(self, device='auto', loader=None, pose_loader=None, form_loader=None, reference_store=None):
        self.device = device
        self.diagnostics = None
        self.loader = loader or self._load
        self.lock = threading.Lock()
        self.models = self.session_factory = None
        self.token = self.session = self.shape = self.final = None
        self.model_name = 'gru'
        self.room_recovery = False
        self.closed = True
        self.pose_loader = pose_loader or FrozenPoseDetector
        self.pose_detector = None
        self.pose = SelectedPersonPreview()
        self.form_loader=form_loader or FrozenFormRuntime
        self.reference_store=reference_store or ReferenceStore()
        self.form_runtime=None
        self.form_runtimes={}      # one frozen form runtime per chosen scorer, loaded on first use
        self.feedback=LiveFormFeedback()
        self.court=LiveCourt();self.court_association=LiveFormFeedback();self.regions=ShootingRegions()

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

    def start(self, model_name, pose_enabled=False, form_options=None):
        if model_name not in MODEL_LABELS:
            raise LiveError(400,'Choose Combined GRU or Trajectory 1D CNN.')
        options=form_options or {}
        if not isinstance(options,dict) or type(options.get('enabled',False)) is not bool:raise LiveError(400,'Invalid feedback options.')
        enabled=options.get('enabled',False);profile=references=None
        region_enabled=options.get('regions_enabled',False)
        if type(region_enabled) is not bool:raise LiveError(400,'Invalid shooting region option.')
        room_recovery=options.get('room_recovery',False)
        if type(room_recovery) is not bool:raise LiveError(400,'Invalid room recovery option.')
        if room_recovery and not region_enabled:raise LiveError(400,'Select the active basket and shooting area for room recovery.')
        court_enabled=options.get('court_enabled',False)
        if type(court_enabled) is not bool:raise LiveError(400,'Invalid court mapping option.')
        name=options.get('name','Selected player');hand=options.get('hand','right');source=options.get('source','camera')
        scorer=options.get('scorer',DEFAULT_SCORER)
        pose_only_fallback=options.get('pose_only_fallback',False)
        if type(pose_only_fallback) is not bool:raise LiveError(400,'Invalid pose-only fallback option.')
        if scorer not in SCORERS:raise LiveError(400,'Choose a form scorer: '+', '.join(SCORERS.values())+'.')
        try:
            if enabled:
                if source not in ['sample','camera']:raise ValueError('Invalid input source.')
                if options.get('profile_id'):
                    profile,references=self.reference_store.load(options['profile_id'],source)
                    name,hand=profile['name'],profile['hand']
                elif hand not in ['left','right'] or not isinstance(name,str) or not 1<=len(name.strip())<=60:
                    raise ValueError('Enter the player name and shooting hand before enrolment.')
        except (ValueError,OSError,KeyError) as error:raise LiveError(400,str(error)) from error
        if court_enabled and not enabled and options.get('court_hand') not in ['left','right']:raise LiveError(400,'Choose the shooter hand for court matching.')
        pose_enabled=pose_enabled or enabled or court_enabled
        with self.lock:
            if self.models is None:
                try:
                    self.models, self.session_factory = self.loader()
                except Exception as error:
                    print(f'Live model loading failed: {error}', flush=True)
                    raise LiveError(503,'Live models could not load. Check Terminal and prepared live-demo assets; try --device cpu for an accelerator error.') from error
            # An explicitly requested reference/feedback session must be usable
            # before replacing a running session or accepting camera frames.
            if enabled and scorer not in self.form_runtimes:
                try:self.form_runtimes[scorer]=self.form_loader(self.device) if scorer==DEFAULT_SCORER else self.form_loader(self.device,scorer)
                except Exception as error:
                    if scorer!=DEFAULT_SCORER:
                        # Only this choice is disabled; the default scorer keeps working.
                        raise LiveError(503,'Form scorer unavailable: '+str(error)+' Choose another form scorer, or turn off pose feedback for shooting only.') from error
                    raise LiveError(503,'Pose reference session could not start: '+str(error)+
                        '. Restart with the updated launcher to install the required dependencies. '
                        'For shooting only, turn off pose feedback before Start.') from error
            if enabled:self.form_runtime=self.form_runtimes[scorer]
            pose_error=None
            if pose_enabled and self.pose_detector is None:
                try:self.pose_detector=self.pose_loader(self.device)
                except Exception as error:pose_error=str(error)
            if pose_enabled and self.pose_detector is not None and hasattr(self.pose_detector,'imgsz'):
                import numpy as np
                wanted=1280 if enabled or court_enabled else 640
                if self.pose_detector.imgsz!=wanted:
                    self.pose_detector.imgsz=wanted
                    try:self.pose_detector.predict(np.zeros((720,1280,3),dtype=np.uint8))
                    except Exception as error:pose_error=str(error)
            if enabled and pose_error:
                raise LiveError(503,'Pose reference session could not start: '+pose_error+
                    '. Check the pose assets and camera setup before collecting reference shots.')
            if self.session is not None and not self.closed:
                replaced = self.session.finish()
                if self.diagnostics is not None:
                    self.diagnostics.finish(replaced, 'restart')
            self.pose=SelectedPersonPreview(self.pose_detector,pose_enabled,pose_error)
            self.token = secrets.token_hex(16)
            form_error=None;environment_warning=None
            if enabled:
                from app.pose.environment import warning
                environment_warning=warning()
                if environment_warning:print(environment_warning,flush=True)
            try:self.feedback=LiveFormFeedback(enabled,name,hand,self.form_runtime,profile,references,form_error,self.token,environment_warning=environment_warning,scorer=scorer,pose_only_fallback=pose_only_fallback)
            except Exception as error:self.feedback=LiveFormFeedback(enabled,name,hand,error='Reference scoring unavailable: '+str(error),session_id=self.token,environment_warning=environment_warning,scorer=scorer)
            self.regions=ShootingRegions(region_enabled)
            self.court=LiveCourt(court_enabled)
            self.court_association=LiveFormFeedback(enabled=court_enabled and not enabled,hand=hand if enabled else options.get('court_hand','right'))
            self.model_name = model_name
            self.room_recovery = room_recovery
            self.session = self.shape = self.final = None
            if self.diagnostics is not None:
                self.diagnostics.close()
            self.diagnostics = None
            if os.environ.get('COURTVISION_LIVE_DIAGNOSTICS') == '1':
                self.diagnostics = LiveDiagnostics(ROOT/'outputs/live_diagnostics', ROOT,
                    model_name, self.device, self.models.config, room_recovery=self.room_recovery)
            self.closed = False
            return dict(token=self.token,device=self.device,model=model_name,model_label=MODEL_LABELS[model_name],
                        room_recovery=self.room_recovery,room_input_profile=profile_for_model(model_name) if self.room_recovery else None,
                        pose=self.pose.snapshot(),feedback=self.feedback.snapshot([]),court=self.court.snapshot([],[]),regions=self.regions.snapshot())

    def _new_session(self, width):
        options={'room_recovery':True} if self.room_recovery else {}
        return self.session_factory(self.models,width,self.model_name,**options)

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
                    self.session = self._new_session(image.shape[1])
                    self.shape = image.shape
                if image.shape != self.shape:
                    raise ValueError('Camera orientation changed. Stop and restart.')
                self.regions.observe(image)
                if self.regions.pending:
                    # Preview is not a shooting frame: no detector/tracker/pose histories advance.
                    view=self.session.snapshot();view['status']='Setup paused — mark both regions before shooting.'
                    return {**view,'pose':self.pose.snapshot(),'feedback':self._feedback_view(view),
                            'court':self.court.snapshot([],[]),'regions':self.regions.snapshot()}
                detections=[]
                if self.court.enabled or self.regions.enabled or self.diagnostics is not None:
                    detections=self.models.detector.predict(image)
                    accepted=self.regions.filter(detections,seconds)
                    view=self.session.update_detections(accepted,seconds)
                    if self.diagnostics is not None:
                        self.diagnostics.frame(seconds,image.shape,detections,accepted,view,self.regions.snapshot())
                else:view=self.session.update(image,seconds)
                pose=self.pose.update(image,seconds,view['boxes'])
                self.feedback.record(seconds,self.pose,view['boxes'])
                self.court_association.record(seconds,self.pose,view['boxes'])
                self.court.record(image,seconds,self.pose,detections)
                feedback=self._feedback_view(view)
                if self.diagnostics is not None:
                    self.diagnostics.pose_state(seconds,pose,feedback)
                return {**view,'pose':pose,'feedback':feedback,'court':self._court_view(view,feedback),'regions':self.regions.snapshot()}
            except (ValueError,TypeError) as error:
                raise LiveError(400,str(error)) from error
            except Exception as error:
                print(f'Live inference failed: {error}',flush=True)
                raise LiveError(500,'Inference failed. Check Terminal; try --device cpu for an accelerator error.') from error

    def select_regions(self,token,body):
        with self.lock:
            self._authenticate(token)
            if self.closed:raise LiveError(409,'Start a session before selecting regions.')
            try:return self.regions.configure(body)
            except ValueError as error:raise LiveError(400,str(error)) from error

    def select_shooter(self, token, frame_id, person):
        with self.lock:
            self._authenticate(token)
            if self.closed:raise LiveError(409,'Start a live session before selecting a shooter.')
            try:
                if isinstance(frame_id,bool) or not isinstance(frame_id,int):raise ValueError('Invalid selection frame.')
                if person is not None and (isinstance(person,bool) or not isinstance(person,int)):raise ValueError('Invalid person.')
                return self.pose.select(frame_id,person)
            except ValueError as error:raise LiveError(409,str(error)) from error

    def _feedback_view(self,view):
        try:return self.feedback.snapshot(view['events'],getattr(getattr(self.session,'recovery',None),'events',[]),view['closed'])
        except Exception as error:
            return dict(enabled=self.feedback.enabled,events=[],status='Pose feedback unavailable; shooting continues. '+str(error))

    def _court_view(self,view,feedback):
        try:
            association=feedback if self.feedback.enabled else self.court_association.snapshot(view['events'],getattr(getattr(self.session,'recovery',None),'events',[]),view['closed'])
            return self.court.snapshot(view['events'],association.get('events',[]),view['closed'])
        except Exception as error:
            return dict(enabled=self.court.enabled,status='Court mapping unavailable; shooting continues. '+str(error),events=[],mapped=0,total=len(view['events']))

    def calibrate_court(self,token,body):
        with self.lock:
            self._authenticate(token)
            if self.closed:raise LiveError(409,'Start a live session before calibrating.')
            try:
                if not isinstance(body,dict):raise ValueError('Invalid calibration request.')
                if body.get('action')=='preview':return self.court.preview(body.get('frame_id'),body.get('points'))
                if body.get('action')=='confirm':return self.court.confirm(body.get('preview_id'),body.get('confirmed'))
                raise ValueError('Unknown calibration action.')
            except ValueError as error:raise LiveError(400,str(error)) from error

    def save_reference_profile(self,token,event_ids):
        with self.lock:
            self._authenticate(token)
            if not self.closed:raise LiveError(409,'Stop first, then review the final reference shots.')
            try:return self.feedback.save_profile(self.reference_store,event_ids)
            except (ValueError,OSError) as error:raise LiveError(400,str(error)) from error

    def stop(self, token):
        with self.lock:
            self._authenticate(token)
            if not self.closed:
                session = self.session or self._new_session(1280)
                view=session.finish()
                feedback=self._feedback_view(view)
                if self.diagnostics is not None:
                    self.diagnostics.pose_state(self.pose.last_time or 0,self.pose.snapshot(closed=True),feedback)
                    self.diagnostics.finish(view)
                self.final = {**view,'pose':self.pose.snapshot(closed=True),'feedback':feedback,'court':self._court_view(view,feedback),'regions':self.regions.snapshot()}
                self.closed = True
            return self.final

    def shutdown(self):
        with self.lock:
            if self.session is not None and not self.closed:
                self.final = self.session.finish()
                if self.diagnostics is not None:
                    self.diagnostics.finish(self.final, 'shutdown')
                self.closed = True
            if self.diagnostics is not None:
                self.diagnostics.close()
