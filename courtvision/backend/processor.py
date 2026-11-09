"""Timestamped-frame engine shared by file sessions and a future camera adapter."""
from copy import deepcopy
import hashlib
import math
import cv2
import numpy as np
from courtvision.core import Detection
from courtvision.court_registration_v2.video_tracking import RegistrationTracker,LOCAL,project,polygon_valid,floor_mask
from .contracts import BackendError,COORDINATES,VERSION,integer
from .detection import DetectionBatch,UnavailableDetector


def frame_digest(frame):
    return hashlib.sha256(frame.tobytes()).hexdigest()


def checked_detection(row,width,height):
    if not isinstance(row,dict):raise ValueError('Detection must be an object.')
    box=row.get('xyxy');score=row.get('confidence')
    if not isinstance(box,(list,tuple)) or len(box)!=4:raise ValueError('xyxy needs four native pixel numbers.')
    if any(isinstance(v,bool) or not isinstance(v,(int,float)) for v in [*box,score]):raise ValueError('Detection coordinates/confidence must be numbers.')
    d=Detection('player',float(score),tuple(map(float,box)))
    if not (0<=box[0]<box[2]<=width and 0<=box[1]<box[3]<=height):raise ValueError('Bounding box outside native frame.')
    identity=row.get('player_id')
    if identity is not None and (type(identity) not in (str,int) or identity==''):raise ValueError('player_id must be a nonempty string/integer or null.')
    return d,identity


def map_player(row,width,height,H,source):
    result=dict(player_id=None,identity_status='unavailable',confidence=None,xyxy=None,footpoint=None,
        court_xy=None,mapping_status='rejected',reasons=[],source=source,
        uncertainty=dict(method='bounding_box_bottom_center',calibrated_probability=False,
            warnings=['Ground contact is a bbox estimate; jumping/occlusion may invalidate it.'],sensitivity_radius_local=None))
    try:d,identity=checked_detection(row,width,height)
    except (ValueError,TypeError,OverflowError) as exc:
        result['reasons']=['invalid_detection'];result['detail']=str(exc);return result
    foot=np.array(d.floor_contact)
    result.update(player_id=identity,identity_status='externally_supplied' if identity is not None else 'unavailable',confidence=d.confidence,xyxy=list(d.xyxy),footpoint=foot.tolist())
    if d.confidence<.25:result['reasons']=['low_detection_confidence'];return result
    if foot[1]>=height-1:result['reasons']=['footpoint_clipped'];return result
    if H is None:result['reasons']=['registration_unavailable'];return result
    H=np.asarray(H,dtype=float)
    if H.shape!=(3,3) or not np.isfinite(H).all() or np.linalg.matrix_rank(H)<3:
        result['reasons']=['invalid_homography'];return result
    samples=foot+np.array([[0,0],[2,0],[-2,0],[0,2],[0,-2]])
    den=np.c_[samples,np.ones(len(samples))]@H[2]
    if not np.isfinite(H).all() or den.min()*den.max()<=0 or min(abs(den))<1e-9:
        result['reasons']=['unstable_projection'];return result
    points=project(samples,H)
    if not np.isfinite(points).all():result['reasons']=['unstable_projection'];return result
    sensitivity=float(np.max(np.linalg.norm(points[1:]-points[0],axis=1)))
    result['uncertainty']['sensitivity_radius_local']=sensitivity
    result['uncertainty']['perturbation_native_px']=2
    if sensitivity>.1:result['reasons']=['unstable_projection'];return result
    u,v=points[0]
    if not(-.45<=u<=1.45 and 0<=v<=1.8):result['reasons']=['outside_local_support'];return result
    extrapolated=not(0<=u<=1 and 0<=v<=1)
    result.update(court_xy=[float(u),float(v)],mapping_status='mapped_extrapolated' if extrapolated else 'mapped')
    if extrapolated:result['uncertainty']['warnings'].append('Outside four-corner paint support; extrapolated within tracked floor ROI.')
    return result


class FrameProcessor:
    """Process consecutive native BGR frames; caller owns source identity and IO.

    Calibration must come from explicit service confirmation. Live camera IO has
    not been validated; timestamp/index/size gaps require a new calibration.
    """
    def __init__(self,calibration,detector=None):
        if calibration.get('confirmed') is not True:raise BackendError('calibration_not_confirmed','Explicit calibration confirmation is required.',status=409)
        if calibration.get('coordinate_system',{}).get('id')!=COORDINATES['id']:raise BackendError('invalid_calibration','Unsupported coordinate system.')
        self.cal=deepcopy(calibration);self.detector=detector or UnavailableDetector()
        self.width=calibration['source']['width'];self.height=calibration['source']['height']
        ww=min(1280,self.width);wh=round(self.height*ww/self.width)
        self.working_size=(ww,wh);self.S=np.diag([ww/self.width,wh/self.height,1.])
        self.tracker=RegistrationTracker(self.S@np.asarray(calibration['fit']['H_court_to_image']))
        self.last_index=None;self.last_timestamp=None;self.previous=None;self.previous_mask=None

    def process_frame(self,frame_index,timestamp_seconds,frame,*,detections=None,detection_source='external'):
        integer(frame_index,'frame_index')
        if isinstance(timestamp_seconds,bool) or not isinstance(timestamp_seconds,(int,float)) or not math.isfinite(timestamp_seconds) or timestamp_seconds<0:
            raise BackendError('invalid_request','timestamp_seconds must be finite and nonnegative.')
        if not isinstance(frame,np.ndarray) or frame.dtype!=np.uint8 or frame.ndim!=3 or frame.shape[2]!=3:
            raise BackendError('invalid_frame','Expected uint8 BGR image.')
        if detections is not None and not isinstance(detections,list):raise BackendError('invalid_request','detections must be a list, including [] for an observed empty frame.')
        reasons=[];quality={};first=self.last_index is None;active_before=self.tracker.active
        if frame.shape[:2]!=(self.height,self.width):reasons.append('resolution_changed')
        if first:
            if frame_index!=self.cal['reference_frame']:reasons.append('reference_frame_required')
            if frame_digest(frame)!=self.cal['reference_frame_sha256']:reasons.append('reference_frame_changed')
        elif frame_index!=self.last_index+1 or timestamp_seconds<=self.last_timestamp:
            reasons.append('nonconsecutive_frame_or_timestamp')
        if not active_before:reasons=['reinitialization_required']
        try:
            batch=DetectionBatch(detections,source=detection_source) if detections is not None else self.detector.detect(frame,frame_index,timestamp_seconds)
            if not isinstance(batch,DetectionBatch) or not isinstance(batch.detections,list):raise TypeError('Detector adapter must return DetectionBatch.')
        except Exception as exc:
            batch=DetectionBatch(status='detector_error',source='configured_detector',detail=str(exc))
        if batch.status not in {'available','detector_unavailable','detector_error'}:
            batch=DetectionBatch(status='detector_error',source='configured_detector',detail='Invalid detector status.')
        if batch.status!='available':batch.detections=[]
        boxes=[]
        for row in batch.detections:
            try:d,_=checked_detection(row,self.width,self.height);boxes.append(d.xyxy)
            except (ValueError,TypeError,OverflowError):continue
        small=cv2.resize(frame,self.working_size,interpolation=cv2.INTER_AREA)
        gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
        scaled=np.asarray(boxes).reshape(-1,4)*[self.S[0,0],self.S[1,1],self.S[0,0],self.S[1,1]]
        mask=floor_mask(small.shape,self.tracker.H,scaled)
        if reasons:self.tracker.active=False
        elif not first:
            quality=self.tracker.advance(self.previous,gray,self.previous_mask,mask)
            reasons=quality.get('reasons',[])
        Hlocal=np.linalg.inv(self.S)@self.tracker.H if self.tracker.active else None
        if Hlocal is not None and not polygon_valid(Hlocal,LOCAL[[0,2,3,1]],20)[0]:
            reasons=['invalid_accumulated_transform'];self.tracker.active=False;Hlocal=None
        Hinverse=np.linalg.inv(Hlocal) if Hlocal is not None else None
        self.last_index=frame_index;self.last_timestamp=float(timestamp_seconds);self.previous=gray
        self.previous_mask=floor_mask(small.shape,self.tracker.H,scaled)
        status=('initialized' if first else 'accepted') if self.tracker.active else ('rejected' if active_before else 'reinitialization_required')
        warnings=[] if batch.status=='available' else ['Player exclusion unavailable; only floor support and tracking consistency checks are active.']
        return dict(schema_version=VERSION,frame_index=frame_index,timestamp_seconds=float(timestamp_seconds),
            calibration_id=self.cal['calibration_id'],coordinate_system=deepcopy(COORDINATES),
            registration=dict(status=status,valid=self.tracker.active,reinitialization_required=not self.tracker.active,
                H_image_to_local=None if Hinverse is None else Hinverse.tolist(),
                H_local_to_image=None if Hlocal is None else Hlocal.tolist(),
                paint_corners=None if Hlocal is None else project(LOCAL,Hlocal).tolist(),
                reasons=reasons,quality=quality,warnings=warnings,orientation=deepcopy(self.cal['orientation'])),
            detection=dict(status=batch.status,source=batch.source,detail=batch.detail,player_exclusion_available=batch.status=='available'),
            players=[map_player(row,self.width,self.height,Hinverse,batch.source) for row in batch.detections])
