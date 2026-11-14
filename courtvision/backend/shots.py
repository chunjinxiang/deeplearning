"""Replaceable shot provider and inference-only event contract.

Reuses existing ball tracking, guarded hoop templates, attempt/scoring and
shooter-association modules. Never reads shot labels or historical outcomes.
"""
from dataclasses import dataclass
from typing import Protocol, Callable
from collections import Counter
from copy import deepcopy
import math
import json

import cv2
import numpy as np

from .contracts import BackendError, COORDINATES

SHOT_EVENT_VERSION='1.0'
SHOT_EVENT_SCHEMA={
    '$schema':'https://json-schema.org/draft/2020-12/schema','type':'object',
    'required':['schema_version','shot_id','release_frame','release_timestamp','outcome_frame',
        'outcome_timestamp','outcome','confidence','evidence','outcome_source','shooter_track_id',
        'release_court_xy','association_status','mapping_status'],
    'properties':{
        'schema_version':{'const':SHOT_EVENT_VERSION},'shot_id':{'type':'string','minLength':1},
        'release_frame':{'type':['integer','null'],'minimum':0},
        'release_timestamp':{'type':['number','null'],'minimum':0},
        'outcome_frame':{'type':'integer','minimum':0},'outcome_timestamp':{'type':'number','minimum':0},
        'outcome':{'enum':['made','missed','unknown']},
        'confidence':{'type':['number','null'],'minimum':0,'maximum':1},
        'evidence':{'type':'object'},'outcome_source':{'type':'string','minLength':1},
        'shooter_track_id':{'type':['string','null']},
        'release_court_xy':{'anyOf':[{'type':'null'},{'type':'array','items':{'type':'number'},'minItems':2,'maxItems':2}]},
        'association_status':{'enum':['associated_estimate','unassociated']},
        'mapping_status':{'enum':['mapped','mapped_extrapolated','unavailable']}}}


@dataclass(frozen=True)
class ShotContext:
    video: object
    start_frame: int
    end_frame: int
    get_result: Callable
    person_detector: object = None
    hoop_reference: dict | None = None
    session_id: str | None = None
    run_id: str | None = None
    data_kind: str = 'model_predictions'


class ShotOutcomeProvider(Protocol):
    """Return {events: [...], diagnostics: {...}} for this exact source/range.

    The provider owns evidence/outcomes. IDs and release mapping must reference
    reliable saved observations. Return an empty list when no attempt is seen.
    Shot Event 1.1 accepts minimal outcome/time evidence; the shared service
    normalizes it. Existing 1.0 baseline events retain their explicit abstentions.
    """
    def analyze(self, context: ShotContext) -> dict: ...


def validate_events(events, context):
    """Validate teammate output and verify release identity/location against results."""
    import jsonschema
    if not isinstance(events,list):raise BackendError('invalid_shot_events','Provider events must be a list.')
    ids=set()
    for e in events:
        try:json.dumps(e,allow_nan=False)
        except (ValueError,TypeError) as exc:raise BackendError('invalid_shot_events','Event values must be finite JSON.') from exc
        try:jsonschema.validate(e,SHOT_EVENT_SCHEMA)
        except jsonschema.ValidationError as exc:raise BackendError('invalid_shot_events',exc.message) from exc
        if e['shot_id'] in ids:raise BackendError('invalid_shot_events','Duplicate shot ID.')
        ids.add(e['shot_id'])
        for key,timekey in [('outcome_frame','outcome_timestamp'),('release_frame','release_timestamp')]:
            f=e[key];stamp=e[timekey]
            if f is None:
                if stamp is not None:raise BackendError('invalid_shot_events','Missing frame requires a null timestamp.')
            elif not (context.start_frame<=f<=e['outcome_frame']<=context.end_frame and
                      stamp is not None and math.isfinite(stamp) and abs(stamp-f/context.video.fps)<1e-6):
                raise BackendError('invalid_shot_events','Event frame/timestamp outside this run.')
        pid=e['shooter_track_id'];xy=e['release_court_xy']
        if pid is None:
            if e['association_status']!='unassociated' or xy is not None:
                raise BackendError('invalid_shot_events','Unassociated events cannot claim a release location.')
        else:
            if e['release_frame'] is None or e['association_status']!='associated_estimate':
                raise BackendError('invalid_shot_events','Shooter requires an observed release frame.')
            r=context.get_result(e['release_frame'])
            p=next((p for p in r['players'] if p.get('association',{}).get('id')==pid
                and p['association']['reliable']),None)
            if p is None:raise BackendError('invalid_shot_events','Shooter ID is not reliable at release.')
            if xy is not None:
                estimate=p.get('position_estimate',{})
                if (not r['registration']['valid'] or p['court_xy'] is None or
                        estimate.get('court_xy') is None or not np.allclose(xy,estimate['court_xy'],atol=1e-10,rtol=0)
                        or e['mapping_status']!=p['mapping_status']):
                    raise BackendError('invalid_shot_events','Release position must use the accepted release-frame estimate.')
        if (xy is None)!=(e['mapping_status']=='unavailable'):
            raise BackendError('invalid_shot_events','Null release location requires unavailable mapping.')
    return events


class LocalBallDetector:
    """Separate opt-in sports-ball pass using the existing frozen local model.

    Person predictor/options/outputs are never modified. Native pixels, .25
    confidence, 1280 model input; crop recovery reuses the existing helper.
    """
    def __init__(self, detector):
        from ultralytics.models.yolo.detect.predict import DetectionPredictor
        self.detector=detector
        names=detector.model.names
        ids=[i for i,n in (names.items() if isinstance(names,dict) else enumerate(names)) if n=='sports ball']
        if not ids:raise BackendError('shot_detector_unavailable','Local model has no sports-ball class.')
        self.predictor=DetectionPredictor(overrides=dict(imgsz=1280,conf=.25,classes=ids,device='cpu',save=False,verbose=False))

    def predict(self, frame):
        import torch
        from courtvision.core import Detection
        with self.detector.lock,torch.inference_mode():r=self.predictor(source=frame,model=self.detector.model,stream=False)[0]
        if r.boxes is None:return []
        return [Detection('ball',float(c),tuple(map(float,b))) for b,c in
                zip(r.boxes.xyxy.cpu().numpy(),r.boxes.conf.cpu().numpy())]

    def predict_crop(self,image,box,**kwargs):
        from courtvision.core import Detection
        x1,y1,x2,y2=box
        return [Detection('ball',d.confidence,tuple(np.array(d.xyxy)+[x1,y1,x1,y1]))
                for d in self.predict(image[y1:y2,x1:x2])]


def associated_event(shot, observations, context, *, source='local_trajectory_baseline_v1'):
    from courtvision.shot_chart import associate_shooter
    association=associate_shooter(shot,observations)
    release=association['estimated_release_frame'];pid=association['shooter_id']
    xy=None;mapping='unavailable'
    if release is not None and pid is not None:
        row=context.get_result(release)
        person=next((p for p in row['players'] if p.get('association',{}).get('id')==pid
                     and p['association']['reliable']),None)
        if person is None:pid=None;release=None
        elif (association['ground_contact_reason']=='stable_observed_pre_departure_feet'
                and row['registration']['valid'] and person['court_xy'] is not None
                and person.get('position_estimate',{}).get('court_xy') is not None):
            xy=person['position_estimate']['court_xy'];mapping=person['mapping_status']
    outcome={'miss':'missed','made':'made','unknown':'unknown'}[shot['outcome']]
    ambiguous=[r['frame'] for r in observations if shot['start_frame']<=r['frame']<=shot['end_frame']
               and len(r.get('release_ball_candidates',[]))>1]
    if shot['used_interpolation'] or ambiguous:outcome='unknown'
    return dict(schema_version=SHOT_EVENT_VERSION,shot_id='shot_'+shot['shot_id'],
        release_frame=release,release_timestamp=None if release is None else release/context.video.fps,
        outcome_frame=shot['end_frame'],outcome_timestamp=shot['end_frame']/context.video.fps,
        outcome=outcome,confidence=None,outcome_source=source,
        shooter_track_id=pid,release_court_xy=xy,
        association_status='associated_estimate' if pid is not None else 'unassociated',mapping_status=mapping,
        coordinate_system=deepcopy(COORDINATES),evidence=dict(attempt=shot,shooter_association=association,
            ambiguous_ball_frames=ambiguous,calibrated_probability=False,
            warning='Image-space trajectory baseline, not proof of a 3D basket. No observed attempt means no event.'))


class LocalShotBaseline:
    def analyze(self, context):
        from courtvision.core import BallTracker, ShotConfig, Detection
        from courtvision.pipeline import AttemptDetector
        from courtvision.scoring import ReboundReviewAnalyzer
        from courtvision.basic_detector import track_hoops, BallCropRecovery
        if context.hoop_reference is None:
            return dict(events=[],diagnostics=dict(status='unavailable',reason='Select and confirm a rim; the local COCO model has no hoop class.',outcome_coverage='unknown'))
        if not hasattr(context.person_detector,'model'):
            return dict(events=[],diagnostics=dict(status='unavailable',reason='Local sports-ball model unavailable.',outcome_coverage='unknown'))
        ref=context.hoop_reference
        if ref.get('start_frame')!=context.start_frame or ref.get('end_frame')!=context.end_frame:
            raise BackendError('invalid_hoop_reference','Hoop reference must cover exactly this processed segment.')
        try:hoops=track_hoops(context.video,[ref],context.end_frame+1,progress=lambda _:None)
        except (KeyError,ValueError,TypeError) as exc:
            raise BackendError('invalid_hoop_reference',str(exc)) from exc
        detector=LocalBallDetector(context.person_detector);recovery=BallCropRecovery(detector)
        tracker=BallTracker(max_gap=3,max_speed=120*context.video.width/1920)
        cfg=ShotConfig(max_gap=3,lost_timeout_frames=15,timeout_frames=90)
        scorer=AttemptDetector(cfg);scorer.geometry=ReboundReviewAnalyzer(cfg)
        observations=[];diagnostics=[]
        cap=cv2.VideoCapture(str(context.video.path));cap.set(cv2.CAP_PROP_POS_FRAMES,context.start_frame)
        try:
            for f in range(context.start_frame,context.end_frame+1):
                ok,image=cap.read()
                if not ok:raise BackendError('frame_decode_failed',f'Cannot decode shot frame {f}.')
                result=context.get_result(f)
                hoop=hoops.get(f,{})
                box=hoop.get('box') if hoop.get('valid') else None
                raw=detector.predict(image)
                people=[Detection('player',p['confidence'],tuple(p['xyxy'])) for p in result['players'] if p['xyxy'] is not None]
                detections=recovery.apply(f,image,raw+people,box,tracker) if box is not None else raw+people
                balls=[d for d in detections if d.label=='ball']
                # Multiple possible balls are ambiguous evidence, not permission
                # to choose the one yielding a desired outcome.
                points=tracker.update(f,balls if len(balls)==1 else [])
                for point in points:scorer.update(point,box)
                scorer.tick(f,box is not None)
                observed=next((p for p in points if p.frame==f and not p.interpolated),None)
                players=[dict(xyxy=p['xyxy'],confidence=p['confidence'],
                    player_id=p.get('association',{}).get('id') if p.get('association',{}).get('reliable') else None,
                    identity_score=p.get('association',{}).get('score')) for p in result['players'] if p['xyxy'] is not None]
                candidates=[dict(x=d.center[0],y=d.center[1],diameter=np.mean(np.array(d.xyxy)[2:]-d.xyxy[:2]),
                    confidence=d.confidence,source='local_yolo_ball') for d in balls]
                observations.append(dict(frame=f,players=players,release_ball_candidates=candidates,
                    ball_x=None if observed is None else observed.x,ball_y=None if observed is None else observed.y,
                    confidence=max((d.confidence for d in balls),default=0),interpolated=False))
                diagnostics.append(dict(frame_index=f,ball_detections=[dict(xyxy=list(d.xyxy),confidence=d.confidence) for d in balls],
                    hoop=hoop,ball_observed=observed is not None))
        finally:cap.release()
        scorer.flush(context.end_frame)
        events=[associated_event(s,observations,context) for s in scorer.events]
        return dict(events=events,diagnostics=dict(status='completed',provider='local_trajectory_baseline_v1',
            counts=dict(Counter(e['outcome'] for e in events)),frames=diagnostics,
            observed_ball_frames=sum(r['ball_observed'] for r in diagnostics),
            valid_hoop_frames=sum(r['hoop'].get('valid',False) for r in diagnostics),
            note='Undetected attempts are not misses. Empty events do not establish that no shots occurred.'))
