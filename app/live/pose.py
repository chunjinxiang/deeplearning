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
    """Follows only the explicitly selected person; never picks or switches a person by itself.

    While a shooter is selected, pose runs on every frame (and once on the paused frame of a pick). Duplicate player boxes around one person
    are merged when the pose evidence says they are one person (``live_assoc.merge_duplicates``: one skeleton explains every box, and the
    shirt colour still matches). Two genuinely different people who overlap are never merged: the shooter is hidden, no skeleton is drawn,
    and the selection is dropped unless that person is re-found unambiguously by shirt colour within 1 s (``live_assoc.ShooterTracker``).
    A frame gap above 0.5 s still revokes the selection."""
    UNCLEAR='Identity unclear: two people overlap. Select the shooter again when they separate.'
    HIDDEN='Shooter hidden: looking for the same shirt colour for up to 1 s.'
    LOST='Selection lost: the shooter was out of view for over 1 s. Select the shooter again.'
    NO_POSE='Selection lost: no body pose on the shooter for over 1 s. Select the shooter again.'
    GAP='Selection lost: frames arrived too slowly (over 0.5 s apart). Select the shooter again.'
    DORMANT='Shooter out of view: will be re-selected only if exactly one person with the same shirt colour returns.'
    REFOUND='Shooter re-selected: the only person with the selected shirt colour returned to view.'
    AMBIGUOUS='Shooter not re-selected: more than one person matches the shirt colour.'

    def __init__(self,detector=None,enabled=False,error=None,reacquire=False):
        """``reacquire`` (uploaded videos): after a loss, keep the shooter's shirt colour and re-select them when they come back,
        but only when exactly one plausible person matches it for ``engine.COLOUR_FRAMES`` frames in a row (see ``_reacquire``).
        Live sessions leave it off: the person at the camera re-selects by hand."""
        self.reacquire=reacquire;self.dormant=None;self.reselections=0
        self.detector=detector;self.enabled=enabled;self.error=error
        self.frame_id=0;self.people=[];self.selected=None;self.last_time=None
        self.raw_keypoints=None;self.selection_id=0
        self.tracker=None;self.image=None;self.height=720;self.boxes=[];self.state='idle';self.merged=0;self.unclear=0
        self.person_count=None     # people in view this frame (only while a shooter is selected and pose ran), for the one-person fallback
        self.keypoints=[];self.status='Choose Select shooter to mark a person.'

    def select(self,frame_id,person):
        if not self.enabled or self.error:raise ValueError('Pose preview is not available for this session.')
        if frame_id!=self.frame_id:raise ValueError('The selection frame changed. Select a person in the latest paused image.')
        if person is None:
            self.selected=None;self.tracker=None;self.state='idle';self.keypoints=[];self.status='Selection cleared. Choose Select shooter.'
            return self.snapshot()
        self.dormant=None
        match=next((p for p in self.people if p['id']==person),None)
        if match is None:raise ValueError('That person is no longer in this frame.')
        from courtvision.pose import live_assoc
        # Pose runs once for the pick (never automatically): a pick needs a body pose, and overlapping boxes are allowed only when
        # one skeleton explains them all (duplicates around one person); two overlapping people are still refused.
        poses=[(p['box'],p['keypoints']) for p in self.detector.predict(self.image)]
        people,_,_=live_assoc.merge_duplicates(self.boxes,poses,self.height)
        chosen=next(p for p in people if match['index'] in p['boxes'])
        if any(overlap(p['box'],chosen['box'])>.2 for p in people if p is not chosen):
            raise ValueError('People overlap here. Resume until they separate, then select again.')
        if chosen['keypoints'] is None or not live_assoc.plausible_person(chosen['box'],chosen['keypoints'],self.height)[0]:
            raise ValueError(live_assoc.plain_reason('no body pose'))
        self.tracker=live_assoc.ShooterTracker()
        self.tracker.select(chosen['box'],chosen['keypoints'],self.image)
        self.selected=[float(v) for v in chosen['box']];self.keypoints=[];self.raw_keypoints=None;self.last_time=None;self.selection_id+=1
        self.state='tracking';self.status='Person selected. Waiting for the next frame.'
        return self.snapshot()

    def update(self,image,seconds,boxes):
        self.frame_id+=1;self.keypoints=[];self.raw_keypoints=None;self.merged=self.unclear=0;self.person_count=None
        self.image=image;self.height=image.shape[0] if image is not None else 720
        self.boxes=[list(b[1:]) for b in boxes if b[0]=='player' and len(b)==5 and all(math.isfinite(v) for v in b[1:])
                    and b[3]>b[1] and b[4]>b[2]]
        self.people=[{'id':i+1,'box':b,'index':i} for i,b in enumerate(self.boxes)]
        if not self.enabled or self.error:return self.snapshot()
        if self.tracker is None and self.dormant is not None:
            self._reacquire(image)
        elif self.tracker is not None:
            from courtvision.pose import live_assoc
            gap=self.last_time is not None and seconds-self.last_time>.5
            try:poses=[] if gap else [(p['box'],p['keypoints']) for p in self.detector.predict(image)]
            except Exception as error:
                # Disable only the preview. Shooting inference and Stop remain available.
                self.error='Pose preview unavailable; shooting continues. '+str(error);self.selected=None;self.keypoints=[]
                return self.snapshot()
            people,unclear,pose_only=live_assoc.merge_duplicates(self.boxes,poses,self.height,image,self.tracker.signature)
            self.merged=sum(len(p['boxes'])>1 for p in people);self.unclear=len(unclear)
            # Conservative count for the one-person fallback: every person-shaped player box (after merging one person's duplicates),
            # with or without a pose, plus every plausible skeleton no box accounts for.
            self.person_count=None if gap else sum(live_assoc.plausible_person(p['box'],None,self.height)[0] for p in people)+len(pose_only)
            # When the shooting detector misses the shooter (close to the camera, bending), a skeleton no player box accounts for may
            # stand in, but only with the tracked shirt colour: never another person in their place.
            people+=[p for p in pose_only if self.tracker.same_colour(image,p['box'],p['keypoints'])]
            # Drop court lines and lights: a box with no body pose is not a person, unless it overlaps someone (then it stays, so the
            # overlap still counts against the shooter).
            held={i for group in unclear for i in group['boxes']}
            kept=[p for p in people if set(p['boxes'])&held or live_assoc.plausible_person(p['box'],p['keypoints'],self.height,pose_checked=True)[0]]
            signature,reference=self.tracker.signature,self.tracker.reference_height   # the tracker forgets both when it gives up
            state={'state':'lost','box':None,'keypoints':None,'reason':'gap'} if gap else self.tracker.update(seconds,[(p['box'],p['keypoints']) for p in kept],image)
            self.state=state['state'];self.selected=None
            if state['box'] is None:
                self.tracker=None;self.state='lost'
                self.status=self.GAP if gap else self.NO_POSE if state.get('reason')=='pose missing' else self.LOST
                if self.reacquire and not gap and signature is not None and reference:
                    self.dormant=dict(signature=signature.copy(),height=float(reference),pending=None,streak=0)
                    self.status=self.DORMANT
            elif state['state'] not in ('tracking','re-found'):
                near=self.tracker.box is not None and any(overlap(self.tracker.box,self.boxes[i])>.2 for group in unclear for i in group['boxes'])
                self.status=self.UNCLEAR if near or state['state']=='ambiguous' else self.HIDDEN
            else:
                self.selected=[float(v) for v in state['box']]
                points=state['keypoints']
                if points is None or len(points)!=17:
                    self.status='Selected person tracked; pose is not clear in this frame.'
                else:
                    points=[[float(v) for v in p] for p in points]
                    if all(len(p)==3 and all(math.isfinite(v) for v in p) for p in points):self.raw_keypoints=points
                    self.keypoints=[([x,y,c] if all(math.isfinite(v) for v in (x,y,c)) and c>=.5 and x>0 and y>0 else None) for x,y,c in points]
                    self.status='Selected person · live skeleton' if any(self.keypoints) else 'Selected person tracked; joints are not clear.'
        self.last_time=seconds
        return self.snapshot()

    def _reacquire(self,image):
        """One frame of the dormant search. A person counts as the shooter only if they are a plausible, unoverlapped person whose torso
        colour is within ``engine.COLOUR_THRESHOLD`` of the shooter's and whose height is within ``engine.HEIGHT_RATIO`` of theirs; the
        selection resumes when exactly one person qualifies for ``engine.COLOUR_FRAMES`` frames in a row at the same place. Position
        is not used (they may come back anywhere), so the colour test and the "only one" rule carry the identity."""
        import numpy as np
        from app.pose import engine
        from courtvision.pose import extract, live_assoc
        d=self.dormant
        try:poses=[(p['box'],p['keypoints']) for p in self.detector.predict(image)]
        except Exception as error:
            self.error='Pose preview unavailable; shooting continues. '+str(error);self.dormant=None
            return
        people,_,pose_only=live_assoc.merge_duplicates(self.boxes,poses,self.height,image,d['signature'])
        people=people+pose_only
        boxes=[np.asarray(p['box'],float) for p in people]
        found=[]
        for j,p in enumerate(people):
            box,points=boxes[j],p['keypoints']
            if points is None or not live_assoc.plausible_person(box,points,self.height,pose_checked=True)[0]:continue
            if any(extract.box_iou(box[None],o[None])[0,0]>live_assoc.PAIR_IOU for i,o in enumerate(boxes) if i!=j):continue
            signature=engine.torso_signature(image,np.asarray(points,float),box)
            if signature is None or engine.colour_distance(d['signature'],signature)>engine.COLOUR_THRESHOLD:continue
            if not engine.HEIGHT_RATIO[0]<=engine.height(box)/d['height']<=engine.HEIGHT_RATIO[1]:continue
            found.append((box,points))
        if len(found)!=1:
            d['pending'],d['streak']=None,0
            self.status=self.AMBIGUOUS if found else self.DORMANT
            return
        box,points=found[0]
        same=d['pending'] is not None and extract.box_iou(d['pending'][None],box[None])[0,0]>=live_assoc.TRACK_IOU
        d['pending'],d['streak']=box,(d['streak']+1 if same else 1)
        if d['streak']<engine.COLOUR_FRAMES:return
        self.tracker=live_assoc.ShooterTracker()
        self.tracker.select(box,points,image)
        self.tracker.signature=d['signature']        # keep the colour learned before the loss, not one frame's
        self.dormant=None;self.selection_id+=1;self.reselections+=1;self.state='tracking'
        self.selected=[float(v) for v in box]
        points=[[float(v) for v in q] for q in points]
        if all(len(q)==3 and all(math.isfinite(v) for v in q) for q in points):self.raw_keypoints=points
        self.keypoints=[([x,y,c] if all(math.isfinite(v) for v in (x,y,c)) and c>=.5 and x>0 and y>0 else None) for x,y,c in points]
        self.status=self.REFOUND

    def snapshot(self,closed=False):
        return dict(enabled=self.enabled,available=self.enabled and not self.error,
                    model='Frozen YOLO11m-pose',preview_imgsz=getattr(self.detector,'imgsz',POSE_IMGSZ),frame_id=self.frame_id,selection_id=self.selection_id,
                    people=[{'id':p['id'],'box':p['box']} for p in self.people] if self.enabled and not closed else [],
                    selected_box=self.selected if not closed and not self.error else None,
                    keypoints=self.keypoints if not closed and not self.error else [],
                    tracking=self.state if not closed else 'idle',merged_duplicates=self.merged,unclear_overlaps=self.unclear,
                    status=('Session stopped. Select the shooter again after starting.' if closed else self.error or self.status)
                           if self.enabled else 'Skeleton preview is off.')
