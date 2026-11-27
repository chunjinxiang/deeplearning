"""Optional live adapter over the unchanged court teammate's guarded backend.

Off by default. Calibration belongs to the current submitted image/session.
Processed-frame indices are consecutive; source timestamps retain actual gaps.
"""
from collections import deque
from copy import deepcopy
import uuid
import numpy as np
from .pose import overlap

# Live frames reach the court tracker at whatever rate the device processes them: ~10 fps on a laptop GPU,
# ~2 fps on the free cloud CPU. The floor tracker validates every step itself (forward-backward optical flow +
# RANSAC on the paint), so the adapter only refuses gaps long enough to suggest the feed stalled or the camera moved.
MAX_FRAME_GAP=1.0
# Shot-location timing policy, written for 30 fps (recorded integration). It widens only when frames are sparser,
# so 10-30 fps behaviour is unchanged and 2-5 fps streams can still form the 3-observation stable block.
BASE_GAP,BASE_LOOKBACK,BASE_BLOCK=.2,.5,.22
# Ankle keypoints vs the player-box bottom centre, as fractions of box height. Replaces one 0.10 distance that
# counted the ankle's normal height above the sole as error and failed side-on shooters with planted feet.
ANKLE_SIDEWAYS,ANKLE_ABOVE,ANKLE_BELOW=.12,.15,.03
# The court tracker (courtvision/backend/temporal.py, pinned) suppresses a position after an abrupt foot-point change until
# the feet come back down to that floor level. A player who then walks elsewhere never does, so it can stay suppressed for
# many seconds. A suspicion older than this is no longer a jump; such frames may join the stable block on their own raw
# floor position, and every other ground-contact check below still applies.
STALE_SUSPICION=1.0


def suppression_age(rows,index,sid,track):
    """Seconds the same shooter's position has been continuously suppressed up to rows[index] (0 if it is not)."""
    end=rows[index]['time'];start=end
    for row in reversed(rows[:index+1]):
        p=selected_player(row) if row['selection']==sid else None
        if p is None or p['association']['id']!=track or p.get('position_estimate',{}).get('status')!='suppressed':break
        start=row['time']
    return end-start


def usable_position(rows,row,p,sid,track):
    """The frame's floor position for the stable block: the tracker's estimate, or the raw mapping under a stale suspicion."""
    estimate=p.get('position_estimate',{})
    if estimate.get('status')=='estimated':return estimate.get('court_xy')
    if estimate.get('status')=='suppressed' and suppression_age(rows,rows.index(row),sid,track)>=STALE_SUSPICION:return p.get('court_xy')
    return None


def frame_interval(rows,at):
    """Median spacing of the processed frames in the 3 s before release (at least 1/30 s)."""
    times=[r['time'] for r in rows if at-3<=r['time']<=at+1e-6]
    return max(float(np.median(np.diff(times))),1/30) if len(times)>2 else 1/30


def outline(H,steps=4):
    """Image polylines of the calibrated paint (edges plus quarter lines), so the user can check the fit."""
    from courtvision.court_registration_v2.video_tracking import project
    H=np.asarray(H,np.float64);lines=[]
    for k in range(steps+1):
        f=k/steps
        lines.append(project([[f,v/20] for v in range(21)],H).round(1).tolist())   # side lines run baseline -> free-throw
        lines.append(project([[u/20,f] for u in range(21)],H).round(1).tolist())   # baseline (f=0) ... free-throw line (f=1)
    return lines


def selected_player(row):
    box=row.get('box');players=row.get('result',{}).get('players',[])
    if box is None:return None
    ranked=sorted([(overlap(box,p['xyxy']),i) for i,p in enumerate(players) if p.get('xyxy')],reverse=True)
    if not ranked or ranked[0][0]<.5 or (len(ranked)>1 and ranked[0][0]-ranked[1][0]<.15):return None
    p=players[ranked[0][1]]
    return p if p.get('association',{}).get('reliable') else None


def locate_shot(history,association):
    no=lambda reason:dict(status='unmapped',xy=None,reason=reason)
    if association.get('status')!='associated_estimate':return no('Shooter release is not reliably matched.')
    at=association['release_seconds'];sid=association['selection_id']
    rows=list(history);release=next((r for r in rows if abs(r['time']-at)<1e-6),None)
    if release is None or not release['result']['registration']['valid']:return no('No valid court calibration at release.')
    cal=release['result']['calibration_id']
    # A gap is judged against this stream's own frame spacing, never less strictly than at 30 fps.
    dt=frame_interval(rows,at);gap,lookback,window=max(BASE_GAP,1.5*dt),max(BASE_LOOKBACK,2*dt+.05),max(BASE_BLOCK,2*dt+.02)
    person=selected_player(release)
    if person is None:
        # The court tracker can mark the shooter's identity unreliable for a frame or two (for example right after one person
        # was boxed twice). Then anchor on the latest earlier frame within the gap limit that shows the same selected shooter
        # under the same valid calibration; anything else is still withheld.
        for row in reversed([r for r in rows if at-gap-1e-6<=r['time']<at]):
            if (row['selection']==sid and row['result']['calibration_id']==cal and row['result']['registration']['valid']
                    and selected_player(row) is not None):
                person=selected_player(row);break
    if person is None:return no('Court identity is ambiguous at release.')
    track=person['association']['id']
    # Walk backwards without jumping across identity, calibration or observation gaps.
    continuous=[];last=at
    for row in reversed([r for r in rows if at-lookback<=r['time']<=at+1e-6]):
        if (last-row['time']>gap+1e-6 or row['result']['calibration_id']!=cal or
            not row['result']['registration']['valid']):break
        p=selected_player(row)
        # A frame where the shooter is momentarily unselected or boxed twice is a missing observation, not a new
        # person: skip it, and let the time-gap rule above decide whether the observations are still continuous.
        if row['selection'] is None or p is None:continue
        if row['selection']!=sid or p['association']['id']!=track:break
        continuous.append((row,p));last=row['time']
    continuous.reverse()
    # Same conservative stable-block policy as recorded integration, in seconds.
    # Require visible ankles as extra live evidence; no recovery from suppressed contacts.
    for end in range(len(continuous)-1,1,-1):
        finish=continuous[end][0]['time'];block=[v for v in continuous[:end+1] if finish-window<=v[0]['time']<=finish]
        if len(block)<3 or finish-block[0][0]['time']<.17-1e-6:continue
        values=[usable_position(rows,row,p,sid,track) for row,p in block]
        if any(v is None for v in values) or any(p.get('court_xy') is None for _,p in block):continue
        heights=np.array([p['xyxy'][3]-p['xyxy'][1] for _,p in block]);foot=np.array([p['footpoint'] for _,p in block]);xy=np.array([p['court_xy'] for _,p in block])
        raw=[row.get('raw') for row,_ in block]
        if any(x is None for x in raw):continue
        ankles=np.array(raw)[:,[15,16],:]
        if not np.isfinite(ankles).all() or np.min(ankles[:,:,2])<.5:continue
        # The box bottom must sit at the visible feet. Ankles are naturally above the sole (up to ~15% of height
        # with the box margin) and, side-on, behind the toes; a box cut off above the feet puts them below it.
        offset=(ankles[:,:,:2].mean(1)-foot)/heights[:,None]
        if np.any(np.abs(offset[:,0])>ANKLE_SIDEWAYS) or np.any(offset[:,1]<-ANKLE_ABOVE) or np.any(offset[:,1]>ANKLE_BELOW):continue
        height=float(np.median(heights))
        if np.linalg.norm(np.ptp(foot,axis=0))/height>.04 or np.linalg.norm(np.ptp(xy,axis=0))>.05:continue
        if np.linalg.norm(np.ptp(ankles[:,:,:2],axis=0),axis=1).max()/height>.04:continue
        chosen,p=block[len(block)//2];value=values[len(block)//2]
        if value is None or not np.isfinite(value).all():continue
        return dict(status='estimated',xy=deepcopy(value),reason='Stable observed ground-contact estimate near release.',
            position_seconds=chosen['time'],release_seconds=at,selection_id=sid,track_id=track,
            calibration_id=cal,support_seconds=[block[0][0]['time'],finish],
            extrapolated=p['mapping_status']=='mapped_extrapolated',measured_floor_contact=False)
    return no('No stable, visible ground-contact block near release; location withheld.')


class LiveCourt:
    def __init__(self,enabled=False):
        self.enabled=enabled;self.processor=None;self.temporal=None;self.history=deque();self.cache={}
        self.image=None;self.frame_id=None;self.time=None;self.detections=[];self.result=None
        self.pending=None;self.error=None;self.sequence=0;self.last_time=None

    def record(self,image,seconds,pose,detections):
        if not self.enabled:return
        self.image=image.copy();self.frame_id=pose.frame_id;self.time=seconds
        self.detections=[dict(xyxy=list(d.xyxy),confidence=float(d.confidence)) for d in detections if d.label=='player']
        self.pending=None
        if self.processor is None:return
        # One explicit calibration pause may be long. The first resumed image
        # must still pass unchanged floor tracking; later gaps latch invalidity.
        if self.sequence>0 and self.last_time is not None and not 0<seconds-self.last_time<=MAX_FRAME_GAP+1e-6:
            self.processor.tracker.active=False;self.error='Frame gap: recalibrate before mapping new shots.'
        self.sequence+=1
        try:
            result=self.processor.process_frame(self.sequence,seconds,image,detections=self.detections,detection_source='live_frozen_yolo')
            result=self.temporal.update(result,image);self.result=result;self.last_time=seconds
            self.history.append(dict(time=seconds,selection=pose.selection_id if pose.selected is not None else None,
                raw=deepcopy(pose.raw_keypoints),box=deepcopy(pose.selected),result=result))
            while self.history and self.history[0]['time']<seconds-30:self.history.popleft()
        except Exception as exc:
            self.processor.tracker.active=False;self.error='Court tracking unavailable; recalibrate. '+str(exc)

    def preview(self,frame_id,points):
        if not self.enabled or self.image is None:raise ValueError('Enable court mapping and start the feed first.')
        if type(frame_id)!=int or frame_id!=self.frame_id:raise ValueError('Calibration image changed. Pause and mark the current image.')
        if not isinstance(points,list) or len(points)!=4:raise ValueError('Mark all four visible paint corners.')
        if any(not isinstance(p,list) or len(p)!=2 or any(type(v) not in (int,float) or not np.isfinite(v) for v in p) for p in points):raise ValueError('Invalid corner pixels.')
        h,w=self.image.shape[:2]
        if any(not 0<=x<w or not 0<=y<h for x,y in points):raise ValueError('Corners must be inside the image.')
        from courtvision.uploads.settings import check_corners
        fit=check_corners(points,dict(width=w,height=h))   # same A-B-C-D rules and messages as the upload page
        self.pending=dict(id=uuid.uuid4().hex,frame_id=frame_id,fit=fit)
        return dict(preview_id=self.pending['id'],points=points,outline=outline(fit['fit']['H_court_to_image']),
                    status='Check the dashed grid sits on the painted key, then confirm. A-D is the basket baseline; B-C is the free-throw line.')

    def confirm(self,preview_id,confirmed):
        from courtvision.backend.processor import FrameProcessor,frame_digest
        from courtvision.backend.temporal import TemporalPositions
        if confirmed is not True or not self.pending or preview_id!=self.pending['id'] or self.frame_id!=self.pending['frame_id']:
            raise ValueError('Confirm the current paused calibration preview first.')
        cal=dict(self.pending['fit'],confirmed=True,calibration_id='live_'+uuid.uuid4().hex,
            source=dict(width=self.image.shape[1],height=self.image.shape[0]),reference_frame=0,reference_frame_sha256=frame_digest(self.image))
        self.processor=FrameProcessor(cal);self.temporal=TemporalPositions();self.sequence=0;self.last_time=self.time
        self.result=self.temporal.update(self.processor.process_frame(0,self.time,self.image,detections=self.detections,detection_source='live_frozen_yolo'),self.image)
        self.pending=None;self.error=None
        # Previous event records remain immutable; this calibration applies forward only.
        return self.snapshot([],[])

    def snapshot(self,events,associations,closed=False):
        if not self.enabled:return dict(enabled=False,status='Court mapping off — room demo ready.',events=[],mapped=0,total=len(events))
        by_id={e['event_id']:e for e in associations};items=[]
        for e in events:
            key=(e['id'],e['start_seconds'],e['end_seconds'])
            if key not in self.cache:self.cache[key]=locate_shot(self.history,by_id.get(e['id'],{}))
            items.append(dict(self.cache[key],event_id=e['id'],predicted=e['predicted']))
        reg=self.result['registration'] if self.result else {}
        valid=bool(reg.get('valid')) and not self.error
        status=self.error or ('Tracking calibrated paint.' if valid else 'Calibrate the four visible paint corners.' if self.processor is None else 'Court tracking lost; recalibrate. New locations stay unavailable.')
        return dict(enabled=True,status=status,valid=valid,frame_id=self.frame_id,events=items,mapped=sum(x['xy'] is not None for x in items),total=len(events),closed=closed,
            corners=reg.get('paint_corners') if valid else None,calibration_id=self.result.get('calibration_id') if self.result else None,
            coordinate_system='local_paint_unit_v1',metric=False)
