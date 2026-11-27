"""Evaluated online proposal lifecycle; no training and no geometric outcome rule.

Two independent streams consume the SAME detector results. The optional secondary
stream restricts ball association to a broad basket-relative region. Already-complete
candidates retain their original inputs and classifier decision.
"""
from collections import deque
import copy
import math
from courtvision.room_tracking import has_flight_evidence, recovery_head_detections
import numpy as np
from courtvision.core import HoopTracker, ShotConfig
from courtvision.pipeline import AttemptConfig, AttemptDetector
from courtvision.practice_candidate import make_tracker
from courtvision.scoring import RimTopAnalyzer


def duplicate_evidence(a,b):
    """Same basket interaction and shared actual measurements, never outcome scores."""
    if a['anchor_tick']<0 or b['anchor_tick']<0 or abs(a['anchor_tick']-b['anchor_tick'])>15:
        return False
    h=a['hoop'];w=h[2]-h[0]
    if np.linalg.norm(np.array(h[:2])-np.array(b['hoop'][:2]))>w:
        return False
    left={int(t):np.array([x,y]) for t,x,y in a['positions']}
    right={int(t):np.array([x,y]) for t,x,y in b['positions']}
    if not left or not right:return False
    shared=sum(np.linalg.norm(left[t]-right[t])<=.25*w for t in left.keys() & right.keys())
    return shared>=6 and shared/min(len(left),len(right))>=.5


class HiddenCrossingRimTop(RimTopAnalyzer):
    """RimTopAnalyzer that also ends an attempt whose rim crossing was hidden.

    When the ball drops through the net it is often not detected for a few frames. If that gap spans the rim line,
    no crossing can be built, so the attempt stayed open until its 3 s timeout plus cooldown and a quick follow-up
    shot was ignored. Here, once the ball has been lost across the rim line and is then seen clearly below the rim
    (the same ``below_margin`` the crossing rule uses), the attempt closes as "unknown". Only the geometric
    bookkeeping changes: the shot was already proposed, and its made/missed result still comes from the frozen
    model. Attempts whose crossing is observed behave exactly as before.
    """
    def update(self,point,hoop):
        a=self.active
        if a is not None and self.previous is not None and point.frame-self.previous.frame>self.config.max_gap+1:
            a['crossing_hidden']=True
        result=super().update(point,hoop)
        if result is None and self.active is a and a is not None and a.get('crossing_hidden') and a['cross_x'] is None:
            x1,y1,x2,_=a['hoop']
            if not point.interpolated and point.y>=y1+self.config.below_margin*(x2-x1):
                return self._finish(point.frame,'unknown','crossing_hidden')
        return result


class ProposalStream:
    def __init__(self,config,width,secondary=False,wide=False,room_recovery=False):
        cfg=copy.deepcopy(config)
        self.secondary=secondary
        self.room_recovery=room_recovery
        self.base_speed=cfg["tracker"]["max_speed"]*width/3840
        self.ball=make_tracker(width,1.,.2)(**dict(cfg['tracker'],max_speed=cfg['tracker']['max_speed']*width/3840))
        self.hoop=HoopTracker(**cfg['hoop'])
        if wide:cfg['shot']['approach_padding']=2.5
        geometry=ShotConfig(**cfg['shot'])
        self.attempts=AttemptDetector(geometry,AttemptConfig(**cfg['attempt']))
        self.attempts.geometry=HiddenCrossingRimTop(geometry)
        self.history=deque();self.pending=deque()

    def update(self,tick,detections):
        if self.secondary and self.room_recovery:
            # Use the selected basket's current detection, or its last box.
            # The primary association and all learned weights remain unchanged.
            hoops=[d for d in detections if d.label=='hoop'];h=self.hoop.box
            if hoops:
                chosen=max(hoops,key=lambda d:d.confidence) if h is None else min(
                    hoops,key=lambda d:math.dist(d.center,((h[0]+h[2])/2,(h[1]+h[3])/2)))
                h=chosen.xyxy
            if h is not None:
                detections = recovery_head_detections(detections, h)
                w=h[2]-h[0];cx=(h[0]+h[2])/2
                detections=[d for d in detections if d.label!='ball' or abs(d.center[0]-cx)<=3*w]
                # Close-up miniature balls can move faster in pixels than court balls.
                self.ball.max_speed=max(self.base_speed,.5*w)
        hoop=self.hoop.update(tick,detections)
        if self.secondary:
            if hoop is None:filtered=[d for d in detections if d.label!='ball']
            else:
                x1,y1,x2,y2=hoop;w=x2-x1;cx=(x1+x2)/2
                filtered=[d for d in detections if d.label!='ball' or
                          (abs(d.center[0]-cx)<=6*w and -6*w<=d.center[1]-y1<=6*w)]
        else:filtered=detections
        for point in self.ball.update(tick,filtered):
            if point.interpolated:continue
            self.history.append((point.frame,point.x,point.y))
            self.attempts.update(point,hoop)
            if self.attempts.window is not None and self.attempts.geometry.active is not None:
                active=self.attempts.geometry.active
                if not active.get('live_queued'):
                    start=self.attempts.window['start_frame']
                    self.pending.append((max(0,start-15),start+90,active['hoop']))
                    active['live_queued']=True
        self.attempts.tick(tick,hoop is not None)

    def extract(self,a,b,hoop):
        xy=np.full((b-a+1,2),np.nan)
        positions=[]
        for t,x,y in self.history:
            if a<=t<=b:xy[t-a]=[x,y];positions.append([int(t),float(x),float(y)])
        return xy,positions


class RecoverySession:
    """Keep primary events; deduplicate by evidence and add delayed rescue events.

    finish() is idempotent. It only consumes already recorded measurements. A
    terminal candidate lacking the full trained post-anchor duration is closed as
    incomplete/unknown, not guessed. Rescue events wait 3 seconds to let primary
    proposals finish first; this latency is reported explicitly.
    """
    def __init__(self,config,width,score,sampler,seconds_after=1.25,
                 lifecycle=True,secondary=False,wide=False,guard=False,room_recovery=False,room_score=None):
        if type(room_recovery) is not bool:raise ValueError('Invalid room recovery option.')
        self.room_recovery=room_recovery;self.rejected=[]
        self.room_score=room_score if room_recovery else None
        self.primary=ProposalStream(config,width)
        self.secondary=ProposalStream(config,width,True,wide,room_recovery) if secondary else None
        self.score=score;self.sampler=sampler;self.seconds_after=seconds_after
        self.lifecycle=lifecycle;self.guard=guard;self.events=[];self.suppressed=[];self.rescue_buffer=[]
        self.last_tick=-1;self.closed=False;self.counter=0

    def _candidate(self,stream,a,b,hoop,terminal=False,requested_end=None):
        xy,positions=stream.extract(a,b,hoop)
        frames,anchor,_=self.sampler.sample_basket_window(xy,a,b,hoop,30,.75,self.seconds_after)
        if self.room_score is None:
            details=self.score(xy,a,b,hoop)
        else:
            points=self.secondary.history if self.secondary is not None else ()
            details=self.room_score(xy,a,b,hoop,anchor,points)
        self.counter+=1
        enough_tail=anchor>=0 and b-anchor>=round(self.seconds_after*30)
        if not enough_tail:
            details=dict(details)
            details['predictions']={name:dict(item,predicted='unknown',reason='incomplete_recording_end' if terminal else 'insufficient_ending_context')
                                    for name,item in details['predictions'].items()}
        return dict(event_id=self.counter,start_tick=a,end_tick=b,requested_end_tick=requested_end or b,
                    anchor_tick=int(anchor),hoop=list(map(float,hoop)),positions=positions,
                    source='secondary' if stream.secondary else 'primary',
                    terminal=terminal,ending_complete=bool(enough_tail),ready_tick=self.last_tick,
                    emitted_tick=self.last_tick,**details)

    def _accept(self,event):
        # Never hide an unfinished shot at Stop: preserve its existing unknown result.
        if self.room_recovery and not event['terminal'] and not has_flight_evidence(event):
            self.rejected.append(dict(event_id=event['event_id'],anchor_tick=event['anchor_tick'],
                source=event['source'],reason='no_coherent_flight'))
            return
        # A secondary track is a proposal backstop, not a replacement for an
        # existing primary shot. Substantial window overlap means it is not novel.
        if self.guard:
            for previous in list(self.events):
                if previous['source']==event['source']:continue
                h=event['hoop'];w=h[2]-h[0]
                if np.linalg.norm(np.array(h[:2])-np.array(previous['hoop'][:2]))>w:continue
                overlap=min(event['end_tick'],previous['end_tick'])-max(event['start_tick'],previous['start_tick'])+1
                smaller=min(event['end_tick']-event['start_tick']+1,previous['end_tick']-previous['start_tick']+1)
                if overlap/smaller<.5:continue
                if event['source']=='secondary':
                    self.suppressed.append(dict(event_id=event['event_id'],duplicate_of=previous['event_id'],
                        source='secondary',anchor_tick=event['anchor_tick'],reason='overlaps_primary_window'))
                    return
                self.events.remove(previous)
                self.suppressed.append(dict(event_id=previous['event_id'],duplicate_of=event['event_id'],
                    source='secondary',anchor_tick=previous['anchor_tick'],reason='later_primary_window_preferred'))
        existing=next((e for e in self.events if duplicate_evidence(e,event)),None) if self.lifecycle else None
        if existing is not None:
            if event['source']=='primary' and existing['source']=='secondary':
                self.events.remove(existing)
                self.suppressed.append(dict(event_id=existing['event_id'],duplicate_of=event['event_id'],
                    source='secondary',anchor_tick=existing['anchor_tick'],reason='later_primary_preferred'))
                event['emitted_tick']=self.last_tick
                self.events.append(event)
                return
            self.suppressed.append(dict(event_id=event['event_id'],duplicate_of=existing['event_id'],
                source=event['source'],anchor_tick=event['anchor_tick'],reason='shared_measured_interaction'))
            return
        event['emitted_tick']=self.last_tick
        self.events.append(event)

    def _completion_end(self,stream,a,requested_b,hoop,terminal=False):
        """Keep complete inputs exact; wait only for missing real ending context.

        A candidate may extend by at most one post-anchor duration. Recompute the
        outcome-independent anchor after extension; never pad or advance time.
        None means still pending. The bounded cap prevents following a new shot
        or keeping a no-track candidate alive indefinitely.
        """
        tail=round(self.seconds_after*30)
        end=min(requested_b,self.last_tick)
        limit=requested_b+tail
        while True:
            xy,_=stream.extract(a,end,hoop)
            _,anchor,_=self.sampler.sample_basket_window(xy,a,end,hoop,30,.75,self.seconds_after)
            if anchor>=0 and end-anchor>=tail:return end
            if end>=limit:return end
            if terminal and end>=self.last_tick:return end
            wanted=min(limit,anchor+tail if anchor>=0 else limit)
            if wanted>self.last_tick:
                if not terminal:return None
                wanted=self.last_tick
            if wanted<=end:return end
            end=wanted

    def _drain(self,stream):
        # An unresolved first candidate must not block another ready candidate.
        for _ in range(len(stream.pending)):
            a,requested_b,h=stream.pending.popleft()
            if requested_b>self.last_tick:
                stream.pending.append((a,requested_b,h));continue
            end=self._completion_end(stream,a,requested_b,h)
            if end is None:
                stream.pending.append((a,requested_b,h));continue
            candidate=self._candidate(stream,a,end,h,requested_end=requested_b)
            if stream.secondary:self.rescue_buffer.append(candidate)
            else:self._accept(candidate)

    def update(self,tick,detections):
        if self.closed:raise RuntimeError('A finished recording requires a new session.')
        if tick<=self.last_tick:raise ValueError('Ticks must increase.')
        self.last_tick=tick
        self.primary.update(tick,detections)
        if self.secondary:self.secondary.update(tick,detections)
        self._drain(self.primary)
        if self.secondary:self._drain(self.secondary)
        due=[e for e in self.rescue_buffer if e['ready_tick']+90<=tick]
        self.rescue_buffer=[e for e in self.rescue_buffer if e['ready_tick']+90>tick]
        for e in due:self._accept(e)
        for stream in [self.primary,self.secondary]:
            if stream:
                while stream.history and stream.history[0][0]<tick-180:stream.history.popleft()

    def finish(self):
        if self.closed:return self.events
        if self.lifecycle:
            for stream in [self.primary,self.secondary]:
                if stream is None:continue
                while stream.pending:
                    a,requested_b,h=stream.pending.popleft()
                    if a>self.last_tick:continue
                    end=self._completion_end(stream,a,requested_b,h,terminal=True)
                    candidate=self._candidate(stream,a,end,h,terminal=True,requested_end=requested_b)
                    if stream.secondary:self.rescue_buffer.append(candidate)
                    else:self._accept(candidate)
            for event in self.rescue_buffer:self._accept(event)
            self.rescue_buffer=[]
        self.closed=True
        return self.events
