"""Evaluated online proposal lifecycle; no training and no geometric outcome rule.

Two independent streams consume the SAME detector results. The optional secondary
stream restricts ball association to a broad basket-relative region. Primary
events always retain their original inputs and classifier decision.
"""
from collections import deque
import copy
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


class ProposalStream:
    def __init__(self,config,width,secondary=False,wide=False):
        cfg=copy.deepcopy(config)
        self.secondary=secondary
        self.ball=make_tracker(width,1.,.2)(**dict(cfg['tracker'],max_speed=cfg['tracker']['max_speed']*width/3840))
        self.hoop=HoopTracker(**cfg['hoop'])
        if wide:cfg['shot']['approach_padding']=2.5
        geometry=ShotConfig(**cfg['shot'])
        self.attempts=AttemptDetector(geometry,AttemptConfig(**cfg['attempt']))
        self.attempts.geometry=RimTopAnalyzer(geometry)
        self.history=deque();self.pending=deque()

    def update(self,tick,detections):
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
                 lifecycle=True,secondary=False,wide=False,guard=False):
        self.primary=ProposalStream(config,width)
        self.secondary=ProposalStream(config,width,True,wide) if secondary else None
        self.score=score;self.sampler=sampler;self.seconds_after=seconds_after
        self.lifecycle=lifecycle;self.guard=guard;self.events=[];self.suppressed=[];self.rescue_buffer=[]
        self.last_tick=-1;self.closed=False;self.counter=0

    def _candidate(self,stream,a,b,hoop,terminal=False,requested_end=None):
        xy,positions=stream.extract(a,b,hoop)
        frames,anchor,_=self.sampler.sample_basket_window(xy,a,b,hoop,30,.75,self.seconds_after)
        details=self.score(xy,a,b,hoop)
        self.counter+=1
        enough_tail=anchor>=0 and b-anchor>=round(self.seconds_after*30)
        if terminal and not enough_tail:
            details=dict(details)
            details['predictions']={name:dict(item,predicted='unknown',reason='incomplete_recording_end')
                                    for name,item in details['predictions'].items()}
        return dict(event_id=self.counter,start_tick=a,end_tick=b,requested_end_tick=requested_end or b,
                    anchor_tick=int(anchor),hoop=list(map(float,hoop)),positions=positions,
                    source='secondary' if stream.secondary else 'primary',
                    terminal=terminal,ending_complete=bool(enough_tail),ready_tick=self.last_tick,
                    emitted_tick=self.last_tick,**details)

    def _accept(self,event):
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

    def _drain(self,stream):
        while stream.pending and stream.pending[0][1]<=self.last_tick:
            a,b,h=stream.pending.popleft()
            candidate=self._candidate(stream,a,b,h)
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
                    candidate=self._candidate(stream,a,self.last_tick,h,terminal=True,requested_end=requested_b)
                    if stream.secondary:self.rescue_buffer.append(candidate)
                    else:self._accept(candidate)
            for event in self.rescue_buffer:self._accept(event)
            self.rescue_buffer=[]
        self.closed=True
        return self.events
