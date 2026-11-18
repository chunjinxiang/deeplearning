"""Experimental association filters. No class labels or outcome predictions used."""
import copy,math
import numpy as np
from courtvision import live_recovery as live
from courtvision.core import BallTracker
from courtvision.practice_candidate import make_tracker

ORIGINAL_STREAM=live.ProposalStream

class StationarySuppressor:
    def __init__(self):self.tracks=[];self.rejected=0
    def filter(self,tick,ds):
        self.tracks=[r for r in self.tracks if tick-r['last']<=7]
        balls=[d for d in ds if d.label=='ball'];remaining=list(self.tracks);new=[];keep=[]
        for d in sorted(balls,key=lambda x:-x.confidence):
            radius=max(2.,.3*min(d.xyxy[2]-d.xyxy[0],d.xyxy[3]-d.xyxy[1]))
            r=min(remaining,key=lambda r:math.dist(r['center'],d.center),default=None)
            if r is None or math.dist(r['center'],d.center)>radius:
                r=dict(center=d.center,start=tick,last=tick,seen=0)
            else:remaining.remove(r)
            r['last']=tick;r['seen']+=1;new.append(r)
            # Position must remain within a fixed anchor, not a drifting average.
            if tick-r['start']>=15 and r['seen']>=5:self.rejected+=1
            else:keep.append(d)
        self.tracks=new+remaining
        return [d for d in ds if d.label!='ball']+keep

def build_stream(variant):
    radius=3 if variant in ('narrow','narrow_static') else 6
    stationary=variant in ('static','narrow_static')
    class Stream(ORIGINAL_STREAM):
        def __init__(self,config,width,secondary=False,wide=False):
            super().__init__(config,width,secondary,wide)
            self.noise=StationarySuppressor()
        def update(self,tick,ds):
            if self.secondary:
                hoops=[d for d in ds if d.label=='hoop']
                h=self.hoop.box
                if hoops:
                    chosen=max(hoops,key=lambda d:d.confidence) if h is None else min(hoops,key=lambda d:math.dist(d.center,((h[0]+h[2])/2,(h[1]+h[3])/2)))
                    h=chosen.xyxy
                if h is not None and radius<6:
                    w=h[2]-h[0];cx=(h[0]+h[2])/2
                    ds=[d for d in ds if d.label!='ball' or abs(d.center[0]-cx)<=radius*w]
                if stationary:ds=self.noise.filter(tick,ds)
            super().update(tick,ds)
    return Stream

def session(models,Session,variant,width):
    original=live.ProposalStream
    live.ProposalStream=ORIGINAL_STREAM if variant=='baseline' else build_stream(variant)
    try:s=Session(models,width,'gru')
    finally:live.ProposalStream=original
    # Score both frozen architectures on identical candidate arrays, once per proposal.
    def score(xy,a,b,h):
        return {'predictions':{m:{'predicted':p if p in ['made','missed'] else 'unknown',
                                 'reason':'neural_model' if p in ['made','missed'] else 'insufficient_track',
                                 'observed':n} for m in ['gru','cnn'] for p,n in [models.score(xy,a,b,h,m)]}}
    s.recovery.score=score
    return s
