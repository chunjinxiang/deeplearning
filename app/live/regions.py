"""User-selected detection regions. No cropping, model changes or synthetic detections."""
from collections import deque
import math


def area(b):return max(0,b[2]-b[0])*max(0,b[3]-b[1])
def intersection(a,b):return area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])
def inside(point,box):return box[0]<=point[0]<=box[2] and box[1]<=point[1]<=box[3]
def iou(a,b):
    overlap=intersection(a,b)
    return overlap/(area(a)+area(b)-overlap) if overlap else 0.


class StaticRimBall:
    """Ignore a low-confidence "ball" that sits still at the basket.

    The detector can report part of the rim or net as a ball in nearly every frame. The ball tracker follows the
    detection nearest its last position, so once the real ball is briefly lost it locks onto that fixed false ball
    and ignores the real flight, and the shot is never proposed. A ball in play never stays at the rim for a
    second, so a detection that is (1) inside the basket box enlarged by half its size, (2) below ``MAX_CONFIDENCE``
    and (3) seen within ``radius`` of the same point in at least ``MIN_SHARE`` of the frames over the last
    ``SECONDS`` is dropped. Real balls, players and hoops are never touched.
    """
    SECONDS, MIN_SHARE, MAX_CONFIDENCE = 1.0, .8, .5

    def __init__(self):
        self.history = deque()          # (time, [(x, y), ...] for every ball detection near the basket)
        self.suppressed = 0

    def near_basket(self, d, basket):
        w, h = basket[2]-basket[0], basket[3]-basket[1]
        return inside(d.center, [basket[0]-w/2, basket[1]-h/2, basket[2]+w/2, basket[3]+h/2])

    def filter(self, balls, basket, seconds):
        near = [d for d in balls if self.near_basket(d, basket)]
        earlier = [(t, points) for t, points in self.history if seconds-self.SECONDS-1e-6 <= t < seconds]
        self.history.append((seconds, [d.center for d in near]))
        while self.history and self.history[0][0] < seconds-2*self.SECONDS:
            self.history.popleft()
        if not earlier or seconds-earlier[0][0] < self.SECONDS-.1:
            return balls                # not enough history yet to call anything static
        kept = []
        for d in balls:
            if d in near and d.confidence < self.MAX_CONFIDENCE:
                radius = max(4., .35*(d.xyxy[2]-d.xyxy[0]))
                seen = sum(any(math.dist(d.center, p) <= radius for p in points) for _, points in earlier)
                if seen >= self.MIN_SHARE*len(earlier):
                    self.suppressed += 1
                    continue
            kept.append(d)
        return kept


def merge_duplicate_balls(balls):
    """The detector sometimes boxes one ball twice (two boxes centred within half a ball width). Keep the more
    confident box, so later steps do not see two competing balls where there is one."""
    kept=[]
    for d in sorted(balls,key=lambda d:-d.confidence):
        if all(math.dist(d.center,k.center)>.5*max(d.xyxy[2]-d.xyxy[0],k.xyxy[2]-k.xyxy[0]) for k in kept):kept.append(d)
    return kept


class ShootingRegions:
    def __init__(self,enabled=False):
        self.enabled=enabled;self.basket=None;self.shooting=None;self.frame_id=0;self.shape=None
        self.rejected={};self.hoop_candidates=0;self.static_ball=StaticRimBall()

    @property
    def pending(self):return self.enabled and self.basket is None

    def observe(self,image):
        self.frame_id+=1;self.shape=image.shape[:2]

    def configure(self,body):
        if not self.pending:raise ValueError('Selections are locked. Stop and start a new session to change them.')
        if not isinstance(body,dict) or body.get('confirmed') is not True:raise ValueError('Review and confirm both regions.')
        if type(body.get('frame_id')) is not int or body['frame_id']!=self.frame_id or self.shape is None:raise ValueError('Selection image changed. Use the current paused image.')
        h,w=self.shape
        def box(name):
            b=body.get(name)
            if not isinstance(b,list) or len(b)!=4 or any(type(v) not in (int,float) or not math.isfinite(v) for v in b):raise ValueError('Draw valid basket and shooting rectangles.')
            if not (0<=b[0]<b[2]<=w and 0<=b[1]<b[3]<=h) or b[2]-b[0]<4 or b[3]-b[1]<4:raise ValueError('Rectangles must be at least 4 pixels wide/high and inside the image.')
            return list(b)
        basket,shooting=box('basket'),box('shooting')
        if not inside(basket[:2],shooting) or not inside(basket[2:],shooting):raise ValueError('The shooting area must contain the entire basket selection.')
        self.basket,self.shooting=basket,shooting
        return self.snapshot()

    def filter(self,detections,seconds=None):
        """Keep detections inside the selected regions. With ``seconds`` (the frame's timestamp), a still,
        low-confidence ball at the basket is also dropped (see StaticRimBall) and a ball boxed twice is kept once."""
        if not self.enabled:return detections
        if self.pending:raise ValueError('Select the basket and shooting area before tracking.')
        eligible=[];hoops=[]
        for d in detections:
            if d.label=='hoop':
                if inside(d.center,self.basket) and intersection(d.xyxy,self.basket)/area(d.xyxy)>=.5:hoops.append(d)
            elif d.label=='ball':
                if inside(d.center,self.shooting) and intersection(d.xyxy,self.shooting)/area(d.xyxy)>=.5:eligible.append(d)
            elif d.label=='player':
                # Keep partially visible shooters: any genuine overlap suffices.
                if intersection(d.xyxy,self.shooting)>0:eligible.append(d)
            else:eligible.append(d)
        if seconds is not None:
            balls=self.static_ball.filter(merge_duplicate_balls([d for d in eligible if d.label=='ball']),self.basket,seconds)
            eligible=[d for d in eligible if d.label!='ball' or d in balls]
        self.hoop_candidates=len(hoops)
        if hoops:
            # Select an actual YOLO box. Never substitute the user's rectangle as a detected hoop.
            eligible.append(max(hoops,key=lambda d:(iou(d.xyxy,self.basket),d.confidence)))
        self.rejected={name:sum(d.label==name for d in detections)-sum(d.label==name for d in eligible) for name in ['ball','hoop','player']}
        return eligible

    def snapshot(self):
        return dict(enabled=self.enabled,pending=self.pending,frame_id=self.frame_id,basket=self.basket,shooting=self.shooting,
            rejected=self.rejected,hoop_candidates=self.hoop_candidates,
            status='Select the active basket and shooting area before shooting.' if self.pending else
            'Regions locked for this session. Keep the camera fixed; Stop and restart after moving it.' if self.enabled else 'Using the full camera image.')
