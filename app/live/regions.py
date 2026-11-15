"""User-selected detection regions. No cropping, model changes or synthetic detections."""
import math


def area(b):return max(0,b[2]-b[0])*max(0,b[3]-b[1])
def intersection(a,b):return area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])
def inside(point,box):return box[0]<=point[0]<=box[2] and box[1]<=point[1]<=box[3]
def iou(a,b):
    overlap=intersection(a,b)
    return overlap/(area(a)+area(b)-overlap) if overlap else 0.


class ShootingRegions:
    def __init__(self,enabled=False):
        self.enabled=enabled;self.basket=None;self.shooting=None;self.frame_id=0;self.shape=None
        self.rejected={};self.hoop_candidates=0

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

    def filter(self,detections):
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
