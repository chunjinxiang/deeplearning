"""Room-only proposal evidence, independent of classifier scores and labels."""
import math

def recovery_head_detections(detections, hoop):
    """Relax weak basket-overlapping head boxes only during the approach.

    Used by the secondary room tracker only. A false player box around the
    miniature basket can veto real ball detections through the shared head
    filter. Keep that filter for confident players, elsewhere in the image,
    and once the ball reaches the rim. Downstream agreement/flight checks still
    apply; this function neither creates ball measurements nor scores outcomes.

    The 0.5 detector confidence is an engineering gate, not a calibrated
    probability of being a person. The original list is not mutated, so the UI
    and pose selection retain the detector's unmodified outputs.
    """
    if hoop is None:
        return detections
    width = hoop[2] - hoop[0]
    if width <= 0:
        return detections
    centre_x, rim_y = (hoop[0] + hoop[2]) / 2, hoop[1]
    approach = [d for d in detections if d.label == "ball"
                and d.center[1] < rim_y
                and abs(d.center[0] - centre_x) < 1.5 * width]
    if not approach:
        return detections

    def weak_basket_head(player):
        if player.label != "player" or player.confidence >= 0.5:
            return False
        x1, y1, x2, y2 = player.xyxy
        if not (x1 <= centre_x <= x2 and y1 <= rim_y <= y2):
            return False
        head_bottom = y1 + 0.2 * (y2 - y1)
        return any(x1 <= ball.center[0] <= x2
                   and y1 <= ball.center[1] <= head_bottom for ball in approach)

    return [d for d in detections if not weak_basket_head(d)]


def has_flight_evidence(event):
    """Reject unsupported proposals; never decide made/missed.

    Coordinates are pixels; times are ticks on the existing 30 Hz grid.
    Thresholds were developed on one room recording, so this is opt-in only.
    Sparse/occluded court flights can fail this check. Stop candidates bypass it.
    """
    h=event['hoop'];w=h[2]-h[0];cx=(h[0]+h[2])/2;rim=h[1]
    run=[]
    for p in event['positions']:
        t,x,y=p
        if abs(x-cx)>3*w or y>rim+w:
            run=[];continue
        if run:
            a=run[-1]
            continuous=0<t-a[0]<=7
            descending=y-a[2]>.01*w
            approaching=abs(x-cx)<=abs(a[1]-cx)+.05*w
            if not (continuous and descending and approaching):run=[]
            elif len(run)>=2:
                prev=run[-2];dt0=a[0]-prev[0];dt1=t-a[0]
                v0=((a[1]-prev[1])/dt0,(a[2]-prev[2])/dt0)
                v1=((x-a[1])/dt1,(y-a[2])/dt1)
                if math.dist(v0,v1)/((dt0+dt1)/2)>.1*w:run=[]
        run.append(p)
        if len(run)>=3 and run[0][2]<rim-.15*w and y-run[0][2]>=.15*w:
            return True
    # A rim-bounce miss can reverse away from the hoop before descending.
    # Preserve a measured ascent/turn/descent within one uninterrupted segment.
    segments=[[]]
    for p in event['positions']:
        if segments[-1] and p[0]-segments[-1][-1][0]>7:segments.append([])
        segments[-1].append(p)
    for seg in segments:
        if len(seg)<6:continue
        peak=min(range(len(seg)),key=lambda i:seg[i][2])
        if peak<3 or peak+2>=len(seg) or seg[peak][2]>=rim-.15*w:continue
        start=max(range(peak+1),key=lambda i:seg[i][2])
        up=seg[start:peak+1];down=seg[peak:]
        upward=sum(a[2]-b[2]>.01*w for a,b in zip(up,up[1:]))
        falling=sum(b[2]-a[2]>.01*w for a,b in zip(down,down[1:]))
        if (upward>=3 and falling>=2 and up[0][2]-up[-1][2]>=.5*w
            and max(p[2] for p in down)-down[0][2]>=.15*w
            and abs(seg[peak][1]-cx)<=1.5*w
            and abs(up[-1][1]-cx)<=abs(up[0][1]-cx)+.05*w):return True
    return False
