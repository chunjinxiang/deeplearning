"""Link observed release detections to an accepted flight, without changing its track.

Head-filtered shooting tracks can start after hand separation. We keep the original
YOLO detections for association only. A short, unique backward chain must join two
accepted flight observations to two distinct near-hand observations. Coordinates
in the returned evidence are measured; extrapolation only gates candidate matches.
"""
import numpy as np

MAX_GAP=.17
SEARCH_BEFORE=.30
SEARCH_AFTER=.35
MAX_PREDICTION_ERROR=.8  # torso lengths, never pixels tied to this recording
HAND_DISTANCE=.8

def body(row,hand):
    p=np.asarray(row['raw'],float);wrist=9 if hand=='left' else 10
    if p.shape!=(17,3) or not np.isfinite(p).all() or np.min(p[[5,6,11,12,wrist],2])<.3:return None
    torso=float(np.linalg.norm(p[[5,6],:2].mean(0)-p[[11,12],:2].mean(0)))
    return (p[wrist,:2],torso) if torso>1 else None

def centers(row):
    return [np.array([(b[1]+b[3])/2,(b[2]+b[4])/2],float) for b in row.get('boxes',[])
            if len(b)==5 and b[0]=='ball' and np.isfinite(b[1:]).all() and b[3]>b[1] and b[4]>b[2]]

def release_chain(group,positions,at,hand):
    rows={round(r['time']*30):r for r in group if at-SEARCH_BEFORE<=r['time']<=at+SEARCH_AFTER}
    flights=[(int(t),np.array([x,y],float)) for t,x,y in positions if t in rows and at<=rows[t]['time']<=at+SEARCH_AFTER]
    flights=sorted(dict(flights).items())
    # Anchor the airborne part, not a head-like box or a ball still at the hand.
    # This is a geometric association check, independent of made/missed outcomes.
    flights=[(t,p) for t,p in flights if body(rows[t],hand) is not None
             and np.linalg.norm(p-body(rows[t],hand)[0])>=body(rows[t],hand)[1]]
    fail=lambda reason:dict(ok=False,reason=reason)
    if len(flights)<2:return fail('Not enough accepted flight observations close to the estimated release.')
    # Use the first separated flight pair; do not search later pairs to rescue a failed chain.
    (t0,x0),(t1,x1)=flights[:2];r0,r1=rows[t0],rows[t1]
    b0,b1=body(r0,hand),body(r1,hand)
    if b0 is None or b1 is None:return fail('Shooting hand or torso is not clear at release.')
    dt=r1['time']-r0['time'];scale=(b0[1]+b1[1])/2
    if not 0<dt<=MAX_GAP:return fail('Accepted flight observations are too far apart in time.')
    # Confirm that the two track anchors are actual detections in their own frames.
    for rr,xx in [(r0,x0),(r1,x1)]:
        nearby=[p for p in centers(rr) if np.linalg.norm(p-xx)<=.15*scale]
        if len(nearby)!=1:return fail('Accepted flight anchor is absent or has competing ball detections.')
    if np.linalg.norm(x1-b1[0])<=np.linalg.norm(x0-b0[0])+.2*scale or np.linalg.norm(x1-b1[0])<scale:
        return fail('The accepted ball track does not clearly separate from the shooting hand.')
    velocity=(x1-x0)/dt
    if np.linalg.norm(velocity)>25*scale:return fail('Flight motion is implausibly discontinuous.')
    last_time=r0['time'];last=x0;path=[dict(tick=t0,time=last_time,xy=x0.tolist(),hand_distance=float(np.linalg.norm(x0-b0[0])/b0[1]))]
    contact=[]
    if path[0]['hand_distance']<=HAND_DISTANCE:contact.append(t0)
    for tick,row in sorted(rows.items(),reverse=True):
        if row['time']>=last_time:continue
        gap=last_time-row['time']
        if gap>MAX_GAP+1e-6:return fail('No observed release chain across the gap to the accepted flight.')
        candidates=centers(row)
        if not candidates:continue
        measured=body(row,hand)
        if measured is None:return fail('Shooting hand or torso disappeared during the release chain.')
        wrist,torso=measured;local_scale=(scale+torso)/2
        expected=last-velocity*gap
        possible=[p for p in candidates if np.linalg.norm(p-expected)<=MAX_PREDICTION_ERROR*local_scale
                  and np.linalg.norm(p-last)<=25*local_scale*gap]
        if len(possible)>1:return fail('Competing ball detections make the release chain ambiguous.')
        if not possible:continue
        point=possible[0];distance=float(np.linalg.norm(point-wrist)/torso)
        path.append(dict(tick=tick,time=row['time'],xy=point.tolist(),hand_distance=distance))
        if distance<=HAND_DISTANCE and row['time']<=at+.10:contact.append(tick)
        if len(set(contact))>=2:
            return dict(ok=True,contact_ticks=sorted(set(contact)),anchor_ticks=[t0,t1],
                        method='observed_release_chain',release_chain=list(reversed(path)),
                        reason='Two observed near-hand detections connect uniquely to the accepted departing ball track.')
        velocity=(last-point)/gap;last=point;last_time=row['time'];scale=torso
    return fail('Fewer than two distinct near-hand observations connect to the accepted flight.')
