"""Native-pixel image registration with explicit static-floor masks on BOTH views.

No court standard, semantic landmark identity or visibility is inferred here.
The caller must inspect the masks; color segmentation alone is not a general
court detector. Registration confidence measures geometric consistency only.
"""
import cv2
import numpy as np


def red_floor_mask(image, exclusions):
    """Clip-specific red-floor ROI; exclusions are inspected native-pixel boxes."""
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    red=(((hsv[:,:,0]<15)|(hsv[:,:,0]>160))&(hsv[:,:,1]>45)&(hsv[:,:,2]>35)).astype(np.uint8)*255
    red=cv2.morphologyEx(red,cv2.MORPH_CLOSE,np.ones((13,13),np.uint8))
    contours,_=cv2.findContours(red,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    mask=np.zeros(image.shape[:2],np.uint8)
    if contours:cv2.drawContours(mask,[max(contours,key=cv2.contourArea)],-1,255,cv2.FILLED)
    mask=cv2.erode(mask,np.ones((25,25),np.uint8))
    for x0,y0,x1,y1 in exclusions:cv2.rectangle(mask,(x0,y0),(x1,y1),0,-1)
    return mask


def project(points,H):
    return cv2.perspectiveTransform(np.float64(points).reshape(-1,1,2),H)[:,0]


def masked_keypoints(image,mask):
    if mask.shape!=image.shape[:2] or mask.dtype!=np.uint8:raise ValueError('Native uint8 static mask required')
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    distance=cv2.distanceTransform(mask,cv2.DIST_L2,5)
    points=[];descriptors=[]
    # Coarse descriptors stabilize smooth painted lines; all returned coordinates
    # and descriptor-support checks are restored to the original pixel grid.
    for scale in (1.,.5):
        small=cv2.resize(gray,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        roi=cv2.resize(mask,(small.shape[1],small.shape[0]),interpolation=cv2.INTER_NEAREST)
        keys,desc=cv2.SIFT_create(nfeatures=7000,contrastThreshold=.015).detectAndCompute(small,roi)
        if desc is None:continue
        points.extend(cv2.KeyPoint(k.pt[0]/scale,k.pt[1]/scale,k.size/scale,k.angle,k.response,k.octave) for k in keys)
        descriptors.extend(desc)
    if not descriptors:return [],None
    descriptors=np.asarray(descriptors,np.float32)
    # Descriptor patches must fit within the permitted plane, not straddle a player/grass edge.
    keep=[i for i,k in enumerate(points) if distance[round(k.pt[1]),round(k.pt[0])]>max(12,3*k.size)]
    return [points[i] for i in keep],descriptors[keep] if keep else None


def static_flow_support(source,target,source_mask,target_mask,H):
    """Extra floor correspondences; FB, static patch support and warped NCC checked."""
    a=cv2.cvtColor(source,cv2.COLOR_BGR2GRAY);b=cv2.cvtColor(target,cv2.COLOR_BGR2GRAY)
    roi=cv2.erode(source_mask,np.ones((49,49),np.uint8))
    points=cv2.goodFeaturesToTrack(a,1800,.005,22,mask=roi,blockSize=7)
    if points is None:return np.empty((0,2)),np.empty((0,2)),dict(attempted=0,accepted=0)
    guess=project(points,H).astype(np.float32)[:,None];options=dict(winSize=(31,31),maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,40,.01),flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    q,ok,_=cv2.calcOpticalFlowPyrLK(a,b,points,guess.copy(),**options)
    if q is None:return np.empty((0,2)),np.empty((0,2)),dict(attempted=len(points),accepted=0)
    back,okb,_=cv2.calcOpticalFlowPyrLK(b,a,q,points.copy(),**options)
    if back is None:return np.empty((0,2)),np.empty((0,2)),dict(attempted=len(points),accepted=0)
    h,w=b.shape;warped=cv2.warpPerspective(a,H,(w,h));roi2=cv2.erode(target_mask,np.ones((49,49),np.uint8))
    pkeep=[];qkeep=[];fbs=[];nccs=[]
    for i,(p,t) in enumerate(zip(points[:,0],q[:,0])):
        fb=float(np.linalg.norm(back[i,0]-p))
        if not ok[i,0] or not okb[i,0] or not np.isfinite(t).all() or fb>.8:continue
        if not(25<=t[0]<w-25 and 25<=t[1]<h-25) or not roi2[round(t[1]),round(t[0])]:continue
        if np.linalg.norm(t-guess[i,0])>15:continue
        x=cv2.getRectSubPix(warped,(31,31),tuple(map(float,guess[i,0]))).astype(float)
        y=cv2.getRectSubPix(b,(31,31),tuple(map(float,t))).astype(float)
        if min(x.std(),y.std())<3:continue
        x-=x.mean();y-=y.mean();ncc=float((x*y).sum()/max(np.linalg.norm(x)*np.linalg.norm(y),1e-9))
        if ncc<.9:continue
        pkeep.append(p);qkeep.append(t);fbs.append(fb);nccs.append(ncc)
    return np.asarray(pkeep).reshape(-1,2),np.asarray(qkeep).reshape(-1,2),dict(attempted=len(points),accepted=len(pkeep),
        median_fb_px=float(np.median(fbs)) if fbs else None,median_ncc=float(np.median(nccs)) if nccs else None)


def fit_static_plane(source,target,source_mask,target_mask,*,include_flow=False):
    cv2.setRNGSeed(42)
    a,da=masked_keypoints(source,source_mask);b,db=masked_keypoints(target,target_mask)
    result=dict(accepted=False,reasons=[],source_keypoints=len(a),target_keypoints=len(b),coordinate_units='native_pixels')
    if da is None or db is None:return dict(result,reasons=['insufficient_static_floor_texture'])
    matcher=cv2.BFMatcher()
    def ratios(x,y):
        return {m.queryIdx:m.trainIdx for pair in matcher.knnMatch(x,y,k=2) if len(pair)==2 for m,n in [pair] if m.distance<.72*n.distance}
    ab=ratios(da,db);ba=ratios(db,da)
    matches=[(i,j) for i,j in ab.items() if ba.get(j)==i]
    # Several SIFT orientations at the same location do not count as independent support.
    seen=set();unique=[]
    for i,j in matches:
        key=tuple(np.round(np.r_[a[i].pt,b[j].pt]/4).astype(int))
        if key not in seen:unique.append((i,j));seen.add(key)
    p=np.float64([a[i].pt for i,j in unique]);q=np.float64([b[j].pt for i,j in unique])
    result['sift_matches']=len(p)
    result['matches']=len(p)
    if len(p)<20:return dict(result,reasons=['fewer_than_20_static_matches'])
    initial,_=cv2.findHomography(p,q,cv2.RANSAC,3.,maxIters=10000,confidence=.999)
    if initial is None:return dict(result,reasons=['no_initial_floor_homography'])
    if include_flow:
        extra_p,extra_q,flow=static_flow_support(source,target,source_mask,target_mask,initial)
    else:
        extra_p=np.empty((0,2));extra_q=np.empty((0,2));flow=dict(attempted=0,accepted=0,enabled=False)
    result['flow_checks']=flow
    seen=set(tuple(np.round(v/16).astype(int)) for v in p)
    keep=[]
    for i,v in enumerate(extra_p):
        key=tuple(np.round(v/16).astype(int))
        if key not in seen:keep.append(i);seen.add(key)
    if keep:p=np.concatenate((p,extra_p[keep]));q=np.concatenate((q,extra_q[keep]))
    result['matches']=len(p)
    order=np.random.default_rng(42).permutation(len(p));held=order[:max(5,len(p)//5)];fit=order[len(held):]
    H0,ok=cv2.findHomography(p[fit],q[fit],cv2.RANSAC,3.,maxIters=10000,confidence=.999)
    if H0 is None:return dict(result,reasons=['no_consensus_homography'])
    held_errors=np.linalg.norm(project(p[held],H0)-q[held],axis=1)
    H,inl=cv2.findHomography(p,q,cv2.RANSAC,3.,maxIters=10000,confidence=.999)
    if H is None or not np.isfinite(H).all() or abs(np.linalg.det(H))<1e-10:return dict(result,reasons=['invalid_homography'])
    inl=inl.ravel().astype(bool);pi=p[inl];qi=q[inl]
    forward=np.linalg.norm(project(pi,H)-qi,axis=1);backward=np.linalg.norm(project(qi,np.linalg.inv(H))-pi,axis=1)
    area=float(cv2.contourArea(cv2.convexHull(pi.astype(np.float32)))/(source.shape[0]*source.shape[1]))
    reasons=[]
    if len(pi)<14 or inl.mean()<.6:reasons.append('weak_static_consensus')
    if area<.015:reasons.append('insufficient_spatial_support')
    if np.mean(held_errors<=5)<.6:reasons.append('held_out_match_check_failed')
    if np.median(forward)>2 or np.percentile(forward,95)>4:reasons.append('large_native_residual')
    # Check projective horizon and local orientation only over measured floor support.
    hull=cv2.convexHull(pi.astype(np.float32))[:,0]
    den=np.c_[hull,np.ones(len(hull))]@H[2]
    warped=project(hull,H)
    if np.min(den)*np.max(den)<=0 or cv2.contourArea(warped.astype(np.float32),oriented=True)*cv2.contourArea(hull,oriented=True)<=0:
        reasons.append('invalid_floor_warp')
    result.update(accepted=not reasons,reasons=reasons,H=H.tolist(),inliers=int(inl.sum()),inlier_fraction=float(inl.mean()),
        source_support_area_fraction=area,median_forward_error_px=float(np.median(forward)),p95_forward_error_px=float(np.percentile(forward,95)),
        median_backward_error_px=float(np.median(backward)),held_out_matches=len(held),held_out_within_5px=float(np.mean(held_errors<=5)),
        held_out_median_error_px=float(np.median(held_errors)),source_inliers=pi.tolist(),target_inliers=qi.tolist(),
        confidence_note='Consistency diagnostics, not calibrated probability or landmark ground truth')
    return result


def bootstrap_uncertainty(registration,points,samples=100):
    p=np.asarray(registration['source_inliers']);q=np.asarray(registration['target_inliers']);rng=np.random.default_rng(42)
    predicted=project(points,np.asarray(registration['H']));distances=[]
    for _ in range(samples):
        indices=rng.choice(len(p),len(p),replace=True);H,_=cv2.findHomography(p[indices],q[indices],0)
        if H is not None and np.isfinite(H).all():distances.append(np.linalg.norm(project(points,H)-predicted,axis=1))
    if len(distances)<samples*.8:return np.full(len(points),np.inf)
    return np.percentile(distances,95,axis=0)


def boundary_evidence(source_pixels,H,target,target_mask,*,step=12):
    """Evaluate entire geometry, including line interiors, without snapping vertices."""
    p=np.asarray(source_pixels,float);samples=[p[0]]
    for a,b in zip(p[:-1],p[1:]):samples.extend(np.linspace(a,b,max(2,int(np.linalg.norm(b-a)/step)))[1:])
    q=project(samples,H);h,w=target.shape[:2]
    inside=(q[:,0]>=2)&(q[:,0]<w-2)&(q[:,1]>=2)&(q[:,1]<h-2)&np.isfinite(q).all(axis=1)
    valid=np.zeros(len(q),bool);distance=np.full(len(q),np.inf)
    gray=cv2.cvtColor(target,cv2.COLOR_BGR2GRAY)
    edges=cv2.Canny(gray,35,90)
    dist=cv2.distanceTransform(255-edges,cv2.DIST_L2,5)
    x=np.round(q[inside,0]).astype(int);y=np.round(q[inside,1]).astype(int)
    valid[inside]=target_mask[y,x]>0;distance[inside]=dist[y,x]
    finite=distance[np.isfinite(distance)]
    return dict(samples=len(q),inside_fraction=float(inside.mean()),static_visible_fraction=float(valid.mean()),
        edge_within_4px_fraction=float(((distance<=4)&valid).mean()),
        median_edge_distance_px=float(np.median(finite)) if len(finite) else None,
        p95_edge_distance_px=float(np.percentile(finite,95)) if len(finite) else None)
