"""Image registration and rejected-by-default annotation assistance, not calibration."""
from copy import deepcopy
import cv2
import numpy as np
from .core import FEATURES, empty_annotation, validate
from .propagation import source_vertices, _polyline_crosses
from .workflow_policy import require_active


def register(source, target, source_mask=None):
    """Reciprocal SIFT + RANSAC. Diagnostics are heuristics, not confidence probabilities."""
    cv2.setRNGSeed(42)
    result=dict(accepted=False,reasons=[],direct_reuse_allowed=False,H=None)
    def small(im):
        h,w=im.shape[:2];s=min(1.,960/w)
        return cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(round(w*s),round(h*s))),s
    a,sa=small(source);b,sb=small(target)
    mask=None if source_mask is None else cv2.resize(source_mask,(a.shape[1],a.shape[0]),interpolation=cv2.INTER_NEAREST)
    detector=cv2.SIFT_create(nfeatures=2500)
    ka,da=detector.detectAndCompute(a,mask);kb,db=detector.detectAndCompute(b,None)
    if da is None or db is None:return dict(result,reasons=['insufficient_texture'])
    matcher=cv2.BFMatcher()
    def ratios(x,y):
        return {m.queryIdx:m.trainIdx for pair in matcher.knnMatch(x,y,k=2) if len(pair)==2 for m,n in [pair] if m.distance<.72*n.distance}
    ab=ratios(da,db);ba=ratios(db,da)
    matches=[(i,j) for i,j in ab.items() if ba.get(j)==i]
    result['reciprocal_matches']=len(matches)
    if len(matches)<16:return dict(result,reasons=['fewer_than_16_reciprocal_matches'])
    p=np.float32([ka[i].pt for i,j in matches]);q=np.float32([kb[j].pt for i,j in matches])
    H,inl=cv2.findHomography(p,q,cv2.RANSAC,2.,maxIters=5000,confidence=.999)
    if H is None or not np.isfinite(H).all() or np.linalg.matrix_rank(H)<3:return dict(result,reasons=['singular_fit'])
    inl=inl.ravel().astype(bool);p=p[inl];q=q[inl]
    n=int(inl.sum());fraction=float(inl.mean())
    coverage=float(cv2.contourArea(cv2.convexHull(p))/(a.shape[0]*a.shape[1])) if n>=3 else 0.
    Hn=np.diag([1/sb,1/sb,1.])@H@np.diag([sa,sa,1.]);Hn/=Hn[2,2]
    errors=np.linalg.norm(cv2.perspectiveTransform(p[:,None],H)[:,0]-q,axis=1)
    h,w=source.shape[:2];grid=np.float32([[x,y] for y in np.linspace(0,h-1,4) for x in np.linspace(0,w-1,4)])
    denominators=np.c_[grid,np.ones(len(grid))]@Hn[2]
    warped=cv2.perspectiveTransform(grid[:,None],Hn)[:,0]
    motion=np.linalg.norm(warped-grid,axis=1)
    # Finite, orientation-preserving local mappings over the entire native grid.
    corners=np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    wc=cv2.perspectiveTransform(corners[:,None],Hn)[:,0]
    area=float(cv2.contourArea(wc,oriented=True)/(w*h))
    reasons=[]
    if n<12 or fraction<.55:reasons.append('weak_inlier_consensus')
    if coverage<.015:reasons.append('poor_spatial_support')
    if np.min(denominators)<=0 or not np.isfinite(warped).all() or not .15<area<6:reasons.append('invalid_or_extreme_warp')
    result.update(accepted=not reasons,reasons=reasons,H=Hn.tolist(),inliers=n,inlier_fraction=fraction,
        source_hull_fraction=coverage,median_residual_preview_px=float(np.median(errors)),
        median_match_motion_native_px=float(np.median(np.linalg.norm(q/sb-p/sa,axis=1))),
        p95_grid_motion_native_px=float(np.percentile(motion,95)),source_inliers_native=(p/sa).tolist(),
        target_inliers_native=(q/sb).tolist(),direct_reuse_allowed=bool(not reasons and np.percentile(motion,95)<=1.5),
        interpretation='Image-motion proposal only; no physical dimensions or court identity inferred')
    return result


def propose(source_doc, entry, source, target):
    """Reviewed same-recording seed only. H initializes LK, never fills failed vertices."""
    require_active(source_doc, 'Source propagation')
    require_active(entry, 'Target propagation')
    validate(source_doc)
    if source_doc['review_status'] not in ('reviewed','verified') or not source_doc['orientation']['confirmed']:
        raise ValueError('Reviewed orientation-confirmed source required.')
    for key in ('recording_id','court_id','width','height'):
        if source_doc['image'][key]!=entry[key]:raise ValueError('Same recording, court and native grid required: '+key)
    source_sha=source_doc['image'].get('source',{}).get('video_sha256')
    if not isinstance(source_sha,str) or len(source_sha)!=64 or source_sha!=entry.get('source',{}).get('video_sha256'):
        raise ValueError('Recording SHA256 mismatch.')
    vertices=source_vertices(source_doc);doc=empty_annotation(entry)
    # Same-recording physical anchors are useful context, never new approval.
    doc['orientation']=deepcopy(source_doc['orientation']);doc['orientation']['confirmed']=False
    doc['view']=deepcopy(source_doc.get('view',doc['view']))
    doc['notes']='Venue anchors copied as unconfirmed same-recording context; verify target visibility and every proposed feature.'
    if not vertices:return doc,dict(records=[],registration=None,accepted_features=0)
    h,w=source.shape[:2];points=np.float32([v['source_xy'] for v in vertices])
    mask=np.zeros((h,w),np.uint8);cv2.fillConvexPoly(mask,cv2.convexHull(points).astype(np.int32),255)
    reg=register(source,target,mask);records=[]
    if reg['accepted']:
        H=np.asarray(reg['H']);guess=cv2.perspectiveTransform(points[:,None],H)
        a=cv2.cvtColor(source,cv2.COLOR_BGR2GRAY);b=cv2.cvtColor(target,cv2.COLOR_BGR2GRAY)
        options=dict(winSize=(31,31),maxLevel=4,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,40,.01),flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        q,ok,_=cv2.calcOpticalFlowPyrLK(a,b,points[:,None],guess.copy(),**options)
        if q is None:
            return doc,dict(registration=reg,records=[dict(**v,accepted=False,candidate_xy=None,reasons=['forward_flow_failed']) for v in vertices],accepted_features=0)
        back,sb,_=cv2.calcOpticalFlowPyrLK(b,a,q,points[:,None].copy(),**options)
        if back is None:
            return doc,dict(registration=reg,records=[dict(**v,accepted=False,candidate_xy=None,reasons=['backward_flow_failed']) for v in vertices],accepted_features=0)
        warped=cv2.warpPerspective(a,H,(w,h)); support=np.float32(reg['source_inliers_native'])
        for i,v in enumerate(vertices):
            xy=q[i,0];why=[];fb=float(np.linalg.norm(back[i,0]-points[i]));res=float(np.linalg.norm(xy-guess[i,0]));ncc=None
            if not ok[i,0] or not sb[i,0] or not np.isfinite(xy).all():why.append('flow_failed')
            if fb>2:why.append('forward_backward')
            if res>4:why.append('disagrees_with_registration')
            if np.min(np.linalg.norm(support-points[i],axis=1))>.08*np.hypot(w,h):why.append('unsupported_extrapolation')
            if not (16<=xy[0]<w-16 and 16<=xy[1]<h-16):why.append('outside_patch_support')
            else:
                pa=cv2.getRectSubPix(warped,(31,31),tuple(map(float,xy))).astype(float)
                pb=cv2.getRectSubPix(b,(31,31),tuple(map(float,xy))).astype(float)
                if min(pa.std(),pb.std())<3:why.append('flat_patch')
                pa-=pa.mean();pb-=pb.mean();ncc=float((pa*pb).sum()/max(np.linalg.norm(pa)*np.linalg.norm(pb),1e-9))
                if ncc<.80:why.append('occlusion_or_appearance_mismatch')
            quality=float(min(np.exp(-fb**2/8),max(0,ncc or 0),np.exp(-res**2/32))) if not why else 0.
            records.append(dict(**v,candidate_xy=xy.astype(float).tolist(),accepted=not why,reasons=why,fb_error_px=fb,ncc=ncc,quality_score=quality))
    else:
        records=[dict(**v,candidate_xy=None,accepted=False,reasons=['registration_rejected'],quality_score=0.) for v in vertices]
    for key in {v['feature_id'] for v in vertices}:
        group=[r for r in records if r['feature_id']==key]
        if not all(r['accepted'] for r in group):continue
        pts=[r['candidate_xy'] for r in group]
        if len(pts)>1 and (min(np.linalg.norm(np.diff(pts,axis=0),axis=1))<1 or _polyline_crosses(pts)):continue
        doc['features'][key]=dict(state='uncertain',pixels=pts,confirmed=False,origin='registered_same_recording_seed',
                                  quality_score=min(r['quality_score'] for r in group))
    validate(doc)
    return doc,dict(registration=reg,records=records,accepted_features=sum(bool(f['pixels']) for f in doc['features'].values()),
        limitations='All proposals unconfirmed; no absence claims transferred; complete features only; new image orientation still requires review')


def unassigned_edges(image):
    """Conservative floor-area straight edges. No semantic identity is assigned."""
    from .suggestions import edge_segments
    h,w=image.shape[:2];candidates=edge_segments(image,80);accepted=[];rejected=0
    for item in candidates:
        p=np.asarray(item['pixels']);length=np.linalg.norm(p[1]-p[0]);why=[]
        if np.min(p[:,1])<.60*h:why.append('outside_conservative_lower_image_prior')
        if length<.08*w:why.append('short_edge')
        if np.min(p)<3 or np.max(p[:,0])>=w-3 or np.max(p[:,1])>=h-3:why.append('image_border')
        if why:rejected+=1;continue
        item.update(state='uncertain',confirmed=False,identity=None,geometry_score=float(min(1,length/(.5*w))),
            description='Unassigned lower-image edge. May be a non-basketball marking; manually choose identity and stripe edge. Length score is NOT correctness probability.')
        accepted.append(item)
        if len(accepted)==12:break
    return dict(suggestions=accepted,rejected_candidates=rejected,semantic_landmarks_proposed=0)
