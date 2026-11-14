"""Experimental contextual identity resolver; no landmark labels or manual cues.

Inputs are RGB, unordered mask geometry, and reflection provenance. The court
arc is a geometric prior, not a calibrated detector. Unknown reflection parity
leaves two symmetric identity hypotheses and causes an explicit abstention.
"""
import cv2
import numpy as np


CONFIG = dict(working_width=640, canny_low=60, canny_high=150,
              arc_samples=100, radius_scales=[.9, 1., 1.1],
              ft_radius_over_paint_width=1.8/4.9,
              ft_radius_over_paint_length=1.8/5.8,
              minimum_score=.25, minimum_margin=.12, minimum_coverage=.85,
              minimum_on_arc_support=.45,
              note='Fixed geometric prior; unknown/nonstandard physical dimensions can invalidate it.')


def ordered_from_baseline(points, edge, positive_winding=True):
    """Baseline edge fixes A/D as a pair. Parity is a separate assumption."""
    p=np.asarray(points,float)
    ix=[edge,(edge-1)%4,(edge-2)%4,(edge+1)%4]
    if (cv2.contourArea(p[ix].astype(np.float32),oriented=True)>0)!=positive_winding:
        ix=ix[::-1]
    return ix


def _project(p,H):
    v=np.c_[p,np.ones(len(p))]@H.T
    good=np.abs(v[:,2])>1e-8
    out=np.full((len(p),2),np.nan)
    out[good]=v[good,:2]/v[good,2,None]
    return out


def arc_evidence(rgb, points):
    """Rank four baseline edges using RGB free-throw arc support only.

    Both mirrored assignments yield the same arc evidence. This function does
    not read segmentation classes for surrounding regions or hoop references.
    """
    h,w=rgb.shape[:2];scale=min(1.,CONFIG['working_width']/w)
    image=cv2.resize(rgb,(round(w*scale),round(h*scale))) if scale<1 else rgb
    p=np.asarray(points,float)*scale
    gray=cv2.GaussianBlur(cv2.cvtColor(image,cv2.COLOR_RGB2GRAY),(3,3),.8)
    edges=cv2.Canny(gray,CONFIG['canny_low'],CONFIG['canny_high'])>0
    gx=cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3);gy=cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)
    norm=np.hypot(gx,gy);gx/=np.maximum(norm,1e-6);gy/=np.maximum(norm,1e-6)
    offsets=np.array([(x,y) for y in range(-3,4) for x in range(-3,4)])
    weight=np.exp(-np.sum(offsets**2,axis=1)/(2*1.5**2))
    theta=np.linspace(.05,np.pi-.05,CONFIG['arc_samples'])
    unit=np.float32([[0,0],[0,1],[1,1],[1,0]])

    def support(curve):
        tangent=np.gradient(curve,axis=0);tangent/=np.maximum(np.linalg.norm(tangent,axis=1,keepdims=True),1e-6)
        normal=np.c_[-tangent[:,1],tangent[:,0]]
        # Reserve a rounding-safe border for the +/-3 pixel sampling window.
        inside=np.isfinite(curve).all(axis=1)&(curve[:,0]>=4)&(curve[:,0]<image.shape[1]-4)&(curve[:,1]>=4)&(curve[:,1]<image.shape[0]-4)
        values=np.zeros(len(curve))
        if inside.any():
            q=np.round(curve[inside]).astype(int)[:,None,:]+offsets[None,:,:]
            xx,yy=q[:,:,0],q[:,:,1]
            alignment=np.abs(gx[yy,xx]*normal[inside,0,None]+gy[yy,xx]*normal[inside,1,None])
            values[inside]=(edges[yy,xx]*alignment**2*weight).max(axis=1)
        return float(np.mean(values>.35)),float(inside.mean())

    hypotheses=[]
    for edge in range(4):
        order=ordered_from_baseline(p,edge)
        H=cv2.getPerspectiveTransform(unit,p[order].astype(np.float32))
        choices=[]
        for radius in CONFIG['radius_scales']:
            def curve(mult):
                q=np.c_[.5+CONFIG['ft_radius_over_paint_width']*radius*mult*np.cos(theta),
                        1+CONFIG['ft_radius_over_paint_length']*radius*mult*np.sin(theta)]
                return _project(q,H)
            candidate=curve(1.)
            on,coverage=support(candidate)
            controls=[support(curve(x))[0] for x in [.75,1.25]]
            score=on-.5*max(controls)
            choices.append(dict(score=score,on_support=on,control_support=max(controls),coverage=coverage,
                                radius_scale=radius,arc_xy=[v.tolist() if np.isfinite(v).all() else [None,None] for v in candidate/scale]))
        best=max(choices,key=lambda x:x['score'])
        hypotheses.append(dict(baseline_edge=edge,**best))
    return hypotheses


def resolve_hypotheses(geometry, hypotheses, reflection_provenance, explicit_baseline_edge=None):
    empty={k:None for k in 'ABCD'}
    r=dict(points=empty,status='abstain',reason='',baseline_edge=None,hypotheses=hypotheses,
           confidence_is_probability=False,reflection_provenance=reflection_provenance)
    if not geometry['accepted']:
        r['reason']='geometry failure: '+geometry['reason'];return r
    if not all(geometry['supported']):
        r['reason']='partial/edge-clipped geometry; full paint model unsupported';return r
    if explicit_baseline_edge is not None:
        edge=explicit_baseline_edge
        r.update(baseline_edge=edge,baseline_evidence='explicit baseline and FT mask classes')
    else:
        ranked=sorted(hypotheses,key=lambda x:x['score'],reverse=True)
        if len(ranked)!=4:
            r['reason']='no usable contextual evidence';return r
        best=ranked[0];margin=best['score']-ranked[1]['score']
        r.update(best_score=best['score'],score_margin=margin,ranked_edges=[x['baseline_edge'] for x in ranked])
        if (best['score']<CONFIG['minimum_score'] or margin<CONFIG['minimum_margin'] or
            best['coverage']<CONFIG['minimum_coverage'] or best['on_support']<CONFIG['minimum_on_arc_support']):
            r['reason']='weak or competing RGB arc evidence';return r
        edge=best['baseline_edge'];r.update(baseline_edge=edge,baseline_evidence='unique RGB free-throw-arc hypothesis')
    p=np.asarray(geometry['points'])
    positive=ordered_from_baseline(p,edge,True);negative=ordered_from_baseline(p,edge,False)
    r['symmetric_orders']=[positive,negative]
    if reflection_provenance not in ('native_video_pixel_match','no_reflection_declared_in_export'):
        r.update(status='ambiguous',reason='baseline candidate found, but reflection/A-D handedness is unverified')
        return r
    # For an unreflected view of the floor from above, CourtVision's template
    # ABCD cycle projects with positive image winding. No per-image A-side cue.
    r.update(points={k:p[i].tolist() for k,i in zip('ABCD',positive)},order=positive,
             status='assigned',reason='contextual baseline + non-reflected above-floor camera convention')
    return r


def infer_identity(rgb, geometry, reflection_provenance='unknown', explicit_baseline_edge=None):
    hypotheses=[]
    if geometry['accepted'] and all(geometry['supported']) and explicit_baseline_edge is None:
        hypotheses=arc_evidence(rgb,geometry['points'])
    return resolve_hypotheses(geometry,hypotheses,reflection_provenance,explicit_baseline_edge)
