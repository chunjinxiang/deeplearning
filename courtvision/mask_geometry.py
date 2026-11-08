"""Experimental mask geometry, independent of the integration pipeline.

Geometry has no access to evaluation landmarks. Binary masks cannot establish
baseline identity or handedness: named output requires an explicit human cue.
"""
from __future__ import annotations

import cv2
import numpy as np


def fit_line(points):
    points = np.asarray(points, np.float32)
    if len(points) < 2 or np.linalg.norm(np.ptp(points, axis=0)) < 1:
        raise ValueError('insufficient line support')
    vx, vy, x, y = cv2.fitLine(points, cv2.DIST_HUBER, 0, .01, .01).ravel()
    return np.array([-vy, vx, vy*x-vx*y], float)


def intersection(a, b):
    p = np.cross(a, b)
    if abs(p[2]) < 1e-5:
        raise ValueError('near-parallel fitted boundaries')
    return p[:2]/p[2]


def segment_distance(points, a, b):
    v = b-a
    t = np.clip((points-a)@v/max(float(v@v), 1e-9), 0, 1)
    return np.linalg.norm(points-(a+t[..., None]*v), axis=-1)


def quad_validity(points, shape):
    p = np.asarray(points, np.float32)
    h, w = shape
    if p.shape != (4, 2) or not np.isfinite(p).all():
        return False, 'not four finite points'
    if not cv2.isContourConvex(p):
        return False, 'non-convex or crossed quadrilateral'
    if abs(cv2.contourArea(p)) < .001*h*w:
        return False, 'paint quadrilateral too small'
    for i in range(4):
        triangle = p[[i, (i+1)%4, (i+2)%4]]
        if abs(cv2.contourArea(triangle)) < .0001*h*w:
            return False, 'three corners nearly collinear'
    return True, 'four non-collinear geometric candidates'


def extract_paint(mask, method='polygon', epsilon=.02, border_fraction=.01):
    """Return cyclic unnamed candidates; never infer a missing corner.

    Line refinement starts from an observed four-sided contour. It does not
    force a quadrilateral onto masks with more/fewer sides or multiple baskets.
    """
    if method not in ('polygon', 'boundary_lines'):
        raise ValueError('unknown geometry method')
    if mask.ndim != 2 or not np.isin(mask, [0, 1]).all():
        raise ValueError('expected a binary 0/1 paint mask, not class IDs')
    h, w = mask.shape
    result = dict(method=method, points=[], supported=[], lines=[], accepted=False)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    components = [c for c in contours if cv2.contourArea(c) >= .001*h*w]
    result['components'] = len(components)
    if len(components) != 1:
        result['reason'] = 'no substantial paint mask' if not components else 'multiple paint regions; basket selection unresolved'
        return result
    c = components[0]
    q = cv2.approxPolyDP(c, epsilon*cv2.arcLength(c, True), True).reshape(-1, 2).astype(float)
    result['approximation'] = q.tolist()
    if len(q) != 4:
        result['reason'] = f'{len(q)} contour vertices; refusing to invent four corners'
        return result
    valid, why = quad_validity(q, mask.shape)
    if not valid:
        result['reason'] = why
        return result
    lines = [fit_line([q[i], q[(i+1)%4]]) for i in range(4)]
    if method == 'boundary_lines':
        contour = c.reshape(-1, 2).astype(float)
        distances = np.column_stack([segment_distance(contour,q[i],q[(i+1)%4]) for i in range(4)])
        owner = distances.argmin(axis=1)
        try:
            for i in range(4):
                v = q[(i+1)%4]-q[i]
                t = (contour-q[i])@v/(v@v)
                selected = contour[(owner==i)&(t>.1)&(t<.9)]
                if len(selected) < 8:
                    raise ValueError('insufficient boundary support')
                lines[i] = fit_line(selected)
            refined = np.array([intersection(lines[(i-1)%4],lines[i]) for i in range(4)])
            result['attempted_points'] = refined.tolist()
            result['lines'] = [x.tolist() for x in lines]
            valid, why = quad_validity(refined, mask.shape)
            if not valid:
                raise ValueError(why)
            if np.max(np.linalg.norm(refined-q,axis=1)) > .03*np.hypot(h,w):
                raise ValueError('line intersections too far from observed contour')
            q = refined
        except ValueError as e:
            result['reason'] = str(e)
            return result
    quad_mask = np.zeros_like(mask)
    cv2.fillPoly(quad_mask,[np.round(q).astype(np.int32)],1)
    union = np.count_nonzero((quad_mask>0)|(mask>0))
    iou = np.count_nonzero((quad_mask>0)&(mask>0))/max(union,1)
    if iou < .8:
        result.update(reason='quadrilateral poorly supported by mask', mask_iou=float(iou))
        return result
    margin = border_fraction*min(h,w)
    supported = (q[:,0]>=margin)&(q[:,0]<w-margin)&(q[:,1]>=margin)&(q[:,1]<h-margin)
    result.update(points=q.tolist(),supported=supported.tolist(),lines=[x.tolist() for x in lines],
                  accepted=True, mask_iou=float(iou),
                  reason='four supported geometric corners; identity unresolved' if supported.all() else 'partial mask: boundary-near corner(s) withheld')
    return result


def assign_paint_identity(geometry, cue):
    """Use a reviewed baseline location and A-end direction, not landmark GT.

    Cue is deliberately explicit assistance, not an automatically inferred
    orientation or a learned model input. Missing cues cause abstention.
    """
    result = dict(points={k:None for k in 'ABCD'}, reason='no geometry or no reviewed orientation cue', assisted=True)
    if not geometry['accepted'] or cue is None:
        return result
    p = np.asarray(geometry['points'])
    hint = np.asarray(cue['baseline_hint_xy'],float)
    d = np.array([segment_distance(hint[None,:],p[i],p[(i+1)%4])[0] for i in range(4)])
    i = int(d.argmin())
    if np.sort(d)[1]-d[i] < 3:
        result['reason'] = 'baseline cue ambiguous between edges'
        return result
    j = (i+1)%4
    direction = np.asarray(cue['toward_A'],float)
    a, dd = (i,j) if (p[i]-p[j])@direction > 0 else (j,i)
    b = next(x for x in [(a-1)%4,(a+1)%4] if x != dd)
    cc = next(x for x in [(dd-1)%4,(dd+1)%4] if x != a)
    order = [a,b,cc,dd]
    result.update(points={name:p[k].tolist() if geometry['supported'][k] else None for name,k in zip('ABCD',order)},
                  order=order, reason='human baseline/A-end cue; unsupported corners remain missing')
    return result


def extract_court_lines(mask, a_direction=None):
    """CVAT schema: 2 = FT segment AND arc, 3 = lane sides, 4 = baseline.

    Returns baseline/lane and FT/lane intersections. The fixed endpoint-based
    support tube isolates the FT straight section from its accompanying arc.
    """
    result = dict(method='explicit_lines',accepted=False,points=[],supported=[],lines=[])
    def pixels(m):
        y,x=np.where(m)
        return np.column_stack([x,y]).astype(float)
    try:
        baseline=fit_line(pixels(mask==4))
        n, ids, stats, _=cv2.connectedComponentsWithStats((mask==3).astype(np.uint8))
        significant=[j for j in range(1,n) if stats[j,cv2.CC_STAT_AREA]>=.0002*mask.size]
        if len(significant)!=2:
            raise ValueError('expected two separately supported lane boundaries')
        lanes=[]; ends=[]
        for j in significant:
            p=pixels(ids==j);line=fit_line(p);lanes.append(line)
            direction=np.array([line[1],-line[0]]);t=p@direction
            choices=[p[np.abs(t-np.quantile(t,q))<=3].mean(axis=0) for q in [.01,.99]]
            ends.append(max(choices,key=lambda e:abs(baseline@np.r_[e,1])))
        initial=fit_line(ends);ft_pixels=pixels(mask==2)
        tube=.003125*mask.shape[1]  # 12 native pixels at 3840 width
        support=ft_pixels[np.abs(np.c_[ft_pixels,np.ones(len(ft_pixels))]@initial)<tube]
        if len(support)<20:
            raise ValueError('insufficient straight free-throw support')
        ft=fit_line(support)
        q=np.array([intersection(baseline,lanes[0]),intersection(ft,lanes[0]),intersection(ft,lanes[1]),intersection(baseline,lanes[1])])
        valid,reason=quad_validity(q,mask.shape)
        if not valid:
            raise ValueError(reason)
        h,w=mask.shape
        supported=(q[:,0]>=.01*w)&(q[:,0]<.99*w)&(q[:,1]>=.01*h)&(q[:,1]<.99*h)
        named={k:None for k in 'ABCD'}
        if a_direction is not None:
            if (q[0]-q[3])@np.asarray(a_direction)<0:
                q=q[[3,2,1,0]];supported=supported[[3,2,1,0]]
            named={name:p.tolist() if ok else None for name,p,ok in zip('ABCD',q,supported)}
        result.update(accepted=True,points=q.tolist(),supported=supported.tolist(),
                      lines=[x.tolist() for x in [baseline,ft,*lanes]],named=named,
                      reason='semantic line classes + human A-side cue' if a_direction is not None else 'baseline known; A/D handedness unresolved',
                      ft_support_pixels=len(support))
    except ValueError as e:
        result['reason']=str(e)
    return result


def homography_checks(named, shape, reference=None):
    """Numerical paint-plane checks, never a claim of physical metric accuracy."""
    if any(named.get(k) is None for k in 'ABCD'):
        return dict(available=False,reason='fewer than four named supported points',metric_geometry_verified=False)
    p=np.array([named[k] for k in 'ABCD'],float)
    ok,why=quad_validity(p,shape)
    if not ok:
        return dict(available=False,reason=why,metric_geometry_verified=False)
    # Normalize both image and template for interpretable numerical conditioning.
    h,w=shape;scale=np.array([w,h]);unit=np.float32([[0,0],[0,1],[1,1],[1,0]])
    H=cv2.getPerspectiveTransform((p/scale).astype(np.float32),unit)
    def project(points,matrix):
        v=np.c_[points,np.ones(len(points))]@matrix.T
        return v[:,:2]/v[:,2,None]
    inv=np.linalg.inv(H)
    grid=np.array([(x,y) for y in [.25,.5,.75] for x in [.25,.5,.75]])
    den=np.c_[np.vstack([unit,grid]),np.ones(13)]@inv[2]
    valid=bool(np.isfinite(H).all() and np.linalg.matrix_rank(H)==3 and np.all(np.abs(den)>1e-8) and (np.all(den>0) or np.all(den<0)))
    result=dict(available=True,numerically_valid=valid,normalized_condition_number=float(np.linalg.cond(H)),
                fit_reprojection_pixels=float(np.linalg.norm(project(unit,inv)*scale-p,axis=1).mean()),
                metric_geometry_verified=False,reason='four-point fit residual is not independent accuracy')
    if reference is not None and all(reference.get(k) is not None for k in 'ABCD'):
        gt=np.array([reference[k] for k in 'ABCD'])
        HG=cv2.getPerspectiveTransform((gt/scale).astype(np.float32),unit)
        err=np.linalg.norm((project(grid,inv)-project(grid,np.linalg.inv(HG)))*scale,axis=1)
        result.update(reference_corner_transfer_error_unit_paint=float(np.linalg.norm(project(gt/scale,H)-unit,axis=1).mean()),
                      reference_grid_mean_error_pixels=float(err.mean()),reference_grid_max_error_pixels=float(err.max()),
                      grid_caveat='Derived from reviewed corner homography; not independent surveyed interior marks.')
    return result
