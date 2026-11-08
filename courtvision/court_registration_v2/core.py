"""Native-pixel annotations, explicit court templates and checked homography.

The court axes belong to the venue, never the camera: x runs side_0 -> side_1,
y runs end_0 -> end_1. Official template dimensions do NOT verify a real venue.
"""
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import math
import uuid

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/'data/court_registration_v2'
STATES = ('unannotated', 'visible', 'occluded', 'out_of_frame', 'not_visible', 'uncertain', 'not_applicable')
CONVENTION = 'rule_datum_edges_v1'
FIBA_URL = 'https://assets.fiba.basketball/image/upload/documents-corporate-fiba-official-rules-2024-v10a.pdf'
NBA_URL = 'https://cdn.nba.com/manage/2026/01/Official-2025-26-NBA-Playing-Rules.pdf'

def path(value):
    p = Path(value)
    return (p if p.is_absolute() else ROOT/p).resolve()

def digest(value):
    h = hashlib.sha256()
    with path(value).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()

def _unique(pairs):
    d = {}
    for k,v in pairs:
        if k in d: raise ValueError('Duplicate JSON key: '+k)
        d[k] = v
    return d

def read_json(value):
    return json.loads(path(value).read_text(encoding='utf-8-sig'),object_pairs_hook=_unique)

def write_json(value, document):
    p=path(value);p.parent.mkdir(parents=True,exist_ok=True)
    temporary=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        temporary.write_text(json.dumps(document,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
        temporary.replace(p)
    finally:temporary.unlink(missing_ok=True)

def read_image(value):
    im=cv2.imdecode(np.fromfile(path(value),np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    if im is None:raise ValueError('Cannot decode image: '+str(value))
    return im

def save_png(value, im):
    p=path(value);p.parent.mkdir(parents=True,exist_ok=True)
    ok,encoded=cv2.imencode('.png',im)
    if not ok:raise ValueError('PNG encoding failed')
    p.write_bytes(encoded.tobytes())

def definitions():
    """Stable semantic IDs; no external numeric schema is implicitly imported."""
    out={}
    def add(key,kind,planar=True):out[key]=dict(kind=kind,planar=planar)
    for end in ('end_0','end_1'):
        for side in ('side_0','side_1'):
            for role in ('paint_baseline','paint_freethrow','boundary_corner','threepoint_junction'):
                add(f'{end}.{role}.{side}','point')
            add(f'{end}.lane.{side}','segment')
            add(f'{end}.threepoint_straight.{side}','segment')
        for role in ('baseline','freethrow'):add(f'{end}.{role}','segment')
        add(f'{end}.threepoint_arc','polyline')
        add(f'{end}.hoop_center','point',False)
        add(f'{end}.backboard_outline','polyline',False)
    for side in ('side_0','side_1'):
        add(f'centerline.{side}','point');add(f'sideline.{side}','segment')
    add('centerline','segment');add('center_circle','polyline')
    return out

FEATURES=definitions()

def template(standard='unknown', *, dimensions=None, evidence=None):
    """Rule-datum boundaries, not an undocumented mix of stripe centerlines.

    Custom dimensions must provide all geometry in metres, including line width.
    Unknown yields no coordinates and cannot calibrate.
    """
    if standard=='FIBA_2024':
        d=dict(width=15.,length=28.,lane_width=4.9,freethrow_distance=5.8,
               freethrow_width=3.6,basket_offset=1.575,threepoint_radius=6.75,
               threepoint_sideline_offset=.9,center_circle_radius=1.8,line_width=.05)
        evidence=FIBA_URL+' Article 2, pages 6-10'
    elif standard=='NBA_2025_26':
        ft=.3048
        d={k:v*ft for k,v in dict(width=50,length=94,lane_width=16,freethrow_distance=19,
            freethrow_width=12,basket_offset=5.25,threepoint_radius=23.75,
            threepoint_sideline_offset=3,center_circle_radius=6,line_width=1/6).items()}
        evidence=NBA_URL+' court diagram page 8; Rule 1'
    elif standard=='custom':
        if not dimensions or not evidence:raise ValueError('Custom template needs measured dimensions and evidence.')
        d=deepcopy(dimensions)
        required=set(template('FIBA_2024')['dimensions_m'])
        if set(d)!=required:raise ValueError('Custom template must specify every named dimension: '+str(sorted(required)))
    elif standard=='unknown':
        return dict(template_id='unknown',units=None,dimensions_verified=False,dimensions_m=None,
                    evidence=None,marking_convention=CONVENTION,points={},curves={})
    else:raise ValueError('Unknown standard; use an explicit custom template.')
    if not all(isinstance(v,(int,float)) and np.isfinite(v) and v>0 for v in d.values()):
        raise ValueError('All dimensions must be finite positive metres.')
    w,l=d['width'],d['length'];f=d['freethrow_distance'];lw=d['lane_width'];r=d['threepoint_radius'];s=d['threepoint_sideline_offset']
    if not (lw<w and d['freethrow_width']<=lw and d['basket_offset']<f<l/2 and 0<s<w/2 and w/2-s<r):
        raise ValueError('Inconsistent court geometry.')
    j=d['basket_offset']+math.sqrt(r*r-(w/2-s)**2)
    if j>=l/2:raise ValueError('Three-point junction extends beyond half court.')
    points={};curves={}
    for end in ('end_0','end_1'):
        def xy(x,y):return [float(x),float(y if end=='end_0' else l-y)]
        for side,x in [('side_0',(w-lw)/2),('side_1',(w+lw)/2)]:
            points[f'{end}.paint_baseline.{side}']=xy(x,0)
            points[f'{end}.paint_freethrow.{side}']=xy(x,f)
            boundary=0 if side=='side_0' else w
            three=s if side=='side_0' else w-s
            points[f'{end}.boundary_corner.{side}']=xy(boundary,0)
            points[f'{end}.threepoint_junction.{side}']=xy(three,j)
            curves[f'{end}.lane.{side}']=[xy(x,0),xy(x,f)]
            curves[f'{end}.threepoint_straight.{side}']=[xy(three,0),xy(three,j)]
        curves[f'{end}.baseline']=[xy(0,0),xy(w,0)]
        curves[f'{end}.freethrow']=[xy((w-d['freethrow_width'])/2,f),xy((w+d['freethrow_width'])/2,f)]
        theta=math.acos((w/2-s)/r)
        curves[f'{end}.threepoint_arc']=[xy(w/2+r*math.cos(a),d['basket_offset']+r*math.sin(a)) for a in np.linspace(theta,math.pi-theta,81)]
    for side,x in [('side_0',0),('side_1',w)]:
        points[f'centerline.{side}']=[float(x),l/2]
        curves[f'sideline.{side}']=[[float(x),0.],[float(x),l]]
    curves['centerline']=[[0.,l/2],[w,l/2]]
    curves['center_circle']=[[w/2+d['center_circle_radius']*math.cos(a),l/2+d['center_circle_radius']*math.sin(a)] for a in np.linspace(0,2*math.pi,121)]
    return dict(template_id=standard,units='m',dimensions_verified=True,dimensions_m=d,evidence=evidence,
        marking_convention=CONVENTION,points=points,curves=curves)

def empty_annotation(entry):
    return dict(schema_version=2,image=deepcopy(entry),review_status='draft',reviewer='',
        view=dict(mode='single_basket',selected_end='end_0'),venue=dict(layout='unknown',evidence=''),
        marking_convention='unknown',court=dict(standard='unknown',dimensions_status='unverified',evidence='',dimensions_m=None),
        orientation=dict(visible_end='unknown',end_0_anchor='',side_0_anchor='',confirmed=False),
        features={k:dict(state='unannotated',pixels=[],confirmed=False,origin='manual') for k in FEATURES},notes='')

def validate(doc, *, check_image=False):
    from .half_court import validate_scope
    validate_scope(doc)
    if doc.get('schema_version')!=2:raise ValueError('Unsupported annotation schema.')
    im=doc['image'];w,h=im['width'],im['height']
    if not isinstance(w,int) or not isinstance(h,int) or w<=0 or h<=0:raise ValueError('Invalid original resolution.')
    for key in ('image_id','path','sha256','court_id','recording_id'):
        if not im.get(key):raise ValueError('Image provenance missing '+key)
    if set(doc['features'])!=set(FEATURES):raise ValueError('Feature IDs differ from the v2 schema.')
    if doc['review_status'] not in ('draft','reviewed','verified'):raise ValueError('Invalid review state.')
    annotated=[]
    for key,feature in doc['features'].items():
        state=feature['state'];pixels=feature['pixels'];kind=FEATURES[key]['kind']
        if state not in STATES:raise ValueError('Invalid visibility state: '+key)
        if not isinstance(feature.get('confirmed'),bool):raise ValueError('Confirmation must be boolean.')
        if pixels:
            p=np.asarray(pixels,float)
            if p.ndim!=2 or p.shape[1]!=2 or not np.isfinite(p).all():raise ValueError('Invalid coordinate array: '+key)
            if not ((p[:,0]>=0)&(p[:,0]<w)&(p[:,1]>=0)&(p[:,1]<h)).all():raise ValueError('Coordinates outside original image: '+key)
        if state in ('unannotated','occluded','out_of_frame','not_visible','not_applicable') and pixels:
            raise ValueError('Absent landmarks must not contain invented coordinates: '+key)
        if state=='not_applicable' and not feature.get('reason','').strip():
            raise ValueError('Not applicable needs a physical reason, not just absence from the frame: '+key)
        if state=='visible':
            if (kind=='point' and len(pixels)!=1) or (kind=='segment' and len(pixels)!=2) or (kind=='polyline' and len(pixels)<2):
                raise ValueError('Incomplete visible geometry: '+key)
        if state!='unannotated':annotated.append(feature)
    if doc['review_status'] in ('reviewed','verified'):
        if not annotated or not doc.get('reviewer') or not all(f['confirmed'] for f in annotated):
            raise ValueError('Review requires a reviewer and explicit confirmation of every annotated feature; unannotated IDs may remain empty.')
    o=doc['orientation']
    if o.get('visible_end') not in ('unknown','end_0','end_1','both'):raise ValueError('Invalid visible end.')
    if o.get('confirmed') and (not o.get('end_0_anchor') or not o.get('side_0_anchor') or o['visible_end']=='unknown'):
        raise ValueError('Confirmed orientation requires stable physical anchors and a visible-end selection.')
    if doc['review_status']=='verified' and not o.get('confirmed'):raise ValueError('Verify physical orientation before marking the document verified.')
    if doc['court']['dimensions_status'] not in ('unverified','verified'):raise ValueError('Invalid court-dimension status.')
    if doc['court']['dimensions_status']=='verified' and (doc['court']['standard']=='unknown' or not doc['court'].get('evidence')):
        raise ValueError('Verified court dimensions need a declared standard and venue-specific evidence.')
    if doc['court']['dimensions_status']=='verified':
        declared=template(doc['court']['standard'],dimensions=doc['court'].get('dimensions_m'),evidence=doc['court']['evidence'])
        if doc['court'].get('dimensions_m')!=declared['dimensions_m']:
            raise ValueError('Verified dimensions must be explicitly recorded and consistent with the declared standard.')
    if check_image:
        image=read_image(im['path'])
        if image.shape[:2]!=(h,w) or digest(im['path'])!=im['sha256']:raise ValueError('Image identity/resolution changed.')
    return True

class Editor:
    """Undo preserves native coordinates; editing always clears review approval."""
    def __init__(self,doc):self.document=deepcopy(doc);self.history=[]
    def change(self,key,pixels,state='visible',origin='manual',reason=''):
        if key not in FEATURES:raise ValueError('Unknown feature ID.')
        candidate=deepcopy(self.document)
        candidate['features'][key]=dict(pixels=deepcopy(pixels),state=state,confirmed=False,origin=origin)
        if reason:candidate['features'][key]['reason']=reason
        candidate['review_status']='draft'
        validate(candidate)
        self.history.append(deepcopy(self.document));self.document=candidate
    def confirm(self,key):
        if self.document['features'][key]['state']=='unannotated':raise ValueError('Nothing to confirm.')
        self.history.append(deepcopy(self.document))
        self.document['features'][key]['confirmed']=True;self.document['review_status']='draft'
    def undo(self):
        if self.history:self.document=self.history.pop()

def project(points,H):
    p=np.asarray(points,float).reshape(-1,2);q=np.c_[p,np.ones(len(p))]@np.asarray(H).T
    if not np.isfinite(q).all() or np.any(abs(q[:,2])<1e-10):raise ValueError('Projection reaches the horizon or infinity.')
    return q[:,:2]/q[:,2,None]

def fit_homography(court_xy,image_xy,*,image_size,threshold_px=4.,min_inlier_ratio=.6):
    """Fit court -> image so RANSAC uses native PIXEL units, then invert."""
    src,dst=np.asarray(court_xy,float),np.asarray(image_xy,float)
    if src.shape!=dst.shape or src.ndim!=2 or src.shape[1]!=2 or len(src)<4 or not np.isfinite([src,dst]).all():
        raise ValueError('At least four finite paired planar points required.')
    w,h=image_size
    if not ((dst[:,0]>=0)&(dst[:,0]<w)&(dst[:,1]>=0)&(dst[:,1]<h)).all():raise ValueError('Image points out of bounds.')
    for points in (src,dst):
        if len(np.unique(points,axis=0))!=len(points):raise ValueError('Duplicate correspondences.')
        centered=points-points.mean(0)
        singular=np.linalg.svd(centered,compute_uv=False)
        if singular[1]/max(singular[0],1e-12)<.01:raise ValueError('Collinear or poorly distributed correspondences.')
    hull=cv2.convexHull(dst.astype(np.float32))
    coverage=float(cv2.contourArea(hull)/(w*h))
    if coverage<.001:raise ValueError('Point coverage is too small for stable calibration.')
    cv2.setRNGSeed(42)
    H,mask=cv2.findHomography(src,dst,cv2.RANSAC,threshold_px,maxIters=5000,confidence=.999)
    if H is None or not np.isfinite(H).all() or np.linalg.matrix_rank(H)<3:raise ValueError('Homography is singular.')
    inliers=mask.ravel().astype(bool)
    if inliers.sum()<4 or inliers.mean()<min_inlier_ratio:raise ValueError('Insufficient RANSAC consensus.')
    # Rank eight is needed even when neither complete set is globally collinear.
    a=src[inliers];b=dst[inliers]
    a=(a-a.mean(0))/max(np.std(a),1e-9);b=(b-b.mean(0))/max(np.std(b),1e-9)
    design=[]
    for (x,y),(u,v) in zip(a,b):
        design.extend([[-x,-y,-1,0,0,0,u*x,u*y,u],[0,0,0,-x,-y,-1,v*x,v*y,v]])
    sv=np.linalg.svd(np.asarray(design),compute_uv=False)
    rank_condition=float(sv[0]/max(sv[7],1e-15))
    if rank_condition>1e7:raise ValueError('Degenerate correspondence configuration.')
    poles=np.c_[src[inliers],np.ones(inliers.sum())]@H[2]
    if poles.min()*poles.max()<=0:raise ValueError('Projective horizon crosses the support region.')
    errors=np.linalg.norm(project(src,H)-dst,axis=1)
    if errors[inliers].max()>threshold_px*1.5:raise ValueError('Reprojection residual exceeds the accepted threshold.')
    return dict(H_court_to_image=H.tolist(),H_image_to_court=np.linalg.inv(H).tolist(),
        errors_px=errors.tolist(),inliers=inliers.tolist(),inlier_count=int(inliers.sum()),
        total_points=len(src),mean_inlier_error_px=float(errors[inliers].mean()),
        max_inlier_error_px=float(errors[inliers].max()),image_hull_fraction=coverage,
        normalized_design_condition=rank_condition,
        quality='minimal_four_point_fit' if inliers.sum()==4 else 'redundant_consensus_fit',
        warning='Fit residual is not independent accuracy; four-point fits have no redundancy. Extrapolation and physical accuracy require independent evidence.')

def calibrate(doc,t,*,threshold_px=4.):
    validate(doc,check_image=True)
    expected=template(t['template_id'],dimensions=t.get('dimensions_m'),evidence=t.get('evidence'))
    if t!=expected:raise ValueError('Template geometry differs from its declared dimension definition.')
    if doc['review_status'] not in ('reviewed','verified') or not doc['orientation']['confirmed']:
        raise ValueError('Setup required: human-reviewed labels and confirmed physical orientation.')
    if not t['dimensions_verified'] or doc['court']['dimensions_status']!='verified':
        raise ValueError('Setup required: verify this court\'s physical dimensions; an official template alone is insufficient.')
    if doc['court']['standard']!=t['template_id'] or doc['marking_convention']!=t['marking_convention']:
        raise ValueError('Template identity or marking-edge convention mismatch.')
    if doc['court'].get('dimensions_m')!=t['dimensions_m']:
        raise ValueError('Verified venue dimensions do not match the selected template.')
    keys=[k for k,f in doc['features'].items() if FEATURES[k]['planar'] and FEATURES[k]['kind']=='point'
          and f['state']=='visible' and f['confirmed'] and k in t['points']]
    result=fit_homography([t['points'][k] for k in keys],[doc['features'][k]['pixels'][0] for k in keys],
        image_size=(doc['image']['width'],doc['image']['height']),threshold_px=threshold_px)
    result.update(ids=keys,template_id=t['template_id'],court_id=doc['image']['court_id'],
                  image_sha256=doc['image']['sha256'],units=t['units'],court_evidence=doc['court']['evidence'])
    return result

def overlay(image,t,result):
    out=image.copy();height,width=out.shape[:2]
    H=result['H_court_to_image']
    for key,line in t['curves'].items():
        try:pts=project(line,H)
        except ValueError:continue
        for a,b in zip(pts[:-1],pts[1:]):
            if np.max(np.abs([a,b]))>1e7:continue
            ok,p,q=cv2.clipLine((0,0,width,height),tuple(np.round(a).astype(int)),tuple(np.round(b).astype(int)))
            if ok:cv2.line(out,p,q,(40,230,230),max(1,width//1200),cv2.LINE_AA)
    return out

def point_line_residuals(doc,t,result):
    """Separate manually annotated curves can check the point-derived fit.

    Polyline vertices are NOT arbitrary point correspondences in DLT.
    """
    report={}
    for key,f in doc['features'].items():
        if f['state']!='visible' or not f['confirmed'] or key not in t['curves']:continue
        poly=project(t['curves'][key],result['H_court_to_image'])
        residuals=[]
        for p in np.asarray(f['pixels']):
            a,b=poly[:-1],poly[1:];v=b-a
            ratio=np.clip(((p-a)*v).sum(1)/np.maximum((v*v).sum(1),1e-12),0,1)
            residuals.append(float(np.linalg.norm(p-(a+ratio[:,None]*v),axis=1).min()))
        report[key]=dict(mean_px=float(np.mean(residuals)),max_px=max(residuals),vertices=len(residuals))
    return report
