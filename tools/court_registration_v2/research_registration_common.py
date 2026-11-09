"""Isolated research baseline utilities. No annotation or pipeline writes."""
from pathlib import Path
import hashlib
import json
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'outputs/court_registration_v2/research_registration_baseline_20261109'
OFFICIAL = OUT/'official'
NAMES = ['paint_baseline.side_0','paint_baseline.side_1','paint_freethrow.side_0','paint_freethrow.side_1']
LOCAL = np.float64([[0,0],[1,0],[0,1],[1,1]])
# Fixed once from the IMG_3110 venue convention: basket is end_0; foreground is side_0.
# Not selected by fitting/minimizing the target landmarks in any image.
KALI_PAINT = np.float64([[0,995],[0,505],[580,995],[580,505]])
ANNOTATIONS = ['img_7e6dd54e9e1526bb877c','phase3a_img3110_f000060','phase3a_img3110_f000150',
               'phase3a_all_angle2_2_f037588','phase3a_random_f000666']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')


def digest(path):
    with open(path,'rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def image(path):
    result=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
    if result is None:raise ValueError('Unreadable image '+str(path))
    return result


def save_image(path,im):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    ok,encoded=cv2.imencode(Path(path).suffix,im)
    if not ok:raise ValueError('Could not encode image')
    encoded.tofile(path)


def project(points,H):
    return cv2.perspectiveTransform(np.asarray(points,np.float64).reshape(-1,1,2),H)[:,0]


def court_a():
    result=[]
    for name in ANNOTATIONS:
        path=ROOT/'data/court_registration_v2/annotations'/f'{name}.json';doc=read(path)
        assert doc['review_status']=='reviewed' and doc['reviewer'] and doc['orientation']['confirmed']
        assert doc['court']['dimensions_status']=='unverified' and doc['court']['dimensions_m'] is None
        pts=[]
        for role in NAMES:
            f=doc['features']['end_0.'+role]
            assert f['state']=='visible' and f['confirmed'] and len(f['pixels'])==1
            pts.append(f['pixels'][0])
        assert digest(ROOT/doc['image']['path'])==doc['image']['sha256']
        result.append(dict(id=name,annotation=str(path),document=doc,image_path=str(ROOT/doc['image']['path']),gt=pts))
    return result


def metrics(pred,gt,shape):
    error=np.linalg.norm(np.asarray(pred)-gt,axis=1);diagonal=np.hypot(shape[1],shape[0])
    return dict(mean_error_px=float(error.mean()),nme=float(error.mean()/diagonal),
        per_corner_error_px=error.tolist(),pck1=float(np.mean(error<=.01*diagonal)),
        pck5=float(np.mean(error<=.05*diagonal)),all_four_pck1=bool(np.all(error<=.01*diagonal)),
        all_four_pck5=bool(np.all(error<=.05*diagonal)))


def polygon_valid(H,points,min_area=1.):
    if H is None or not np.isfinite(H).all() or abs(np.linalg.det(H))<1e-12:return False,'singular_or_nonfinite'
    d=np.c_[points,np.ones(len(points))]@H[2]
    if np.min(d)*np.max(d)<=0 or np.min(abs(d))<1e-9:return False,'horizon_crosses_roi'
    p=project(points,H).astype(np.float32)
    if not np.isfinite(p).all() or not cv2.isContourConvex(p) or abs(cv2.contourArea(p))<min_area:return False,'degenerate_quad'
    return True,None


def draw_polyline(canvas,pts,color,thickness=2):
    h,w=canvas.shape[:2]
    for a,b in zip(pts[:-1],pts[1:]):
        if not np.isfinite([a,b]).all() or max(np.max(abs(a)),np.max(abs(b)))>1e7:continue
        visible,p,q=cv2.clipLine((0,0,w,h),tuple(np.rint(a).astype(int)),tuple(np.rint(b).astype(int)))
        if visible:cv2.line(canvas,p,q,color,thickness,cv2.LINE_AA)


def overlay(im,pred,gt,title,path,curves=()):
    canvas=im.copy();scale=max(1,im.shape[1]/1920);thick=max(2,round(2*scale))
    for p in curves:draw_polyline(canvas,p,(255,110,40),thick)
    for i,point in enumerate(gt):
        x,y=np.rint(point).astype(int);cv2.circle(canvas,(x,y),round(10*scale),(60,255,60),thick)
        cv2.putText(canvas,'GT '+NAMES[i],(x+10,y+30),cv2.FONT_HERSHEY_SIMPLEX,.55*scale,(60,255,60),thick)
    if pred is not None:
        for i,point in enumerate(pred):
            if not np.isfinite(point).all() or np.max(abs(point))>1e6:continue
            x,y=np.rint(point).astype(int)
            if 0<=x<im.shape[1] and 0<=y<im.shape[0]:
                cv2.drawMarker(canvas,(x,y),(20,40,255),cv2.MARKER_CROSS,round(22*scale),thick)
                cv2.putText(canvas,str(i),(x+12,y-12),cv2.FONT_HERSHEY_SIMPLEX,.8*scale,(20,40,255),thick)
    header=np.full((round(85*scale),im.shape[1],3),25,np.uint8)
    cv2.putText(header,title,(20,round(32*scale)),cv2.FONT_HERSHEY_SIMPLEX,.7*scale,(255,255,255),thick)
    cv2.putText(header,'Green: independently reviewed GT | red: predicted paint corners | blue: projected template',(20,round(65*scale)),cv2.FONT_HERSHEY_SIMPLEX,.55*scale,(210,210,210),thick)
    save_image(path,np.vstack([header,canvas]))


def template_curves():
    curves=[]
    for xsign,xoff in [(1,0),(-1,2800)]:
        def cvt(p):
            p=np.asarray(p,float);return np.c_[xoff+xsign*p[:,0],p[:,1]]
        curves += [cvt([[0,0],[1400,0],[1400,1500],[0,1500],[0,0]]),
                   cvt([[0,505],[580,505],[580,995],[0,995]])]
        # Exact publisher template geometry, in centimetres; never assigned to Court A as measured dimensions.
        angle=np.arcsin(660/675);a=np.linspace(-angle,angle,150)
        arc=np.c_[157.5+675*np.cos(a),750+675*np.sin(a)]
        curves += [cvt(arc),cvt([[0,90],arc[0]]),cvt([arc[-1],[0,1410]])]
        a=np.linspace(-np.pi/2,np.pi/2,80)
        curves.append(cvt(np.c_[580+180*np.cos(a),750+180*np.sin(a)]))
    return curves
