"""Shared guarded floor-plane tracker, extracted unchanged from the successful baseline.

Native/working pixel grids are explicit. Failure latches until a new reviewed
keyframe creates a new tracker; an old matrix is never a current valid estimate.
"""
from dataclasses import dataclass
import cv2
import numpy as np

NAMES = ["paint_baseline.side_0", "paint_baseline.side_1",
         "paint_freethrow.side_0", "paint_freethrow.side_1"]
LOCAL = np.float64([[0, 0], [1, 0], [0, 1], [1, 1]])

def project(points,H):
    return cv2.perspectiveTransform(np.asarray(points,np.float64).reshape(-1,1,2),H)[:,0]

def polygon_valid(H,points,min_area=1.):
    if H is None or not np.isfinite(H).all() or abs(np.linalg.det(H))<1e-12:return False,'singular_or_nonfinite'
    d=np.c_[points,np.ones(len(points))]@H[2]
    if np.min(d)*np.max(d)<=0 or np.min(abs(d))<1e-9:return False,'horizon_crosses_roi'
    p=project(points,H).astype(np.float32)
    if not np.isfinite(p).all() or not cv2.isContourConvex(p) or abs(cv2.contourArea(p))<min_area:return False,'degenerate_quad'
    return True,None

@dataclass(frozen=True)
class TrackerRules:
    min_inliers:int=25
    min_inlier_fraction:float=.65
    fb_limit:float=1.
    ransac_px:float=2.
    max_median_residual:float=1.
    min_hull_fraction:float=.01
    maximum_motion_fraction:float=.08
    area_min:float=.8
    area_max:float=1.25
    cut_sad:float=45.
    cut_histogram:float=.65

def cut_evidence(a,b):
    a=cv2.resize(a,(160,90));b=cv2.resize(b,(160,90))
    ha=cv2.calcHist([a],[0],None,[32],[0,256]);hb=cv2.calcHist([b],[0],None,[32],[0,256])
    cv2.normalize(ha,ha);cv2.normalize(hb,hb)
    return float(np.mean(abs(a.astype(float)-b))),float(cv2.compareHist(ha,hb,cv2.HISTCMP_BHATTACHARYYA))

def estimate_step(a,b,mask_a,mask_b,paint,rules=TrackerRules()):
    """Estimate previous->current without destination annotations; reject failures."""
    result=dict(accepted=False,reasons=[])
    if a.shape!=b.shape:return dict(result,reasons=['image_grid_changed'])
    sad,hist=cut_evidence(a,b);result.update(cut_sad=sad,cut_histogram=hist)
    if sad>rules.cut_sad or hist>rules.cut_histogram:return dict(result,reasons=['camera_cut_or_major_appearance_change'])
    roi=cv2.erode(mask_a,np.ones((23,23),np.uint8))
    pts=cv2.goodFeaturesToTrack(a,1200,.01,8,mask=roi,blockSize=7)
    if pts is None or len(pts)<rules.min_inliers:return dict(result,reasons=['insufficient_floor_features'])
    opts=dict(winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
    q,ok,_=cv2.calcOpticalFlowPyrLK(a,b,pts,None,**opts)
    if q is None:return dict(result,reasons=['forward_flow_failed'])
    safe=q.copy();bad=~np.isfinite(safe).all(axis=(1,2));safe[bad]=pts[bad]
    back,okb,_=cv2.calcOpticalFlowPyrLK(b,a,safe,None,**opts)
    if back is None:return dict(result,reasons=['reverse_flow_failed'])
    p=pts[:,0];q=q[:,0];fb=np.linalg.norm(back[:,0]-p,axis=1);h,w=a.shape
    current_roi=cv2.erode(mask_b,np.ones((23,23),np.uint8))
    keep=(ok.ravel()>0)&(okb.ravel()>0)&~bad&(fb<=rules.fb_limit)
    keep &= (q[:,0]>=12)&(q[:,0]<w-12)&(q[:,1]>=12)&(q[:,1]<h-12)
    for i in np.flatnonzero(keep):
        x,y=np.rint(q[i]).astype(int)
        if not current_roi[y,x]:keep[i]=False;continue
        patcha=cv2.getRectSubPix(a,(15,15),tuple(map(float,p[i]))).astype(float)
        patchb=cv2.getRectSubPix(b,(15,15),tuple(map(float,q[i]))).astype(float)
        patcha-=patcha.mean();patchb-=patchb.mean()
        corr=(patcha*patchb).sum()/max(1e-9,np.linalg.norm(patcha)*np.linalg.norm(patchb))
        if corr<.85:keep[i]=False
    p=p[keep];q=q[keep];result.update(detected=len(pts),flow_accepted=len(p),fb_median=float(np.median(fb[keep])) if keep.any() else None)
    if len(p)<rules.min_inliers+8:return dict(result,reasons=['insufficient_consistent_floor_tracks'])
    # Reserve 20% of tracks for a numerical check, never fit those to the transform.
    held=np.arange(len(p))%5==0
    cv2.setRNGSeed(4212);H,inliers=cv2.findHomography(p[~held],q[~held],cv2.RANSAC,rules.ransac_px,maxIters=2000,confidence=.995)
    if H is None or inliers is None:return dict(result,reasons=['homography_fit_failed'])
    inliers=inliers.ravel().astype(bool);pi=p[~held][inliers];qi=q[~held][inliers]
    valid,why=polygon_valid(H,paint,20)
    reasons=[] if valid else [why]
    pred=project(paint,H);res=np.linalg.norm(project(pi,H)-qi,axis=1);held_err=np.linalg.norm(project(p[held],H)-q[held],axis=1)
    support=float(cv2.contourArea(cv2.convexHull(pi))/(h*w))
    if len(pi)<rules.min_inliers or inliers.mean()<rules.min_inlier_fraction:reasons.append('weak_ransac_consensus')
    if support<rules.min_hull_fraction:reasons.append('insufficient_spatial_support')
    if np.median(res)>rules.max_median_residual:reasons.append('large_fit_residual')
    if np.median(held_err)>2 or np.mean(held_err<=3)<.8:reasons.append('reserved_track_check_failed')
    signed=cv2.contourArea(paint.astype(np.float32),oriented=True);newsigned=cv2.contourArea(pred.astype(np.float32),oriented=True)
    ratio=newsigned/signed
    if not rules.area_min<=ratio<=rules.area_max:reasons.append('area_or_orientation_jump')
    if np.max(np.linalg.norm(pred-paint,axis=1))>rules.maximum_motion_fraction*np.hypot(w,h):reasons.append('excessive_corner_motion')
    result.update(accepted=not reasons,reasons=reasons,H_previous_to_current=H.tolist(),inliers=len(pi),inlier_fraction=float(inliers.mean()),
        median_residual_px=float(np.median(res)),reserved_median_error_px=float(np.median(held_err)),reserved_within3=float(np.mean(held_err<=3)),
        support_area_fraction=support,paint_area_ratio=float(ratio))
    return result

class RegistrationTracker:
    def __init__(self,H_local_to_image,rules=TrackerRules()):
        valid,why=polygon_valid(H_local_to_image,LOCAL[[0,2,3,1]],20)
        if not valid:raise ValueError('Invalid manual initialization: '+why)
        self.H=H_local_to_image.copy();self.rules=rules;self.active=True

    def advance(self,previous,current,mask_previous,mask_current):
        if not self.active:return dict(accepted=False,reasons=['reinitialization_required'])
        paint=project(LOCAL[[0,2,3,1]],self.H)
        result=estimate_step(previous,current,mask_previous,mask_current,paint,self.rules)
        if result['accepted']:
            self.H=np.asarray(result['H_previous_to_current'])@self.H
            self.H/=self.H[2,2]
        else:self.active=False
        result['reinitialization_required']=not self.active
        return result

def floor_mask(shape,H,boxes):
    roi=project(np.float64([[-.45,.02],[1.45,.02],[1.45,1.8],[-.45,1.8]]),H)
    mask=np.zeros(shape[:2],np.uint8)
    if not np.isfinite(roi).all() or np.max(abs(roi))>1e6:return mask
    cv2.fillPoly(mask,[np.rint(roi).astype(np.int32)],255)
    for x0,y0,x1,y1 in boxes:
        # Extra support margin excludes bodies, feet and patch neighborhoods.
        cv2.rectangle(mask,(int(x0)-20,int(y0)-20),(int(x1)+20,int(y1)+25),0,-1)
    return mask
