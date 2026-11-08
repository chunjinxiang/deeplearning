"""Classical-CV proposals only. No learned models, downloads or verified outputs."""
import cv2
import numpy as np

def edge_segments(image,limit=40):
    """Image appearance does not establish which detected edge is a court line."""
    h,w=image.shape[:2];scale=min(1.,960/w)
    small=cv2.resize(image,(round(w*scale),round(h*scale)))
    edges=cv2.Canny(cv2.cvtColor(small,cv2.COLOR_BGR2GRAY),70,160)
    lines=cv2.HoughLinesP(edges,1,np.pi/180,60,minLineLength=60,maxLineGap=12)
    if lines is None:return []
    lines=sorted(lines[:,0],key=lambda l:-np.linalg.norm(l[:2]-l[2:]))[:limit]
    return [dict(kind='segment',pixels=(np.asarray(l).reshape(2,2)/scale).tolist(),state='visible',
        origin='opencv_edge_hough',description='Unassigned edge; may be an arc, roof, player or unrelated marking.',confirmed=False) for l in lines]

def mask_vertices(mask,image_shape,*,mask_type,foreground_value):
    if mask_type!='filled_paint':raise ValueError('Polygon corners require a filled-paint mask, not an explicit-line mask.')
    if mask.shape!=tuple(image_shape[:2]):raise ValueError('Mask/image grids differ; do not silently resize.')
    binary=np.uint8(mask==foreground_value)*255
    contours,_=cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    out=[]
    for c in sorted(contours,key=cv2.contourArea,reverse=True)[:2]:
        if cv2.contourArea(c)<100:continue
        p=cv2.approxPolyDP(c,.02*cv2.arcLength(c,True),True).reshape(-1,2)
        for xy in p:
            # Border vertices often come from clipping, not physical corners.
            if min(xy)<2 or xy[0]>=mask.shape[1]-2 or xy[1]>=mask.shape[0]-2:continue
            out.append(dict(kind='point',pixels=[xy.astype(float).tolist()],state='uncertain',
                origin='filled_paint_contour',description='Unassigned contour vertex; physical identity and visibility require review.',confirmed=False))
    return out

def flow_points(previous,current,points,*,same_recording,forward_backward_px=1.5):
    if not same_recording:raise ValueError('Propagation requires the same recording, not just the same court.')
    if previous.shape!=current.shape:raise ValueError('Frame grids must match.')
    if not points:return []
    a=cv2.cvtColor(previous,cv2.COLOR_BGR2GRAY);b=cv2.cvtColor(current,cv2.COLOR_BGR2GRAY)
    p=np.float32(points).reshape(-1,1,2)
    q,ok,_=cv2.calcOpticalFlowPyrLK(a,b,p,None)
    if q is None:return []
    back,ok2,_=cv2.calcOpticalFlowPyrLK(b,a,q,None)
    if back is None:return []
    result=[];h,w=previous.shape[:2]
    for i,(point,status,status2) in enumerate(zip(q[:,0],ok[:,0],ok2[:,0])):
        error=float(np.linalg.norm(back[i,0]-p[i,0]))
        if status and status2 and error<=forward_backward_px and 0<=point[0]<w and 0<=point[1]<h:
            result.append(dict(kind='point',pixels=[point.astype(float).tolist()],state='uncertain',
                origin='lk_forward_backward',source_point_index=i,fb_error_px=error,confirmed=False,
                description='Tracked proposal only; motion consistency does not verify court identity or occlusion.'))
    return result
