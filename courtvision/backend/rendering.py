"""Display-only adapter for the original tan/white basketball half court.

No historical calibration/camera alignment or metric projection is imported.
Template numbers describe drawing proportions, never surveyed venue geometry.
"""
from functools import lru_cache
from collections import Counter

import cv2
import numpy as np

from courtvision.court_utils import (get_court_settings, draw_court_base,
    draw_paint_area, draw_three_point_line, draw_basket_details, style_court)

DISPLAY_TEMPLATE = dict(id='illustrative_half_court_v1', physical_geometry_verified=False,
    input_coordinates='local_paint_unit_v1', units='display_template_only',
    transform='x=5.05+4.9*u; y=5.8*v', side_0='display left only',
    warning='Illustrative court template; venue dimensions unverified. No metres, speeds or distances.')


def template_xy(local):
    """Never clip extrapolated coordinates, and never return as inference data."""
    u, v = local
    return np.array([5.05+4.9*u, 5.8*v])


class CourtTemplate:
    def __init__(self):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.patches import Arc
        figure = Figure(figsize=(5.4,5.4), dpi=100)
        FigureCanvasAgg(figure)
        ax = figure.add_axes([.035,.035,.93,.93])
        court = get_court_settings()
        for draw in (draw_court_base, draw_paint_area, draw_three_point_line,
                     draw_basket_details, style_court):
            draw(ax, court)
        # Retain original design; complete the illustrative free-throw circle.
        ax.add_patch(Arc((7.5,5.8),3.6,3.6,theta1=180,theta2=360,
                         color='white',linewidth=1.5,linestyle='dashed'))
        ax.set_title('');ax.set_xlabel('');ax.set_ylabel('')
        figure.set_facecolor('#18232b')
        figure.canvas.draw()
        self.image = cv2.cvtColor(np.asarray(figure.canvas.buffer_rgba())[:,:,:3], cv2.COLOR_RGB2BGR)
        self.origin = ax.transData.transform((0,0))
        self.scale = ax.transData.transform((1,1))-self.origin

    def point(self, local):
        p = self.origin+self.scale*template_xy(local)
        return tuple(np.rint([p[0],540-p[1]]).astype(int))


@lru_cache(maxsize=1)
def court_template():
    return CourtTemplate()


def label(image, text, xy, color=(235,240,244), scale=.55):
    cv2.putText(image,text,xy,cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)


def render_frame(frame, result, *, debug=False, trails=True, raw=False):
    """Stateless rendering from a saved frame-result; inspection and MP4 agree."""
    panel = np.full((650,1500,3),(43,35,24),np.uint8)
    h,w = frame.shape[:2];scale=min(960/w,540/h)
    dw,dh = round(w*scale),round(h*scale);ox,oy=(960-dw)//2,50+(540-dh)//2
    panel[oy:oy+dh,ox:ox+dw] = cv2.resize(frame,(dw,dh),interpolation=cv2.INTER_AREA)
    template = court_template();court=template.image.copy()
    label(panel,'COURTVISION  |  Player mapping',(18,31),scale=.7)
    label(panel,f"Frame {result['frame_index']}  /  {result['timestamp_seconds']:.2f}s",(620,31))
    label(panel,'BASKETBALL HALF COURT',(980,28),scale=.65)
    def source(p):return tuple(np.rint(np.asarray(p)*scale+[ox,oy]).astype(int))
    palette=[(235,180,45),(95,220,105),(220,125,225),(80,170,250)]
    counts=Counter()
    occupied=[]
    for i,p in enumerate(result['players']):
        assoc=p.get('association',{});est=p.get('position_estimate',{})
        reliable=assoc.get('reliable',False)
        tag=assoc.get('id','').rsplit(':',1)[-1] if reliable else '?'
        color=palette[(int(tag[1:])-1)%len(palette)] if reliable else (180,180,180)
        rejected=p['court_xy'] is None or not result['registration']['valid']
        suppressed=est.get('status')=='suppressed' and not raw
        if rejected:color=(110,110,180);counts['rejected']+=1
        elif suppressed:color=(65,190,245);counts['uncertain']+=1
        elif p['mapping_status']=='mapped_extrapolated':counts['extrapolated']+=1
        if p['xyxy'] is not None:
            a=source(p['xyxy'][:2]);b=source(p['xyxy'][2:])
            cv2.rectangle(panel,a,b,color,1,cv2.LINE_AA)
            text='unmapped' if rejected else (tag+' | contact uncertain' if suppressed else tag)
            tw,th=cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,.5,1)[0]
            tx=max(ox,min(a[0],ox+dw-tw-8));ty=max(oy+th+8,a[1]-8)
            for _ in range(12):
                if not any(tx < x+w0 and tx+tw+8 > x and ty-th-5 < y+h0 and ty+4 > y
                           for x,y,w0,h0 in occupied):break
                ty+=th+10
            ty=min(oy+dh-5,ty)
            cv2.rectangle(panel,(tx-3,ty-th-5),(tx+tw+4,ty+4),(35,29,23),-1)
            occupied.append((tx-3,ty-th-5,tw+7,th+9))
            label(panel,text,(tx,ty),color,.5)
            if debug and p['footpoint'] is not None:
                cv2.drawMarker(panel,source(p['footpoint']),(60,60,255),cv2.MARKER_CROSS,12,2)
                label(panel,f"d{i} {p['confidence']:.2f}",(a[0],min(oy+dh-8,b[1]+17)),color,.45)
        if rejected or suppressed:
            continue
        xy=p['court_xy'] if raw else est.get('court_xy')
        estimated=xy is not None and not raw
        if xy is None:xy=p['court_xy']  # explicit hollow raw marker during association warmup
        q=template.point(xy)
        if not (0<=q[0]<540 and 0<=q[1]<540):
            counts['off_template']+=1;continue  # omission, never edge-clamp
        if trails and estimated and reliable:
            points=np.array([template.point(t['court_xy']) for t in est.get('trail',[])],np.int32)
            if len(points)>1:cv2.polylines(court,[points],False,color,2,cv2.LINE_AA)
        cv2.circle(court,q,8,color,-1 if estimated else 2,cv2.LINE_AA)
        cv2.circle(court,q,9,(245,245,245),1,cv2.LINE_AA)
        if p['mapping_status']=='mapped_extrapolated':cv2.circle(court,q,12,(50,80,135),1,cv2.LINE_AA)
        label(court,tag if estimated else '? raw',(q[0]+14,q[1]+4),(35,35,35),.5)
        if debug and estimated:
            cv2.drawMarker(court,template.point(p['court_xy']),(50,50,220),cv2.MARKER_CROSS,12,1)
    if debug and result['registration']['valid']:
        points=np.array([source(p) for p in result['registration']['paint_corners']],np.int32)
        cv2.polylines(panel,[points[[0,2,3,1]]],True,(40,240,240),2)
    panel[50:590,960:] = court
    state='Tracking valid' if result['registration']['valid'] else 'Tracking stopped - recalibrate'
    label(panel,f"{state}  |  Extrapolated {counts['extrapolated']}  |  Contact uncertain {counts['uncertain']}  |  Unmapped {counts['rejected']}",(18,614))
    label(panel,'Filled: temporal estimate   Hollow: raw / identity pending   Ring: extrapolated   Trails: continuous association only',(18,639),scale=.48)
    label(panel,'Illustrative template - dimensions unverified',(978,611),scale=.48)
    label(panel,'Unitless paint coordinates; no metric distances',(978,635),scale=.46)
    if counts['off_template']:label(panel,f"Outside display: {counts['off_template']}",(750,583),scale=.45)
    return panel
