"""Display-only adapter for the original tan/white basketball half court.

No historical calibration/camera alignment or metric projection is imported.
Template numbers describe drawing proportions, never surveyed venue geometry.
"""
from functools import lru_cache
from collections import Counter

import cv2
import numpy as np
from .diagnostics import display_position, frame_counts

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


def render_frame(frame, result, *, debug=False, trails=True, raw=False, shot_events=None):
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
    occupied=[];court_labels=[]
    for i,p in enumerate(result['players']):
        assoc=p.get('association',{});est=p.get('position_estimate',{})
        reliable=assoc.get('reliable',False)
        number=int(assoc['id'].rsplit(':T',1)[-1]) if reliable else i+1
        tag=assoc.get('label') or f'Player {number}' if reliable else f'Obs {i+1}'
        color=(palette[number-1] if number<=4 else tuple(int(c) for c in
            cv2.cvtColor(np.uint8([[[number*47%180,170,235]]]),cv2.COLOR_HSV2BGR)[0,0])) if reliable else (180,180,180)
        rejected=p['court_xy'] is None or not result['registration']['valid']
        suppressed=est.get('status')=='suppressed' and not raw
        if rejected:color=(110,110,180);counts['rejected']+=1
        elif suppressed:color=(65,190,245);counts['uncertain']+=1
        elif p['mapping_status']=='mapped_extrapolated':counts['extrapolated']+=1
        if p['xyxy'] is not None:
            a=source(p['xyxy'][:2]);b=source(p['xyxy'][2:])
            cv2.rectangle(panel,a,b,color,1,cv2.LINE_AA)
            text=tag+(' | unmapped' if rejected else ' | contact uncertain' if suppressed else '')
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
        xy=display_position(p,result,raw=raw)
        estimated=est.get('court_xy') is not None and not raw
        if xy is None:continue
        q=template.point(xy)
        if not (0<=q[0]<540 and 0<=q[1]<540):
            counts['off_template']+=1;continue  # omission, never edge-clamp
        if trails and estimated and reliable:
            points=np.array([template.point(t['court_xy']) for t in est.get('trail',[])],np.int32)
            if len(points)>1:cv2.polylines(court,[points],False,color,2,cv2.LINE_AA)
        cv2.circle(court,q,8,color,-1 if estimated else 2,cv2.LINE_AA)
        cv2.circle(court,q,9,(245,245,245),1,cv2.LINE_AA)
        if p['mapping_status']=='mapped_extrapolated':cv2.circle(court,q,12,(50,80,135),1,cv2.LINE_AA)
        text=tag if reliable else tag+' raw'
        court_labels.append((q,text))
        if debug and estimated:
            cv2.drawMarker(court,template.point(p['court_xy']),(50,50,220),cv2.MARKER_CROSS,12,1)
    # Place captions after all markers, avoiding both other captions and dots.
    placed=[]
    for q,text in court_labels:
        tw,th=cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,.45,1)[0]
        for dy in [-12,24,-32,44,-52,64,-72,84]:
            found=False
            for dx in [16,-tw-16]:
                tx=max(5,min(q[0]+dx,535-tw));ty=max(th+5,min(q[1]+dy,530))
                rect=(tx-4,ty-th-5,tx+tw+4,ty+5)
                if any(rect[0]<r[2]+5 and rect[2]>r[0]-5 and rect[1]<r[3]+5 and rect[3]>r[1]-5 for r in placed):continue
                if any(rect[0]-12<p[0]<rect[2]+12 and rect[1]-12<p[1]<rect[3]+12 for p,_ in court_labels):continue
                found=True;break
            if found:break
        placed.append(rect)
        cv2.line(court,q,(tx,ty-th//2),(85,85,85),1,cv2.LINE_AA)
        cv2.rectangle(court,(rect[0],rect[1]),(rect[2],rect[3]),(230,235,242),-1)
        label(court,text,(tx,ty),(35,35,35),.45)
    if debug and result['registration']['valid']:
        points=np.array([source(p) for p in result['registration']['paint_corners']],np.int32)
        cv2.polylines(panel,[points[[0,2,3,1]]],True,(40,240,240),2)
    visible=[e for e in (shot_events or []) if e['outcome_frame'] is not None and e['outcome_frame']<=result['frame_index']]
    for event in visible:
        xy=event.get('release_court_xy')
        if xy is None:continue
        point=template.point(xy)
        if event['outcome']=='made':cv2.circle(court,point,16,(40,140,40),3,cv2.LINE_AA)
        elif event['outcome']=='missed':cv2.drawMarker(court,point,(40,40,210),cv2.MARKER_TILTED_CROSS,26,3)
        else:cv2.drawMarker(court,point,(50,170,220),cv2.MARKER_DIAMOND,24,2)
    panel[50:590,960:] = court
    if shot_events is not None:
        sc=Counter(e['outcome'] for e in visible)
        text=f"Shots baseline | MADE {sc['made']}  MISSED {sc['missed']}  UNKNOWN {sc['unknown']}"
        cv2.rectangle(panel,(8,558),(700,586),(35,29,23),-1)
        label(panel,text,(18,578),scale=.55)
    state='Tracking valid' if result['registration']['valid'] else 'Tracking stopped - recalibrate'
    stages=frame_counts(result,raw=raw)
    label(panel,f"{state} | Detected {stages['detector_post_nms']} | IDs {stages['associated']} | Mapped {stages['mapped']} | Rejected {stages['rejected']} | Shown {stages['court_markers']}",(18,614),scale=.51)
    label(panel,'Filled: estimate  Hollow: raw / ID pending  Ring: extrapolated | Uncertain contact: '+str(stages['contact_suppressed'])+' | Lost tracks: '+str(stages['lost_tracks']),(18,639),scale=.48)
    label(panel,'Illustrative template - dimensions unverified',(978,611),scale=.48)
    label(panel,'Unitless paint coordinates; no metric distances',(978,635),scale=.46)
    if counts['off_template']:label(panel,f"Outside display: {counts['off_template']}",(750,583),scale=.45)
    return panel
