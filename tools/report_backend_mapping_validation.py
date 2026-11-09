"""Read saved actual HTTP results and render quantitative, non-metric mapping QA.

No player ground truth is created. All coordinates below are predictions or
mathematical consistency checks, not independently verified player accuracy.
"""
import argparse
from collections import Counter
import hashlib
import html
import json
from pathlib import Path

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
LOCAL=np.array([[0,0],[1,0],[0,1],[1,1]],float)
NAMES=['paint_baseline.side_0','paint_baseline.side_1','paint_freethrow.side_0','paint_freethrow.side_1']


def save(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')


def transform(H,points):
    points=np.asarray(points,float).reshape(-1,2)
    homogeneous=np.column_stack([points,np.ones(len(points))])@H.T
    return homogeneous[:,:2]/homogeneous[:,2,None]


def stats(values):
    a=np.array(values,float)
    return dict(min=float(a.min()),median=float(np.median(a)),max=float(a.max()))


def measure(rows):
    records=[]; inverse=[];anchors=[];roundtrips=[];foot_errors=[];xy_errors=[]
    for row in rows:
        reg=row['registration'];H=np.array(reg['H_image_to_local']);G=np.array(reg['H_local_to_image'])
        identity=H@G;identity/=identity[2,2];inverse.append(float(abs(identity-np.eye(3)).max()))
        corners=np.array(reg['paint_corners'])
        anchors.append(float(abs(transform(H,corners)-LOCAL).max()))
        for index,p in enumerate(row['players']):
            box=np.array(p['xyxy']);foot=np.array(p['footpoint']);xy=transform(H,[foot])[0]
            expected_foot=np.array([(box[0]+box[2])/2,box[3]])
            foot_errors.append(float(np.linalg.norm(foot-expected_foot)))
            signed=cv2.pointPolygonTest(corners[[0,2,3,1]].astype(np.float32),tuple(foot),True)
            delta=xy-np.clip(xy,0,1)
            # The clipped value is ONLY the nearest boundary used for distance;
            # output player coordinates are never clipped or replaced.
            vector=H[2];horizon_distance=abs(vector@np.r_[foot,1])/np.linalg.norm(vector[:2])
            record=dict(frame=row['frame_index'],detection_index=index,status=p['mapping_status'],
                xyxy=p['xyxy'],footpoint=p['footpoint'],court_xy=p['court_xy'],confidence=p['confidence'],
                reasons=p['reasons'],signed_native_pixel_distance_to_paint=float(signed),
                denominator_horizon_distance_native_px=float(horizon_distance),
                sensitivity_local=p['uncertainty']['sensitivity_radius_local'])
            if p['court_xy'] is not None:
                xy_errors.append(float(np.linalg.norm(xy-p['court_xy'])))
                roundtrips.append(float(np.linalg.norm(transform(G,[p['court_xy']])[0]-foot)))
                record.update(u=float(xy[0]),v=float(xy[1]),outside_paint_du=float(delta[0]),
                    outside_paint_dv=float(delta[1]),distance_to_unit_rectangle=float(np.linalg.norm(delta)))
            records.append(record)
    accepted=[p for p in records if p['court_xy'] is not None];rejected=[p for p in records if p['court_xy'] is None]
    summary=dict(observations=len(records),mapping_status_counts=dict(Counter(p['status'] for p in records)),
        no_unique_player_count=True,accepted_u=stats([p['u'] for p in accepted]),accepted_v=stats([p['v'] for p in accepted]),
        beyond_freethrow_v=stats([p['outside_paint_dv'] for p in accepted]),
        accepted_native_pixels_outside_paint=stats([-p['signed_native_pixel_distance_to_paint'] for p in accepted]),
        accepted_2px_perturbation_sensitivity=stats([p['sensitivity_local'] for p in accepted]),
        rejected_2px_perturbation_sensitivity=stats([p['sensitivity_local'] for p in rejected]),
        rejected_distance_to_projective_horizon_native_px=stats([p['denominator_horizon_distance_native_px'] for p in rejected]),
        rejected_frames=[p['frame'] for p in rejected],
        all_accepted_beyond_freethrow_within_sides=all(0<=p['u']<=1 and p['v']>1 for p in accepted),
        all_accepted_inside_documented_local_support=all(-.45<=p['u']<=1.45 and 0<=p['v']<=1.8 for p in accepted),
        no_accepted_coordinate_clipping=max(xy_errors)<1e-10,
        maximum_inverse_matrix_residual=max(inverse),maximum_named_corner_local_residual=max(anchors),
        maximum_native_footpoint_roundtrip_error_px=max(roundtrips),maximum_bottom_center_error_px=max(foot_errors),
        maximum_returned_coordinate_error_local=max(xy_errors),independent_player_accuracy='NOT MEASURED: no independent player ground truth',
        distance_units='Local projective u/v; neither metres nor Euclidean physical court distances',
        physical_orientation='side_0=foreground; side_1=background wall/greenery; u increases toward physical side_1, not fixed screen right')
    return records,summary


def text(im,message,pos,color=(230,230,230),size=.55,thickness=1):
    cv2.putText(im,message,pos,cv2.FONT_HERSHEY_SIMPLEX,size,color,thickness,cv2.LINE_AA)


def visualization(frame,row,records):
    native_h,native_w=frame.shape[:2]
    # 1280px image + 640px local plot, separate caption band.
    canvas=np.full((940,1920,3),(28,30,34),np.uint8)
    left=cv2.resize(frame,(1280,720),interpolation=cv2.INTER_AREA)
    scale=np.array([1280/native_w,720/native_h]);corners=np.array(row['registration']['paint_corners'])*scale
    yellow=(60,240,240);orange=(40,180,255);red=(55,55,255);green=(70,230,90)
    cv2.polylines(left,[np.rint(corners[[0,2,3,1]]).astype(np.int32)],True,yellow,2,cv2.LINE_AA)
    for tag,point in zip(['B0','B1','F0','F1'],corners):
        xy=tuple(np.rint(point).astype(int));cv2.circle(left,xy,5,yellow,-1)
        text(left,tag,(xy[0]+8,xy[1]+18),yellow,.65,2)
    matching=[r for r in records if r['frame']==row['frame_index']]
    for p in matching:
        accepted=p['court_xy'] is not None
        color=orange if accepted else red
        box=np.rint(np.array(p['xyxy'])*np.tile(scale,2)).astype(int)
        cv2.rectangle(left,tuple(box[:2]),tuple(box[2:]),color,2)
        xy=tuple(np.rint(np.array(p['footpoint'])*scale).astype(int))
        if accepted: cv2.circle(left,xy,8,color,2,cv2.LINE_AA)
        else: cv2.drawMarker(left,xy,color,cv2.MARKER_TILTED_CROSS,18,3,cv2.LINE_AA)
        text(left,f"d{p['detection_index']} {'EXTRAPOLATED' if accepted else 'REJECTED'}",
             (max(2,min(box[0],1020)),max(24,box[1]-12)),color,.52,2)
    canvas[60:780,:1280]=left
    text(canvas,f"IMG_3110 frame {row['frame_index']} | {row['registration']['status']} | native {native_w}x{native_h}",(20,32),size=.75,thickness=2)
    text(canvas,'UNIT PAINT - NOT A METRIC COURT',(1300,32),size=.63,thickness=2)
    def plot(uv):
        return tuple(np.rint([1390+220*uv[0],650-300*uv[1]]).astype(int))
    cv2.rectangle(canvas,plot([0,1]),plot([1,0]),(70,62,38),-1)
    cv2.rectangle(canvas,plot([0,1]),plot([1,0]),yellow,2)
    # Render support boundary without forcing extrapolated coordinates into paint.
    cv2.rectangle(canvas,plot([-.45,1.8]),plot([1.45,0]),(90,95,100),1)
    for v in [0,.5,1,1.5]:
        y=plot([0,v])[1];text(canvas,f'v={v:g}',(1290,y+5),size=.5)
    for u in [0,.5,1]:text(canvas,f'u={u:g}',(plot([u,0])[0]-15,675),size=.5)
    text(canvas,'B0 side_0 foreground',(1315,708),yellow,.49)
    text(canvas,'B1 side_1 wall / greenery',(1575,708),yellow,.49)
    text(canvas,'F0',(plot([0,1])[0]-28,plot([0,1])[1]+20),yellow,.52)
    text(canvas,'F1',(plot([1,1])[0]+8,plot([1,1])[1]+20),yellow,.52)
    text(canvas,'free-throw edge v=1',(1394,plot([0,1])[1]+45),yellow,.47)
    text(canvas,'baseline v=0',(1415,625),yellow,.49)
    for p in matching:
        if p['court_xy'] is not None:
            xy=plot(p['court_xy']);near=plot([p['u'],1])
            cv2.line(canvas,xy,near,orange,2,cv2.LINE_AA)
            cv2.circle(canvas,xy,8,orange,2,cv2.LINE_AA)
            text(canvas,f"d{p['detection_index']} ({p['u']:.3f}, {p['v']:.3f})",(xy[0]+14,xy[1]-10),orange,.48,2)
        else:
            cv2.drawMarker(canvas,(1320,90),red,cv2.MARKER_TILTED_CROSS,18,3)
            text(canvas,f"d{p['detection_index']}: null - no court dot",(1340,96),red,.55,2)
    for j,p in enumerate(matching):
        message=(f"d{p['detection_index']} | bbox foot=({p['footpoint'][0]:.1f}, {p['footpoint'][1]:.1f}) | "
                 + (f"v beyond FT={p['outside_paint_dv']:.3f}; outside paint={-p['signed_native_pixel_distance_to_paint']:.1f} native px"
                    if p['court_xy'] is not None else f"REJECTED: {','.join(p['reasons'])}; 2px sensitivity={p['sensitivity_local']:.2f} local units"))
        text(canvas,message,(20,814+j*28),orange if p['court_xy'] is not None else red,.61)
    text(canvas,'Orange circle = accepted extrapolation; red X = rejected. d0/d1 are frame-local detection indices.',(20,892),size=.62)
    text(canvas,'Four paint corners are calibration/tracking references. Player ground-truth positions are NOT available.',(20,922),size=.6)
    return canvas


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve()
    rows=json.loads((out/'court_a_frame_results.json').read_text())
    records,summary=measure(rows)
    old=[json.loads(s) for s in (ROOT/'outputs/backend_mvp_20261110/demo/frame_results.jsonl').read_text().splitlines()]
    summary['previous_demo_match']=dict(same_detection_counts=all(len(a['players'])==len(b['players']) for a,b in zip(old,rows)),
        same_mapping_statuses=all([p['mapping_status'] for p in a['players']]==[p['mapping_status'] for p in b['players']] for a,b in zip(old,rows)),
        maximum_tracked_corner_change_px=max(float(abs(np.array(a['registration']['paint_corners'])-b['registration']['paint_corners']).max()) for a,b in zip(old,rows)))
    save(out/'mapping_observations.json',records);save(out/'mapping_quality.json',summary)
    extreme=max((p for p in records if p['court_xy'] is not None),key=lambda p:p['distance_to_unit_rectangle'])['frame']
    frames=sorted(set([0,43,60,118,150,extreme]));summary['visualized_frames']=frames
    save(out/'mapping_quality.json',summary)
    visuals=out/'visuals';visuals.mkdir(exist_ok=False)
    cap=cv2.VideoCapture(str(ROOT/'data/videos/IMG_3110.MOV'));panels=[]
    for index in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,frame=cap.read()
        if not ok:raise RuntimeError('Cannot decode authorized Court A frame '+str(index))
        im=visualization(frame,rows[index],records)
        cv2.imwrite(str(visuals/f'frame_{index:03d}_mapping.png'),im)
        panels.append(cv2.resize(im,(960,470),interpolation=cv2.INTER_AREA))
        if index in [43,118]:
            # Native-pixel evidence crops, including shoes and tiny background people.
            for p in (r for r in records if r['frame']==index):
                x1,y1,x2,y2=np.rint(p['xyxy']).astype(int)
                x0,y0=max(0,x1-100),max(0,y1-80);xr,yr=min(frame.shape[1],x2+100),min(frame.shape[0],y2+100)
                crop=frame[y0:yr,x0:xr].copy();foot=np.array(p['footpoint'])-[x0,y0]
                color=(40,180,255) if p['court_xy'] is not None else (55,55,255)
                cv2.drawMarker(crop,tuple(np.rint(foot).astype(int)),color,cv2.MARKER_TILTED_CROSS,18,2)
                cv2.imwrite(str(visuals/f'frame_{index:03d}_d{p["detection_index"]}_native_crop.png'),crop)
    cap.release()
    if len(panels)%2:panels.append(np.zeros_like(panels[0]))
    sheet=np.vstack([np.hstack(panels[i:i+2]) for i in range(0,len(panels),2)])
    cv2.imwrite(str(out/'mapping_contact_sheet.jpg'),sheet)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
