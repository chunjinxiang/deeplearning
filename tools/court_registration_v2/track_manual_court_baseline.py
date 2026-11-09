"""Manual-keyframe, dimensionless court-plane tracking research baseline.

No model training or annotation writes. A failed track stays failed until a new
explicit reviewed keyframe initializes it. Only floor-plane features are fitted.
"""
from pathlib import Path
import sys
import time
import cv2
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.court_registration_v2.research_registration_common import *
from courtvision.court_registration_v2.video_tracking import (TrackerRules, cut_evidence, estimate_step, RegistrationTracker, floor_mask)
class PersonDetector:
    """Compatibility wrapper for the original research command."""
    def __init__(self):
        from courtvision.backend.detection import LocalYoloDetector
        self.detector=LocalYoloDetector(ROOT/'notebooks/analytics/yolo11n.pt',
            settings_directory=OUT/'video_tracking/yolo_settings')
        self.sha=self.detector.sha256
    def boxes(self,im):
        batch=self.detector.detect(im,0,0.)
        return np.array([d['xyxy'] for d in batch.detections],dtype=float).reshape(-1,4)
def mapped_scene(frame,H,frame_index,active,features):
    left=cv2.resize(frame,(960,540));right=np.full((540,540,3),25,np.uint8)
    if active:
        local_to_canvas=np.array([[250,0,145],[0,-280,430],[0,0,1.]],float)
        right=cv2.warpPerspective(frame,local_to_canvas@np.linalg.inv(H),(540,540))
        for pts in features:
            draw_polyline(left,project(pts,H)*[960/frame.shape[1],540/frame.shape[0]],(20,240,240),2)
            draw_polyline(right,project(pts,local_to_canvas),(20,240,240),2)
        cv2.putText(right,'Local paint coordinates: unitless',(10,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
        cv2.putText(right,'side_0 -> side_1; baseline v=0',(10,50),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
    cv2.putText(left,f'IMG_3110 frame {frame_index} | '+('TRACKING' if active else 'STOP: REINITIALIZE'),(15,30),cv2.FONT_HERSHEY_SIMPLEX,.65,(40,255,50) if active else (40,40,255),2)
    return np.hstack([left,right])


@torch.inference_mode()
def main():
    folder=OUT/'video_tracking';folder.mkdir(exist_ok=False)
    torch.set_num_threads(4);cv2.setNumThreads(4)
    # Destination annotations are read only after the tracking loop is complete.
    seed=read(ROOT/'data/court_registration_v2/annotations'/f'{ANNOTATIONS[0]}.json')
    assert seed['review_status']=='reviewed' and seed['orientation']['confirmed']
    seed_image=image(ROOT/seed['image']['path']);gt0=np.array([seed['features']['end_0.'+name]['pixels'][0] for name in NAMES])
    assert digest(ROOT/seed['image']['path'])==seed['image']['sha256']
    nativeH=cv2.getPerspectiveTransform(LOCAL.astype(np.float32),gt0.astype(np.float32)).astype(float)
    width=1280;height=round(seed_image.shape[0]*width/seed_image.shape[1]);S=np.diag([width/seed_image.shape[1],height/seed_image.shape[0],1])
    tracker=RegistrationTracker(S@nativeH);detector=PersonDetector()
    feature_local=[]
    for key,f in seed['features'].items():
        if f['state']=='visible' and f['confirmed'] and len(f['pixels'])>1 and not any(x in key for x in ['hoop','backboard']):
            feature_local.append(project(f['pixels'],np.linalg.inv(nativeH)))
    path=ROOT/'data/videos/IMG_3110.MOV';capture=cv2.VideoCapture(str(path))
    fps=capture.get(cv2.CAP_PROP_FPS)
    if not capture.isOpened():raise ValueError('Video unavailable')
    video=cv2.VideoWriter(str(folder/'normalized_registration_demo.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(1500,540))
    if not video.isOpened():raise ValueError('Video encoder unavailable')
    records=[];saved={};previous=None;prev_mask=None;native_frames={};start=time.perf_counter()
    try:
        for index in range(151):
            ok,frame=capture.read()
            if not ok:raise ValueError(f'Decode stopped at {index}')
            if index==0 and not np.array_equal(frame,seed_image):raise ValueError('Source video frame differs from reviewed seed')
            small=cv2.resize(frame,(width,height),interpolation=cv2.INTER_AREA);gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
            boxes=detector.boxes(small);mask=floor_mask(small.shape,tracker.H,boxes)
            rec=dict(frame=index,person_boxes_working_grid=boxes.tolist())
            if index:
                rec.update(tracker.advance(previous,gray,prev_mask,mask))
            else:rec.update(accepted=True,reasons=[],initialization='four reviewed seed corners; fitted residual not an independent accuracy result')
            H=np.linalg.inv(S)@tracker.H if tracker.active else None
            rec['H_native_to_local']=None if H is None else np.linalg.inv(H).tolist()
            rec['H_local_to_native']=None if H is None else H.tolist()
            records.append(rec)
            demo=mapped_scene(frame,H,index,tracker.active,feature_local);video.write(demo)
            if index in [0,60,150]:
                saved[index]=None if H is None else H.copy();native_frames[index]=frame.copy()
                save_image(folder/f'frame_{index:03d}_demo.jpg',demo)
                mask_vis=small.copy();mask_vis[mask==0]=(mask_vis[mask==0]*.25).astype(np.uint8)
                for b in boxes:
                    x0,y0,x1,y1=b.astype(int);cv2.rectangle(mask_vis,(x0,y0),(x1,y1),(20,40,255),2)
                save_image(folder/f'frame_{index:03d}_tracking_mask.jpg',mask_vis)
            previous=gray;prev_mask=floor_mask(small.shape,tracker.H,boxes) if tracker.active else mask
            if index%30==0:print(f'Frame {index}/150: active={tracker.active}, inliers={rec.get("inliers")}',flush=True)
    finally:capture.release();video.release()
    # Tracking is frozen before destination ground truth is accessed.
    write(folder/'frame_registrations.json',records)
    results=[]
    for frame_index,annotation_id in [(60,ANNOTATIONS[1]),(150,ANNOTATIONS[2])]:
        doc=read(ROOT/'data/court_registration_v2/annotations'/f'{annotation_id}.json')
        gt=np.array([doc['features']['end_0.'+role]['pixels'][0] for role in NAMES])
        assert all(doc['features']['end_0.'+role]['confirmed'] and doc['features']['end_0.'+role]['state']=='visible' for role in NAMES)
        assert np.array_equal(native_frames[frame_index],image(ROOT/doc['image']['path']))
        H=saved[frame_index];pred=None if H is None else project(LOCAL,H)
        score=None if pred is None else metrics(pred,gt,native_frames[frame_index].shape)
        fixed=metrics(project(LOCAL,nativeH),gt,native_frames[frame_index].shape)
        results.append(dict(frame=frame_index,image_id=annotation_id,independent=True,metrics=score,static_camera_assumption_control=fixed,predictions=None if pred is None else pred.tolist()))
        overlay(native_frames[frame_index],pred,gt,f'Manually initialized tracking | frame {frame_index} | independent destination GT',folder/f'frame_{frame_index:03d}_independent_overlay.jpg',[] if H is None else [project(p,H) for p in feature_local])
    successes=[r for r in records[1:] if r['accepted']]
    corner_sequence=np.array([project(LOCAL,np.asarray(r['H_local_to_native'])) for r in records if r['H_local_to_native'] is not None])
    motion=np.linalg.norm(np.diff(corner_sequence,axis=0),axis=2);accel=np.linalg.norm(np.diff(corner_sequence,n=2,axis=0),axis=2)
    summary=dict(frames_decoded=151,frame_pairs=150,accepted_transitions=len(successes),abstentions=150-len(successes),independent_evaluations=results,
        first_failure=next((r for r in records if not r['accepted']),None),wall_seconds=time.perf_counter()-start,
        temporal_corner_motion_median_native_px=float(np.median(motion)) if len(motion) else None,
        temporal_corner_acceleration_median_native_px=float(np.median(accel)) if len(accel) else None,
        temporal_warning='Motion/second difference describe the estimated sequence, not ground-truth camera jitter. Only frames 60 and 150 have independent reviewed GT.',
        normalization='u=0 side_0, u=1 side_1; v=0 baseline, v=1 free-throw. Unitless projective reference; no measured length, angles, distance or speed.',
        detector_sha256=detector.sha,detector_every_frame=True,seed_annotation_sha256=digest(ROOT/'data/court_registration_v2/annotations'/f'{ANNOTATIONS[0]}.json'),
        source_video_size=path.stat().st_size,source_fps=fps,rules=TrackerRules().__dict__,
        scope='Only IMG_3110 frames 0..150. No destination landmarks, target frame annotations, FIBA/NBA dimensions or retraining used for propagation.')
    write(folder/'summary.json',summary)
    print('Tracking complete',summary['accepted_transitions'],'/150 transitions',flush=True)


if __name__=='__main__':main()
