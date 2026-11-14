"""Experimental pose-supported contact evidence; no trained model is changed.

Stable ankles alone are insufficient (e.g. a jump apex). Require leg extension
relative to both stable ankles, reliable joints and continuous court identity.
This is a conservative integration hypothesis, not a learned contact classifier.
"""
from copy import deepcopy
import math
import numpy as np
from integration.release_matching import match_box

# Declared before the first experiment, shared across every shot. No outcome
# label, shot number or manually chosen position enters the decision.
POLICY = dict(history_seconds=.5, support_seconds=.35, joint_confidence=.5,
              ankle_span_body_heights=.04, maximum_ankle_rise_body_heights=.02,
              minimum_hip_rise_body_heights=.03, minimum_knee_extension_degrees=6.,
              bbox_ankle_distance_body_heights=.10, local_span=.05)


def warp(points, matrix):
    points=np.asarray(points,float)
    q=np.c_[points,np.ones(len(points))]@np.asarray(matrix,float).T
    if not np.isfinite(q).all() or np.any(abs(q[:,2])<1e-9):return None
    return q[:,:2]/q[:,2,None]


def support_metrics(keypoints, boxes, footpoints, raw_xy, homographies, policy=POLICY):
    """Use only a provided consecutive block, compensating tracked camera motion.

    Hip rise is measured relative to ankle height. Ankle confidence is the pose
    model's detection confidence, not a calibrated probability of floor contact.
    """
    k=np.asarray(keypoints,float); b=np.asarray(boxes,float)
    no=lambda reason:dict(passed=False,reason=reason)
    if k.ndim!=3 or k.shape[1:]!=(17,3) or len(k)<3:return no('invalid_pose_block')
    leg=k[:,[11,12,13,14,15,16],:]
    if not np.isfinite(leg).all() or np.min(leg[:,:,2])<policy['joint_confidence']:
        return no('lower_body_visibility_insufficient')
    height=float(np.median(b[:,3]-b[:,1]))
    if not np.isfinite(b).all() or height<=0:return no('invalid_body_scale')
    # Image-to-image warp, not projection of hips/ankles onto the court plane.
    # Its planar-camera approximation remains a limitation with depth/parallax.
    ref=np.linalg.inv(np.asarray(homographies[0],float))
    aligned=[];feet=[]
    for joints,foot,H in zip(leg,np.asarray(footpoints,float),homographies):
        transformed=warp(np.vstack([joints[:,:2],foot]),ref@H)
        if transformed is None:return no('unstable_camera_compensation')
        aligned.append(transformed[:6]);feet.append(transformed[6])
    aligned=np.asarray(aligned);feet=np.asarray(feet);ankles=aligned[:,4:6]
    ankle_span=float(np.linalg.norm(np.ptp(ankles,axis=0),axis=1).max()/height)
    # Robust endpoints reduce one-frame keypoint jitter; positive is upward.
    first=np.median(ankles[:3],axis=0);last=np.median(ankles[-3:],axis=0)
    ankle_rise=float(np.max(first[:,1]-last[:,1])/height)
    hip_height=ankles[:,:,1].mean(axis=1)-aligned[:,:2,1].mean(axis=1)
    hip_rise=float((np.median(hip_height[-3:])-np.median(hip_height[:3]))/height)
    angles=[]
    for hip,knee,ankle in [(0,2,4),(1,3,5)]:
        a=aligned[:,hip]-aligned[:,knee];c=aligned[:,ankle]-aligned[:,knee]
        denom=np.linalg.norm(a,axis=1)*np.linalg.norm(c,axis=1)
        if np.any(denom<1e-6):return no('degenerate_leg_geometry')
        angles.append(np.degrees(np.arccos(np.clip((a*c).sum(axis=1)/denom,-1,1))))
    angle=np.mean(angles,axis=0)
    knee_extension=float(np.median(angle[-3:])-np.median(angle[:3]))
    ankle_mid=ankles.mean(axis=1)
    foot_distance=float(np.linalg.norm(feet-ankle_mid,axis=1).max()/height)
    xy=np.asarray(raw_xy,float)
    if xy.shape!=(len(k),2) or not np.isfinite(xy).all():return no('unsupported_projection')
    local_span=float(np.linalg.norm(np.ptp(xy,axis=0)))
    metrics=dict(ankle_span=ankle_span,ankle_rise=ankle_rise,hip_rise=hip_rise,
                 knee_extension=knee_extension,foot_ankle_distance=foot_distance,local_span=local_span)
    failures=[]
    if ankle_span>policy['ankle_span_body_heights']:failures.append('ankles_not_stable')
    if ankle_rise>policy['maximum_ankle_rise_body_heights']:failures.append('ankles_rising')
    if hip_rise<policy['minimum_hip_rise_body_heights']:failures.append('no_supported_hip_rise')
    if knee_extension<policy['minimum_knee_extension_degrees']:failures.append('no_leg_extension')
    if foot_distance>policy['bbox_ankle_distance_body_heights']:failures.append('footpoint_disagrees_with_ankles')
    if local_span>policy['local_span']:failures.append('projection_not_stable')
    return dict(passed=not failures,reason='pose_support_candidate' if not failures else '|'.join(failures),**metrics)


def probe(record, frames, boxes, keypoints, start, fps, policy=POLICY, require_suppression=True):
    """Nonmutating candidate search. No ground-contact claim or app update."""
    no=lambda reason,**kw:dict(status='withheld',reason=reason,**kw)
    release=record['shooter'].get('release_frame');track=record['shooter'].get('track_id')
    if not track or type(release)!=int:return no('release_identity_unavailable')
    at=frames.get(release)
    if at is None or not at['registration']['valid']:return no('release_registration_unavailable')
    keys=('source_sha256','session_id','run_id','calibration_id')
    scope=tuple(at[k] for k in keys)
    if scope[0]!=record['source_sha256']:raise ValueError('Wrong video source.')
    first=max(start,release-math.floor(policy['history_seconds']*fps))
    history={}
    for f in range(release,first-1,-1):
        r=frames.get(f)
        if (r is None or r['frame_index']!=f or not r['registration']['valid'] or
            tuple(r[k] for k in keys)!=scope or f not in boxes or f not in keypoints):break
        m=match_box(boxes[f],r['players'])
        if m['status']!='box_matched':break
        p=r['players'][m['player_index']]
        if not p['association'].get('reliable') or p['association'].get('id')!=track:break
        history[f]=p
    if release not in history:return no('release_identity_not_verified')
    reason=history[release].get('position_estimate',{}).get('reasons',[])
    if require_suppression and 'prolonged_contact_uncertainty' not in reason:
        return no('not_prolonged_contact_suppression')
    count=math.ceil(policy['support_seconds']*fps)+1
    windows=[]
    for end in range(first+count-1,release):
        fs=list(range(end-count+1,end+1))
        if any(f not in history for f in fs):continue
        pp=[history[f] for f in fs]
        if any(p.get('court_xy') is None or p.get('mapping_status') not in ('mapped','mapped_extrapolated') for p in pp):continue
        metrics=support_metrics([keypoints[f] for f in fs],[boxes[f] for f in fs],
            [p['footpoint'] for p in pp],[p['court_xy'] for p in pp],
            [frames[f]['registration']['H_image_to_local'] for f in fs],policy)
        windows.append(dict(frames=fs,**metrics))
        if metrics['passed']:
            middle=fs[len(fs)//2];p=history[middle]
            return dict(status='candidate',reason='pose_supported_pre_release_candidate',
                position_frame=middle,xy=deepcopy(p['court_xy']),mapping_status=p['mapping_status'],
                support_frames=fs,release_frame=release,scope=list(scope),metrics=metrics,
                measured_floor_contact=False,backend_suppression_cleared=False,windows=windows)
    return no('no_qualifying_pose_support',windows=windows)
