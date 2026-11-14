"""Offline persistent-warning experiment; never updates backend/app records.

Stable feet are candidate evidence, not measured floor contact. The alternative
removes the earlier hip-rise/knee-extension requirement and lengthens support.
No shot IDs, outcomes or visual contact labels enter the candidate decision.
"""
import math
import numpy as np
from integration.pose_contact_probe import warp
from integration.remaining_location_audit import observe

# Fixed before the first run. Reuse existing stability/confidence limits; use
# the backend's 0.6-second prolonged-warning interval as a support duration.
POLICY = dict(support_seconds=.6, candidate_age_seconds=.5,
              joint_confidence=.5, ankle_span_body_heights=.04,
              foot_span_body_heights=.04, maximum_ankle_rise_body_heights=.02,
              local_span=.05)


def stability_metrics(keypoints, boxes, footpoints, raw_xy, homographies, policy=POLICY):
    """Measure both ankles and box-bottom motion in the first image's plane."""
    no=lambda reason:dict(passed=False,reason=reason)
    k=np.asarray(keypoints,float); b=np.asarray(boxes,float)
    if k.ndim!=3 or k.shape[1:]!=(17,3) or len(k)<3:return no('invalid_pose_block')
    legs=k[:,[11,12,13,14,15,16]]
    if not np.isfinite(legs).all() or legs[:,:,2].min()<policy['joint_confidence']:
        return no('lower_body_visibility_insufficient')
    height=float(np.median(b[:,3]-b[:,1]))
    if not np.isfinite(b).all() or height<=0:return no('invalid_body_scale')
    aligned=[]; feet=[]
    try:
        reference=np.linalg.inv(np.asarray(homographies[0],float))
        for joints,foot,H in zip(legs,footpoints,homographies):
            q=warp(np.vstack([joints[4:6,:2],foot]),reference@np.asarray(H,float))
            if q is None:return no('unstable_camera_compensation')
            aligned.append(q[:2]);feet.append(q[2])
    except np.linalg.LinAlgError:return no('unstable_camera_compensation')
    ankles=np.asarray(aligned);feet=np.asarray(feet);xy=np.asarray(raw_xy,float)
    if xy.shape!=(len(k),2) or not np.isfinite(xy).all():return no('unsupported_projection')
    metrics=dict(
        ankle_span=float(np.linalg.norm(np.ptp(ankles,axis=0),axis=1).max()/height),
        ankle_rise=float(np.max(np.median(ankles[:3],axis=0)[:,1]-np.median(ankles[-3:],axis=0)[:,1])/height),
        foot_span=float(np.linalg.norm(np.ptp(feet,axis=0))/height),
        local_span=float(np.linalg.norm(np.ptp(xy,axis=0))))
    failures=[]
    for key,limit,reason in [
        ('ankle_span','ankle_span_body_heights','ankles_not_stable'),
        ('ankle_rise','maximum_ankle_rise_body_heights','ankles_rising'),
        ('foot_span','foot_span_body_heights','footpoint_not_stable'),
        ('local_span','local_span','projection_not_stable')]:
        if metrics[key]>policy[limit]:failures.append(reason)
    return dict(passed=not failures,reason='stable_support_candidate' if not failures else '|'.join(failures),**metrics)


def check_at(end, frames, boxes, points, fps, policy=POLICY):
    """Causal rolling check: only end and earlier frames, no future landing."""
    count=math.ceil(policy['support_seconds']*fps)+1
    fs=list(range(end-count+1,end+1))
    no=lambda reason:dict(passed=False,reason=reason,frames=fs)
    if any(f not in frames or f not in boxes or f not in points for f in fs):return no('history_unavailable')
    rows=[observe(f,frames[f],boxes[f],points[f]) for f in fs]
    if any(frames[f]['frame_index']!=f for f in fs):return no('frame_index_mismatch')
    if any(not r['registration_valid'] or not r['reliable'] or not r['track_id'] for r in rows):
        return no('identity_or_registration_unavailable')
    if any(r['track_id']!=rows[-1]['track_id'] or r['scope']!=rows[-1]['scope'] for r in rows):
        return no('identity_or_scope_changed')
    if any(r['raw_xy'] is None or r['state']=='outside_support' for r in rows):return no('outside_mapping_support')
    metrics=stability_metrics([points[f] for f in fs],[boxes[f] for f in fs],
        [r['footpoint'] for r in rows],[r['raw_xy'] for r in rows],
        [frames[f]['registration']['H_image_to_local'] for f in fs],policy)
    return dict(frames=fs,track_id=rows[-1]['track_id'],scope=rows[-1]['scope'],**metrics)


def recovery_probe(record, frames, boxes, points, start, fps, policy=POLICY):
    """Return a diagnostic candidate, never mutate or silently replace a location."""
    if record['court']['xy'] is not None:return dict(status='unchanged',reason='existing_location_preserved')
    no=lambda reason,**kw:dict(status='withheld',reason=reason,**kw)
    release=record['shooter']['release_frame']; track=record['shooter']['track_id']
    if not track or type(release)!=int:return no('release_identity_unavailable')
    at=observe(release,frames.get(release),boxes.get(release),points.get(release))
    if not at['registration_valid'] or not at['reliable'] or at['track_id']!=track:
        return no('release_identity_not_verified')
    if at['scope'][0]!=record['source_sha256']:raise ValueError('Wrong source.')
    if at['state']!='contact_suppressed' or 'prolonged_contact_uncertainty' not in at['backend_reasons']:
        return no('not_prolonged_contact_suppression')
    checks=[]
    first=max(start,release-math.floor(policy['candidate_age_seconds']*fps))
    # Maintain continuity all the way to release, not just within a stable block.
    for end in range(release-1,first-1,-1):
        row=observe(end,frames.get(end),boxes.get(end),points.get(end))
        if (not row['registration_valid'] or not row['reliable'] or row['track_id']!=track
                or row['scope']!=at['scope']):break
        check=check_at(end,frames,boxes,points,fps,policy);checks.append(check)
        if check['passed']:
            return dict(status='candidate',reason='persistent_warning_stable_support',
                position_frame=end,release_frame=release,xy=list(row['raw_xy']),
                support_frames=check['frames'],check=check,checks=checks,
                measured_floor_contact=False,backend_suppression_cleared=False)
    return no('no_qualifying_stable_support',checks=checks)
