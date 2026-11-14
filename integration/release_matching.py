"""Conservative identity join between pose boxes and saved court observations.

These overlap checks select WHICH player owns existing feedback. They never
classify made/missed, change a track, or create a new court coordinate.
"""
import numpy as np
from courtvision.backend.contracts import BackendError


def box_iou(a, b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.shape!=(4,) or b.shape!=(4,) or not np.isfinite([a,b]).all():return 0.
    if (a[2:]<=a[:2]).any() or (b[2:]<=b[:2]).any():return 0.
    overlap=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    union=(a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-overlap
    return float(overlap/union)


def match_box(box, players, minimum_iou=.5, minimum_margin=.15):
    """Compare native-pixel boxes; ambiguity includes unreliable rival tracks."""
    ranked=sorted([(box_iou(box,p.get('xyxy')),i) for i,p in enumerate(players)
                   if p.get('xyxy') is not None and (p.get('confidence') or 0)>=.25],reverse=True)
    if not ranked:return dict(status='unassociated',reason='no_player_detection',best_iou=0.,margin=0.)
    best,index=ranked[0];margin=best-(ranked[1][0] if len(ranked)>1 else 0.)
    info=dict(best_iou=best,margin=margin,player_index=index)
    if best<minimum_iou:return dict(info,status='unassociated',reason='box_overlap_too_low')
    if margin<minimum_margin:return dict(info,status='unassociated',reason='competing_player_boxes')
    return dict(info,status='box_matched',reason='unique_box_overlap')


def match_release(pose, context, pose_boxes_by_frame):
    """Require a unique exact-frame match and confirmation on an adjacent frame.

    Context is the court backend's completed run for this exact video. Missing
    frames, ambiguous pose, tentative IDs, and jump-suppressed positions abstain.
    """
    if pose.get('source_sha256')!=context.video.sha256:raise ValueError('Pose source mismatch.')
    frame=pose.get('release_frame')
    unavailable=lambda reason,**kw:dict(status='unassociated',reason=reason,release_frame=frame,
        shooter_track_id=None,mapping_status='unavailable',**kw)
    if pose.get('status') not in {'ready','scored_provisional_profile'} or type(frame) is not int:
        return unavailable('pose_release_or_shooter_unavailable')
    matches=[];release_person=None
    for f in range(max(context.start_frame,frame-2),frame+1):
        if f not in pose_boxes_by_frame:continue
        try:row=context.get_result(f)
        except BackendError as exc:
            if exc.code=='frame_not_processed':continue
            raise
        if row.get('frame_index')!=f:raise ValueError('Court returned the wrong frame.')
        if not row['registration']['valid']:continue
        match=match_box(pose_boxes_by_frame[f],row['players'])
        if match['status']!='box_matched':continue
        person=row['players'][match['player_index']]
        association=person.get('association',{})
        if not association.get('reliable') or not association.get('id'):continue
        matches.append(dict(frame=f,track_id=association['id'],iou=match['best_iou'],margin=match['margin']))
        if f==frame:release_person=person
    if release_person is None:return unavailable('no_reliable_match_at_release',support=matches)
    pid=release_person['association']['id']
    support=[r for r in matches if r['track_id']==pid]
    if len(support)<2:return unavailable('release_identity_not_confirmed_in_adjacent_frame',support=matches)
    estimate=release_person.get('position_estimate',{})
    mapped=(estimate.get('status')=='estimated' and estimate.get('court_xy') is not None
            and release_person.get('mapping_status') in {'mapped','mapped_extrapolated'})
    return dict(status='associated_estimate',reason='unique_same_frame_box_with_adjacent_support',
                release_frame=frame,shooter_track_id=pid,support=support,
                mapping_status=release_person['mapping_status'] if mapped else 'unavailable',
                location_reason='accepted_existing_release_estimate' if mapped else 'release_ground_contact_or_mapping_unavailable')
