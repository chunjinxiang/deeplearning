"""Join outputs by source and stable shot ID; never change a model's outcome."""
from copy import deepcopy
import math

from courtvision.backend.shot_events import normalize_events, merge_events, shot_summary


def tick_to_source_frame(tick, fps, *, tick_hz=30, offset_seconds=0):
    """Live 30-Hz tick -> original zero-based source frame, with explicit offset."""
    if (type(tick) is not int or tick < 0 or not math.isfinite(fps) or fps <= 0
            or not math.isfinite(tick_hz) or tick_hz <= 0
            or not math.isfinite(offset_seconds) or offset_seconds < 0):
        raise ValueError('Invalid time grid.')
    return int(math.floor((tick/tick_hz+offset_seconds)*fps+.5))


def join_recorded(events, context, source_sha256, pose_sidecar=None, *, tick_hz=30, offset_seconds=0,
                  release_associations=None):
    """Court 1.1 events plus separate pose cards. Missing evidence remains null.

    release_associations is optional, keyed by shot ID. Its court track IDs must
    be validated by the existing backend against actual saved release frames.
    A pose track number or annotated player name is never a court track ID.
    """
    if source_sha256 != context.video.sha256:
        raise ValueError('Shooting source does not match the court session.')
    ids=[e['prediction_id'] for e in events]
    if len(ids)!=len(set(ids)):
        raise ValueError('Duplicate shooting IDs.')
    poses={}
    if pose_sidecar is not None:
        if pose_sidecar['source_sha256']!=source_sha256:
            raise ValueError('Pose belongs to another source.')
        for p in pose_sidecar['events']:
            if p['shot_id'] not in ids or p['shot_id'] in poses or p['source_sha256']!=source_sha256:
                raise ValueError('Unknown, duplicate or wrong-source pose shot.')
            poses[p['shot_id']]=deepcopy(p)
    associated=release_associations or {}
    if not set(associated).issubset(ids):
        raise ValueError('Association for unknown shot.')
    incoming=[]
    for e in events:
        decision=tick_to_source_frame(e['emitted_tick'],context.video.fps,tick_hz=tick_hz,offset_seconds=offset_seconds)
        outcome=e['predicted']
        if outcome=='insufficient track': outcome='unknown'
        if outcome not in {'made','missed','unknown'}:
            raise ValueError('Unexpected outcome; do not coerce it to a miss.')
        p=poses.get(e['prediction_id'],{})
        release_frame=p.get('release_frame')
        if release_frame is not None:
            if type(release_frame) is not int or not context.start_frame<=release_frame<=decision:
                raise ValueError('Pose release is outside this shot/run.')
            window_start=tick_to_source_frame(e['start_tick'],context.video.fps,tick_hz=tick_hz,offset_seconds=offset_seconds)
            if release_frame<window_start:
                raise ValueError('Pose release precedes the automatic attempt window.')
            stamp=p.get('release_timestamp')
            if stamp is not None and (not math.isfinite(stamp) or abs(stamp-release_frame/context.video.fps)>.5/context.video.fps):
                raise ValueError('Pose frame/time mismatch.')
        a=associated.get(e['prediction_id'],{})
        if a and a.get('release_frame')!=release_frame:
            raise ValueError('Court association must refer to the same observed release.')
        event=dict(shot_id=e['prediction_id'],outcome=outcome,
            outcome_source='combined_gru_17_29_43_v1',outcome_frame=decision,
            source_sha256=source_sha256,release_frame=release_frame,
            shooter_track_id=a.get('shooter_track_id'),
            evidence=dict(shooting_reason=e.get('reason'),observed_samples=e.get('observed_samples'),
                          original_tick=e['emitted_tick'],tick_hz=tick_hz,source_offset_seconds=offset_seconds),
            uncertainty=dict(probabilities_calibrated=False,pose_changes_outcome=False))
        if a:
            event['evidence']['release_association']=deepcopy(a)
            # Preserve withheld airborne/uncertain positions. The court backend
            # must not substitute a raw bbox footpoint when the adapter abstains.
            if a.get('mapping_status')=='unavailable':event['mapping_status']='unavailable'
        incoming.append(event)
    normalized=normalize_events(incoming,context)
    once,_=merge_events([],normalized)
    twice,retry=merge_events(once,normalized)
    assert len(twice)==len(events) and retry['added']==0
    return dict(events=once,pose_by_shot=poses,summary=shot_summary(once),duplicate_import=retry)
