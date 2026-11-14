"""Read verified cached 2D poses for display; never import a model or infer joints."""
import json
from pathlib import Path
import numpy as np
from .data import ROOT, digest

MANIFEST = 'app/recorded/pose_overlay_manifest.json'
# COCO joint links: display geometry only, not new feedback/scoring logic.
EDGES = [(0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),(6,8),(8,10),
         (5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]
JOINT_CONFIDENCE = .5


def validate_arrays(z, shot_id, source_name, fps):
    quality=json.loads(str(z['quality']))
    frames=z['frame_indices'];times=z['times'];points=z['keypoints'];boxes=z['boxes']
    if quality['shot_uid']!=shot_id or quality['video_id'].lower()!=source_name.lower():
        raise ValueError('Pose cache belongs to another shot or recording.')
    if (frames.ndim!=1 or len(frames)==0 or times.shape!=frames.shape or
            points.shape!=(len(frames),17,3) or boxes.shape!=(len(frames),4) or
            not np.isfinite(frames).all() or np.any(frames<0) or
            not np.equal(frames,np.floor(frames)).all() or np.any(np.diff(frames)<=0)):
        raise ValueError('Invalid pose frame structure.')
    if not np.isfinite(times).all() or not np.allclose(times,frames/fps,rtol=0,atol=1e-6):
        raise ValueError('Pose timeline does not match the source recording.')
    return quality


def display_frames(z, width, height):
    """Normalise native pixel points; retain gaps rather than interpolating them."""
    result=[]
    for frame,stamp,points,box in zip(z['frame_indices'],z['times'],z['keypoints'],z['boxes']):
        valid_box=np.isfinite(box).all() and box[2]>box[0] and box[3]>box[1]
        joints=[]
        for x,y,c in points:
            visible=(valid_box and np.isfinite([x,y,c]).all() and JOINT_CONFIDENCE<=c<=1
                     and 0<=x<=width and 0<=y<=height)
            joints.append([float(x/width),float(y/height),float(c)] if visible else None)
        result.append(dict(frame=int(frame),time=float(stamp),joints=joints))
    return result


def load_pose_overlay(data, shot_id, root=ROOT):
    root=Path(root)
    record=next((r for r in data['records'] if r['shot_id']==shot_id),None)
    if record is None:raise KeyError(shot_id)
    empty=dict(shot_id=shot_id,status='unavailable',frames=[],edges=EDGES)
    path=root/MANIFEST
    if not path.exists():return dict(empty,reason='Saved overlay manifest is missing; prepare the pose overlay cache.')
    manifest=json.loads(path.read_text(encoding='utf-8'))
    if (manifest['source_sha256']!=data['source_sha256'] or
            manifest['snapshot_sha256']!=data['snapshot_sha256']):
        raise ValueError('Overlay manifest does not match this saved review.')
    entry=manifest['shots'].get(shot_id)
    if entry is None:return dict(empty,reason='No registered pose extraction for this attempt.')
    cache=(root/entry['cache']).resolve()
    if not cache.is_relative_to(root.resolve()):raise ValueError('Invalid pose cache path.')
    if not cache.exists():return dict(empty,reason='Saved pose keypoints are missing on this computer.')
    if digest(cache)!=entry['sha256']:raise ValueError('Saved pose keypoints changed; overlay withheld.')
    if entry['status']!='available':return dict(empty,reason=entry['reason'])
    with np.load(cache,allow_pickle=False) as z:
        quality=validate_arrays(z,shot_id,data['source_name'],data['fps'])
        if quality['status']!='ok' or quality.get('ambiguous'):
            raise ValueError('Pose extraction is not eligible for display.')
        frames=display_frames(z,*manifest['source_size'])
    # Keep this shot's pose only within its existing replay window.
    p=record['playback']
    frames=[f for f in frames if p['start_seconds']<=f['time']<=p['end_seconds']]
    return dict(shot_id=shot_id,status='available',frames=frames,edges=EDGES,
        source_size=manifest['source_size'],fps=data['fps'],joint_threshold=JOINT_CONFIDENCE,
        extractor=entry['extractor'],feedback_model=record['pose']['model'],
        reason='Saved 2D keypoints; missing or low-confidence joints are hidden.',
        coordinate_system='normalised_source_image',identity_basis=record['shooter']['identity_basis'])
