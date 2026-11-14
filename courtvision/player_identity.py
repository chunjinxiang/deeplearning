"""Video-scoped person identities, independent of the teammate's ball tracker.

Only observed boxes receive IDs. Ambiguous matches stay unlabelled; old IDs are
never recycled. Motion, size, overlap and (when video is supplied) shirt colour
support a one-to-one assignment. This is not biometric identification or a
promise to reidentify someone after leaving the scene.
"""
from copy import deepcopy
from pathlib import Path
import json

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def _iou(a, b):
    intersection = np.maximum(0, np.minimum(a[2:], b[2:])-np.maximum(a[:2], b[:2])).prod()
    union = np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-intersection
    return float(intersection/union) if union else 0.


def shirt_descriptor(image, box):
    """Central torso HSV histogram; avoid the head, feet and box background."""
    x1, y1, x2, y2 = box
    w, h = x2-x1, y2-y1
    xa, xb = np.clip([int(x1+.25*w), int(x2-.25*w)], 0, image.shape[1])
    ya, yb = np.clip([int(y1+.25*h), int(y1+.55*h)], 0, image.shape[0])
    if xb <= xa or yb <= ya:
        return None
    hsv = cv2.cvtColor(image[ya:yb, xa:xb], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256]).ravel()
    return hist / max(float(hist.sum()), 1.)


def track_players(observations, *, video=None, max_gap=15, min_hits=3,
                  confidence=.25, birth_confidence=.6, ambiguity_margin=.12,
                  progress=lambda message: None):
    """Return a copy with persistent ``player_id`` and explicit identity status.

    Inputs must be ordered. Missing detections produce no synthetic boxes.
    Confirmation can backfill a short, unambiguous tentative track. A match that
    is not clearly better than both competing row/column matches is withheld.
    """
    rows = deepcopy(observations)
    if any(a['frame'] >= b['frame'] for a, b in zip(rows, rows[1:])):
        raise ValueError('Player observations must have unique increasing frames.')
    cap = cv2.VideoCapture(str(video.path)) if video is not None else None
    tracks, next_id, next_track = {}, 1, 1
    try:
        for row in rows:
            f = row['frame']
            image = None
            if cap is not None:
                if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != f:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                ok, image = cap.read()
                if not ok or image.shape[:2] != (video.height, video.width):
                    raise ValueError(f'Cannot decode identity evidence frame {f}.')
            eligible = []
            for index, p in enumerate(row['players']):
                p.update(player_id=None, identity_status='low_player_confidence',
                         identity_score=None, detection_index=index+1)
                if p['confidence'] >= confidence:
                    box = np.asarray(p['xyxy'], dtype=float)
                    descriptor = shirt_descriptor(image, box) if image is not None else None
                    eligible.append((p, box, descriptor))
            # Sorting births by geometry, never detector confidence/order, makes
            # reruns deterministic even when the detector reorders its output.
            eligible.sort(key=lambda item: tuple(item[1]))
            live = [t for t in tracks.values() if f-t['frame'] <= max_gap]
            costs = np.full((len(live), len(eligible)), 1e6)
            for i, t in enumerate(live):
                dt = f-t['frame']
                prediction = t['box'] + np.tile(t['velocity']*dt, 2)
                for j, (_, box, descriptor) in enumerate(eligible):
                    h = (box[3]-box[1]+t['box'][3]-t['box'][1])/2
                    displacement = np.linalg.norm((box[:2]+box[2:]-prediction[:2]-prediction[2:])/2)/h
                    size = abs(np.log((box[3]-box[1])/(t['box'][3]-t['box'][1])))
                    appearance = 0.
                    if descriptor is not None and t['descriptor'] is not None:
                        appearance = float(cv2.compareHist(descriptor.astype('float32'),
                            t['descriptor'].astype('float32'), cv2.HISTCMP_BHATTACHARYYA))
                    if displacement > .18+.04*dt or size > .55 or appearance > .72:
                        continue
                    costs[i, j] = displacement + .25*(1-_iou(prediction, box)) + .2*size + .65*appearance
            matches, uncertain = {}, set()
            if costs.size:
                ii, jj = linear_sum_assignment(costs)
                for i, j in zip(ii, jj):
                    cost = costs[i, j]
                    if cost >= .85:
                        continue
                    rivals = np.r_[np.delete(costs[i, :], j), np.delete(costs[:, j], i)]
                    if len(rivals) and np.min(rivals)-cost < ambiguity_margin:
                        uncertain.add(j)
                        continue
                    matches[j] = (live[i], float(max(0., 1-cost)))
            for j, (p, box, descriptor) in enumerate(eligible):
                if j in matches:
                    t, score = matches[j]
                    dt = f-t['frame']
                    velocity = ((box[:2]+box[2:])-(t['box'][:2]+t['box'][2:]))/(2*dt)
                    t['velocity'] = .5*t['velocity']+.5*velocity
                    t.update(box=box, frame=f)
                    if descriptor is not None:
                        t['descriptor'] = descriptor if t['descriptor'] is None else .9*t['descriptor']+.1*descriptor
                    p.update(identity_status='tracked', identity_score=score)
                else:
                    # Do not turn an ambiguous crossing into a new identity or
                    # update an old track with an uncertain person's appearance.
                    if j in uncertain or (costs.shape[0] and costs[:, j].min() < .85):
                        p['identity_status'] = 'ambiguous_match'
                        continue
                    if p['confidence'] < birth_confidence:
                        p['identity_status'] = 'insufficient_birth_confidence'
                        continue
                    t = dict(identifier=None, frame=f, box=box,
                             velocity=np.zeros(2), descriptor=descriptor, history=[])
                    tracks[next_track] = t
                    next_track += 1
                    p.update(identity_status='tentative', identity_score=None)
                t['history'].append(p)
                if len(t['history']) >= min_hits:
                    if t['identifier'] is None:
                        t['identifier'] = f'P{next_id}'
                        next_id += 1
                    for previous in t['history'][-min_hits:]:
                        previous['player_id'] = t['identifier']
                        if previous['identity_status'] == 'tentative':
                            previous['identity_status'] = 'confirmed_birth'
            if (f+1) % 300 == 0:
                progress(f'Player identity evidence: {f+1} frames')
    finally:
        if cap is not None:
            cap.release()
    return rows


def cached_track_players(root, video, observations, *, progress=print, **options):
    """Cache derived identities separately from unmodified inference outputs."""
    from . import shot_chart as chart
    from .player_mapping import digest
    identity = dict(video=video.record(), observations=digest(observations), options=options,
                    code_sha256=chart.pipeline.sha256(__file__))
    folder = Path(root)/'outputs/integration/player_identities'/video.sha256[:16]
    path = folder/(digest(identity)+'.json')
    if path.is_file():
        saved = json.loads(path.read_text(encoding='utf-8'))
        if saved.get('identity') == identity and saved.get('rows_sha256') == digest(saved['rows']):
            progress(f'Restored identities for {len(saved["rows"])} observation frames.')
            return saved['rows']
    rows = track_players(observations, video=video, progress=progress, **options)
    folder.mkdir(parents=True, exist_ok=True)
    chart.json_write(path, dict(identity=identity, rows=rows, rows_sha256=digest(rows)))
    return rows
