"""Conservative same-recording optical-flow proposals, never ground truth.

Coordinates stay on the native image grid. The image-to-image RANSAC fit is
only a rejection check: it never fills a failed track or supplies coordinates.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass
import math

import cv2
import numpy as np

from .core import FEATURES, empty_annotation, validate
from .workflow_policy import require_active


@dataclass(frozen=True)
class TrackingConfig:
    window: int = 31
    pyramid_levels: int = 4
    fb_limit_px: float = 1.5
    min_eigenvalue: float = 1e-4
    min_patch_ncc: float = .85
    min_patch_std: float = 3.
    max_motion_diagonal_fraction: float = .05
    consensus_px: float = 3.
    min_consensus_points: int = 8
    min_consensus_fraction: float = .60
    min_source_hull_fraction: float = .01
    seed: int = 42


def source_vertices(document):
    """Keep physical ID and original vertex index, including repeated endpoints."""
    return [dict(feature_id=key, vertex_index=i, source_xy=list(xy))
            for key, feature in document['features'].items()
            if feature['state'] == 'visible' and feature['confirmed']
            and FEATURES[key]['planar']
            for i, xy in enumerate(feature['pixels'])]


def _finite(value):
    return float(value) if np.isfinite(value) else None


def track_vertices(previous, current, vertices, *, source_recording,
                   target_recording, config=TrackingConfig()):
    """Return every attempted vertex, with explicit rejection reasons.

    quality_score is a heuristic tracking score, not visibility probability
    or keypoint accuracy. Even accepted tracks require human review.
    """
    require_active(dict(recording_id=source_recording), 'Source optical flow')
    require_active(dict(recording_id=target_recording), 'Target optical flow')
    if not source_recording or source_recording != target_recording:
        raise ValueError('Optical flow requires the same recording, not just the same court.')
    if previous.shape != current.shape or previous.ndim != 3:
        raise ValueError('Native frame grids must match; no implicit resizing.')
    if config.window < 3 or config.window % 2 != 1 or config.fb_limit_px <= 0:
        raise ValueError('Use an odd positive patch window and positive flow tolerance.')
    h, w = previous.shape[:2]
    records = [dict(**deepcopy(v), candidate_xy=None, accepted=False,
                    quality_score=0., reasons=[], fb_error_px=None,
                    patch_ncc=None, eigenvalue=None, motion_px=None,
                    consensus_error_px=None) for v in vertices]
    result = dict(config=asdict(config), records=records, motion_consensus=None,
                  score_interpretation='Heuristic consistency only; all proposals unconfirmed.')
    if not records:
        return result
    points = np.asarray([v['source_xy'] for v in vertices], np.float32).reshape(-1, 1, 2)
    if not np.isfinite(points).all() or not ((points[:, 0] >= 0).all()
            and (points[:, 0, 0] < w).all() and (points[:, 0, 1] < h).all()):
        raise ValueError('Source vertices must be finite native image coordinates.')
    a = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    options = dict(winSize=(config.window, config.window), maxLevel=config.pyramid_levels,
                   criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, .01),
                   flags=cv2.OPTFLOW_LK_GET_MIN_EIGENVALS,
                   minEigThreshold=config.min_eigenvalue)
    forward, ok, eigen = cv2.calcOpticalFlowPyrLK(a, b, points, None, **options)
    if forward is None:
        for record in records:
            record['reasons'].append('forward_flow_failed')
        return result
    safe = forward.copy()
    bad = ~np.isfinite(safe).all(axis=(1, 2))
    safe[bad] = points[bad]
    back, ok_back, eigen_back = cv2.calcOpticalFlowPyrLK(b, a, safe, None, **options)
    radius = config.window // 2
    for i, record in enumerate(records):
        src, dst = points[i, 0], forward[i, 0]
        reasons = record['reasons']
        if not ok[i, 0] or back is None or not ok_back[i, 0]:
            reasons.append('lk_status_failed')
        if not np.isfinite(dst).all():
            reasons.append('nonfinite_flow')
            continue
        record['candidate_xy'] = dst.astype(float).tolist()
        if not (0 <= dst[0] < w and 0 <= dst[1] < h):
            reasons.append('outside_frame')
        ev = min(float(eigen[i, 0]), float(eigen_back[i, 0])) if back is not None else 0.
        record['eigenvalue'] = _finite(ev)
        if not np.isfinite(ev) or ev < config.min_eigenvalue:
            reasons.append('weak_two_direction_texture')
        fb = float(np.linalg.norm(back[i, 0] - src)) if back is not None else math.inf
        record['fb_error_px'] = _finite(fb)
        if not np.isfinite(fb) or fb > config.fb_limit_px:
            reasons.append('forward_backward_error')
        motion = float(np.linalg.norm(dst - src))
        record['motion_px'] = motion
        if motion > config.max_motion_diagonal_fraction * math.hypot(w, h):
            reasons.append('excessive_motion')
        if any(x < radius or y < radius or x >= w-radius or y >= h-radius for x, y in [src, dst]):
            reasons.append('patch_crosses_image_border')
        else:
            patch_a = cv2.getRectSubPix(a, (config.window, config.window), tuple(map(float, src))).astype(float)
            patch_b = cv2.getRectSubPix(b, (config.window, config.window), tuple(map(float, dst))).astype(float)
            if min(patch_a.std(), patch_b.std()) < config.min_patch_std:
                reasons.append('flat_patch')
            patch_a -= patch_a.mean()
            patch_b -= patch_b.mean()
            ncc = float((patch_a * patch_b).sum() / max(np.linalg.norm(patch_a) * np.linalg.norm(patch_b), 1e-12))
            record['patch_ncc'] = ncc
            if ncc < config.min_patch_ncc:
                reasons.append('appearance_mismatch')

    candidates = [i for i, r in enumerate(records) if not r['reasons']]
    # An independent global image-motion consistency gate; no fitted pixels
    # are ever written into a draft, including when a track is rejected.
    failure = 'insufficient_motion_support'
    if len(candidates) >= config.min_consensus_points:
        src = points[candidates, 0]
        dst = np.asarray([records[i]['candidate_xy'] for i in candidates], np.float32)
        coverage = cv2.contourArea(cv2.convexHull(src)) / (w*h)
        if coverage >= config.min_source_hull_fraction:
            cv2.setRNGSeed(config.seed)
            H, mask = cv2.findHomography(src, dst, cv2.RANSAC, config.consensus_px,
                                        maxIters=5000, confidence=.999)
            if H is not None and np.isfinite(H).all() and np.linalg.matrix_rank(H) == 3:
                predicted = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H)[:, 0]
                errors = np.linalg.norm(predicted - dst, axis=1)
                inliers = mask.ravel().astype(bool) & np.isfinite(errors) & (errors <= config.consensus_px)
                result['motion_consensus'] = dict(candidate_count=len(candidates),
                    inliers=int(inliers.sum()), fraction=float(inliers.mean()),
                    source_hull_fraction=float(coverage), H_image_to_image=H.tolist(),
                    usage='Rejection only; not court calibration or replacement coordinates.')
                if inliers.sum() >= config.min_consensus_points and inliers.mean() >= config.min_consensus_fraction:
                    failure = None
                else:
                    failure = 'weak_motion_consensus'
                for index, error, inlier in zip(candidates, errors, inliers):
                    records[index]['consensus_error_px'] = _finite(error)
                    if not inlier:
                        records[index]['reasons'].append('motion_consensus_outlier')
    for index in candidates:
        record = records[index]
        if failure:
            record['reasons'].append(failure)
        if not record['reasons']:
            record['accepted'] = True
            record['quality_score'] = float(min(
                math.exp(-.5*(record['fb_error_px']/config.fb_limit_px)**2),
                max(0., record['patch_ncc']),
                min(1., record['eigenvalue']/(10*config.min_eigenvalue)),
                math.exp(-.5*(record['consensus_error_px']/config.consensus_px)**2)))
    return result


def _polyline_crosses(points):
    def cross(a, b, c):
        u, v = b-a, c-a
        return u[0]*v[1]-u[1]*v[0]
    p = np.asarray(points)
    return any(cross(a,b,c)*cross(a,b,d) < 0 and cross(c,d,a)*cross(c,d,b) < 0
               for i, (a,b) in enumerate(zip(p[:-1],p[1:]))
               for c,d in zip(p[i+2:-1],p[i+3:]))


def propagated_draft(source, entry, tracking):
    """Only complete accepted features enter the GUI; never bridge missing vertices."""
    require_active(source, 'Source propagation')
    require_active(entry, 'Target propagation')
    validate(source)
    if source['review_status'] not in ('reviewed', 'verified') or not source['orientation']['confirmed']:
        raise ValueError('Propagation needs reviewed source geometry and orientation.')
    if entry['recording_id'] != source['image']['recording_id']:
        raise ValueError('Cannot propagate between recordings.')
    if entry['court_id'] != source['image']['court_id']:
        raise ValueError('Source and target court identity must agree.')
    if any(entry[key] != source['image'][key] for key in ('width', 'height')):
        raise ValueError('Source and target native grids must agree.')
    expected = source_vertices(source)
    records = tracking['records']
    if len(expected) != len(records) or any(any(a[k] != b[k] for k in a) for a,b in zip(expected,records)):
        raise ValueError('Tracking records differ from source feature/vertex identities.')
    doc = empty_annotation(entry)
    doc['marking_convention'] = source['marking_convention']
    doc['orientation'] = deepcopy(source['orientation'])
    doc['orientation']['confirmed'] = False
    doc['notes'] = ('Optical-flow proposals only. Confirm orientation and every feature manually. '
                    'Withheld features remain unannotated; no absence or review claims copied.')
    summaries = []
    for key in dict.fromkeys(r['feature_id'] for r in records):
        group = [r for r in records if r['feature_id'] == key]
        accepted = [r for r in group if r['accepted']]
        complete = len(accepted) == len(group)
        pixels = [r['candidate_xy'] for r in group] if complete else []
        reason = '' if complete else 'At least one vertex rejected; no gap bridging or partial segment.'
        if complete and len(pixels) > 1:
            pts = np.asarray(pixels)
            if np.any(np.linalg.norm(np.diff(pts, axis=0), axis=1) < 1e-6) or _polyline_crosses(pts):
                complete = False
                reason = 'Degenerate or self-intersecting proposed feature.'
        if complete:
            doc['features'][key] = dict(pixels=pixels, state='uncertain', confirmed=False,
                origin='phase3a_lk_forward_backward', tracking_quality=min(r['quality_score'] for r in group))
        summaries.append(dict(feature_id=key, kind=FEATURES[key]['kind'], vertices=len(group),
            accepted_vertices=len(accepted), proposed_in_draft=complete, withheld_reason=reason,
            min_accepted_quality=min((r['quality_score'] for r in accepted), default=None)))
    validate(doc)
    return doc, summaries
