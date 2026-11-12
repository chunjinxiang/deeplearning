"""Causal, optional local-coordinate estimates; never edits raw observations.

Association reuses the project's shirt descriptor/IoU, with its mutual-rival
margin and size/motion gates. Unlike batch track_players, this adapter never
backfills identities: live API results are immutable. IDs name short continuity
segments, not people across occlusion/cuts. Scores are not probabilities.
"""
from collections import deque
import math

import numpy as np
import cv2

from courtvision.player_identity import _iou, shirt_descriptor


def project(H, point):
    q = np.asarray(H) @ np.r_[point, 1.]
    return q[:2] / q[2]


class TemporalPositions:
    """One Euro estimates after three unambiguous consecutive observations.

    Abrupt innovations > .075 paint units are withheld, not clamped. A rising
    box bottom then keeps contact uncertain until it returns near its previous
    projected floor level. This is a conservative heuristic, NOT jump detection.
    No predictions on missing/rejected observations; no frozen marker on jumps.
    """
    def __init__(self):
        self.tracks = []
        self.serial = 0
        self.last = None
        self.scope = None
        self.H = None

    def reset(self):
        self.tracks = []
        self.last = None
        self.H = None

    def update(self, result, frame):
        scope = result.get('calibration_id')
        stamp = result['timestamp_seconds']
        index = result['frame_index']
        reg = result['registration']
        reset = (scope != self.scope or not reg['valid'] or
                 (self.last is not None and (index != self.last[0]+1 or
                  not 0 < stamp-self.last[1] <= .2)))
        if reset:
            self.reset()
        self.scope = scope
        result['temporal'] = dict(version='local_temporal_v1', causal=True,
            method='conservative_association_one_euro', state_reset=reset,
            physical_accuracy_verified=False, identity_scope='continuous_segment_only')
        candidates = []
        for p in result['players']:
            p['association'] = dict(id=None, status='unavailable', reliable=False, score=None)
            p['position_estimate'] = dict(court_xy=None, status='unavailable',
                reasons=[], confidence='unavailable', measured_floor_contact=False,
                extrapolated=p['mapping_status']=='mapped_extrapolated', trail=[])
            if not reg['valid'] or p['court_xy'] is None:
                p['position_estimate']['reasons'] = p['reasons'] or ['registration_unavailable']
            if reg['valid'] and p['xyxy'] is not None and (p['confidence'] or 0) >= .25:
                box = np.array(p['xyxy'], dtype=float)
                candidates.append((p, box, shirt_descriptor(frame, box)))
        if not reg['valid']:
            return result
        # Warp prior boxes using the already accepted registration, for matching
        # only. No image features or camera transforms are estimated here.
        warp = None if self.H is None else np.asarray(reg['H_local_to_image']) @ self.H
        costs = np.full((len(self.tracks), len(candidates)), 1e6)
        for i, t in enumerate(self.tracks):
            old = t['box']
            predicted = old if warp is None else np.r_[project(warp, old[:2]), project(warp, old[2:])]
            for j, (_, box, descriptor) in enumerate(candidates):
                h = (box[3]-box[1]+old[3]-old[1])/2
                distance = np.linalg.norm((box[:2]+box[2:]-predicted[:2]-predicted[2:])/2)/h
                size = abs(np.log((box[3]-box[1])/(old[3]-old[1])))
                appearance = 0. if descriptor is None or t['descriptor'] is None else float(
                    cv2.compareHist(descriptor.astype('float32'), t['descriptor'].astype('float32'), cv2.HISTCMP_BHATTACHARYYA))
                if distance <= .22 and size <= .55 and appearance <= .72:
                    costs[i,j] = distance + .25*(1-_iou(predicted, box)) + .2*size + .65*appearance
        matches = {}
        for j in range(len(candidates)):
            if not len(self.tracks):
                break
            i = int(costs[:,j].argmin()); cost = costs[i,j]
            rivals = np.r_[np.delete(costs[i,:], j), np.delete(costs[:,j], i)]
            if (cost < .85 and costs[i,:].argmin() == j and
                    (not len(rivals) or rivals.min()-cost >= .12)):
                matches[j] = (self.tracks[i], float(1-cost))
        live = []
        for j, (p, box, descriptor) in enumerate(candidates):
            estimate = p['position_estimate']
            if j in matches:
                t, score = matches[j]
                t['hits'] += 1
            elif len(self.tracks) and costs[:,j].min() < .85:
                p['association']['status'] = 'ambiguous'
                estimate['reasons'] = ['association_ambiguous']
                continue  # discard affected continuity; never merge people
            else:
                if p['confidence'] < .6:
                    p['association']['status'] = 'insufficient_birth_confidence'
                    continue
                self.serial += 1
                t = dict(id=f'{scope}:T{self.serial}', hits=1, value=None, raw=None,
                         derivative=np.zeros(2), trail=deque(maxlen=12), suspect=None)
                score = None
            t.update(box=box, descriptor=descriptor)
            live.append(t)
            reliable = t['hits'] >= 3
            p['association'] = dict(id=t['id'] if reliable else None,
                status='associated' if reliable else 'tentative', reliable=reliable, score=score)
            if p['court_xy'] is None:
                t.update(value=None, raw=None, suspect=None);t['trail'].clear()
                continue
            raw = np.array(p['court_xy'])
            if not reliable:
                estimate['reasons'] = ['association_warming_up']
                continue
            dt = stamp-self.last[1] if self.last else 1/30
            if t['suspect'] is not None:
                floor = project(reg['H_local_to_image'], t['suspect']['anchor'])
                height = box[3]-box[1]
                returned = p['footpoint'][1] >= floor[1]-.018*height
                t['suspect']['settled'] = t['suspect']['settled']+1 if returned else 0
                if t['suspect']['settled'] >= 3:
                    t.update(value=None, raw=None, suspect=None)
                else:
                    # Time alone is not evidence of landing. Keep the point
                    # absent; gaps/cuts/reinitialization discard this state.
                    reasons=['floor_contact_uncertain']
                    if stamp-t['suspect']['since']>.6:reasons.append('prolonged_contact_uncertainty')
                    estimate.update(status='suppressed', confidence='low', reasons=reasons)
                    continue
            if t['raw'] is not None and np.linalg.norm(raw-t['raw']) > .075:
                t['suspect'] = dict(anchor=t['value'].copy(), since=stamp, settled=0)
                t['trail'].clear()
                estimate.update(status='suppressed', confidence='low', reasons=['abrupt_footpoint_change', 'possible_airborne_or_box_change'])
                continue
            if t['value'] is None:
                value = raw.copy();t['derivative'] = np.zeros(2)
                t['trail'].clear()
            else:
                # One Euro: 2 Hz minimum, beta .8, derivative cutoff 1 Hz.
                alpha_d = 1/(1+1/(2*math.pi*dt))
                t['derivative'] += alpha_d*((raw-t['raw'])/dt-t['derivative'])
                cutoff = 2. + .8*np.linalg.norm(t['derivative'])
                alpha = 1/(1+1/(2*math.pi*cutoff*dt))
                value = t['value']+alpha*(raw-t['value'])
            t.update(value=value, raw=raw)
            t['trail'].append(dict(frame_index=index, court_xy=value.tolist()))
            estimate.update(court_xy=value.tolist(), status='estimated', confidence='heuristic',
                reasons=['bbox_floor_contact_unverified'] + (['extrapolated'] if estimate['extrapolated'] else []),
                trail=list(t['trail']))
        self.tracks = live  # any missing observation ends continuity immediately
        self.last = (index, stamp)
        self.H = np.asarray(reg['H_image_to_local'])
        return result
