"""Release evidence for existing shot events; never creates or rescores a shot.

The scorer's release estimate can precede the actual launch. We look back from
its geometric trigger, require an observed departure from one persistent person,
and check that the observed flight agrees with that same event. A polynomial is
only a consistency test: no fitted points are fed into the ball tracker/scorer.
"""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import csv
import json
import math

import numpy as np


def release_observations(analysis, player_observations=None):
    """Join identities and integrity-checked detector evidence without mutation.

    Basic outputs already save the real merged detections, including detections
    rejected by the original ball tracker. Never treat interpolated points as
    observed release evidence. Unverified auxiliary files are not consumed.
    """
    from . import shot_chart as chart
    from .player_identity import track_players
    players = player_observations if player_observations is not None else track_players(analysis.observations)
    by_frame = {r['frame']: r for r in players}
    rows = deepcopy(analysis.observations)
    for row in rows:
        if row['frame'] not in by_frame:
            raise ValueError('Identity observations do not cover the scored frames.')
        row['players'] = deepcopy(by_frame[row['frame']]['players'])
        row['release_ball_candidates'] = []
        if row['ball_x'] is not None and not row['interpolated'] and row['confidence'] > 0:
            row['release_ball_candidates'].append(dict(x=row['ball_x'], y=row['ball_y'],
                confidence=row['confidence'], diameter=None, source='tracked_observation'))
    directory = Path(analysis.directory)
    integrity = directory/'basic_integrity.json'
    filename = Path(analysis.metadata.get('video', '')).stem+'_detections.csv'
    path = directory/filename
    if integrity.is_file() and path.is_file():
        hashes = json.loads(integrity.read_text(encoding='utf-8'))
        if hashes.get(filename) != chart.pipeline.sha256(path):
            raise ValueError('Release evidence detection file failed its integrity check.')
        raw = {row['frame']: [] for row in rows}
        with path.open(encoding='utf-8', newline='') as handle:
            for detection in csv.DictReader(handle):
                f = int(detection['frame'])
                if f not in raw or detection['label'] != 'ball' or float(detection['confidence']) < .2:
                    continue
                x1, y1, x2, y2 = [float(detection[k]) for k in ('x1','y1','x2','y2')]
                raw[f].append(dict(x=(x1+x2)/2, y=(y1+y2)/2,
                    diameter=(x2-x1+y2-y1)/2, confidence=float(detection['confidence']),
                    source='saved_detector_observation'))
        for row in rows:
            if raw[row['frame']]:
                row['release_ball_candidates'] = raw[row['frame']]
    return rows


def _distance(ball, player):
    x1, y1, x2, y2 = player['xyxy']
    h = y2-y1
    if h <= 0 or ball['y'] > y1+.65*h:
        return math.inf
    return math.hypot(max(x1-ball['x'], 0, ball['x']-x2),
                      max(y1-ball['y'], 0, ball['y']-(y1+.5*h)))/h


def _observed_ball(row):
    candidates = row.get('release_ball_candidates')
    if candidates is None:
        if row.get('ball_x') is None or row.get('interpolated') or row.get('confidence', 0) <= 0:
            return None
        candidates = [dict(x=row['ball_x'], y=row['ball_y'], diameter=None,
                           source='tracked_observation', confidence=row['confidence'])]
    # Multiple ball candidates are not resolved by proximity to a desired player.
    if len(candidates) != 1:
        return None
    return {**candidates[0], 'frame': row['frame']}


def associate_shooter(shot, observations, options=None):
    options = options or {}
    trigger = int(shot.get('geometric_start_frame', shot['start_frame']))
    first = max(0, trigger-int(options.get('lookback_frames', 60)),
                int(options.get('previous_event_end', -1))+1)
    last = min(trigger+3, shot['end_frame'])
    window = [r for r in observations if first <= r['frame'] <= last]
    by_frame = {r['frame']: r for r in observations}
    balls = [b for row in window if (b := _observed_ball(row)) is not None]
    result = dict(shooter_status='unknown_shooter', shooter_id=None, association_score=0.,
        association_evidence_frames=0, association_reason='no_observed_release_transition',
        estimated_release_frame=None, pipeline_release_frame=shot.get('release_frame'),
        release_quality='unsupported', release_window_start=None, release_window_end=None,
        location_frame=None, foot_x=None, foot_y=None, identity_score=None,
        association_ball_source=None, association_frames=[], flight_fit_error_px=None,
        flight_max_observation_gap=None, ground_contact_reason=None,
        proximity_evidence_frames=0, association_diagnostics=[])
    candidates, rejected = [], []
    margin = float(options.get('ambiguity_margin_heights', .15))

    def ownership(ball):
        players = by_frame[ball['frame']]['players']
        distances = sorted((_distance(ball, p), j) for j, p in enumerate(players)
                           if p['confidence'] >= .25)
        if not distances or distances[0][0] > .5:
            return None, None, None
        d, j = distances[0]
        p = players[j]
        if not p.get('player_id') or (len(distances) > 1 and distances[1][0]-d < margin):
            return None, d, None
        return p['player_id'], d, p

    for i, ball in enumerate(balls[:-1]):
        pid, distance, player = ownership(ball)
        if pid is None or distance > .2:
            continue
        following = balls[i+1]
        next_pid, next_distance, _ = ownership(following)
        gap = following['frame']-ball['frame']
        first_departure = (i == 0 or ball['frame']-balls[i-1]['frame'] > 7)
        # Witness a transition out of the upper body, or the first very close
        # observation of an already departing ball. A long hidden handoff stays
        # unresolved, even when possession earlier in the window looks obvious.
        if (next_pid != pid or next_distance < .12
                or (distance > .12 and not first_departure)
                or following['y'] >= ball['y']):
            continue
        if gap > 7:
            rejected.append(dict(frame=ball['frame'], player_id=pid, stage=1,
                reason='release_hidden_by_observation_gap', missing_frames=gap-1))
            continue
        flight = [ball]
        for b in balls[i+1:]:
            if b['frame']-flight[-1]['frame'] > 12:
                break
            flight.append(b)
        if len(flight) < 5 or flight[-1]['frame'] < trigger:
            rejected.append(dict(frame=ball['frame'], player_id=pid, stage=2,
                reason='release_flight_not_connected_to_event'))
            continue
        t = np.array([b['frame']-ball['frame'] for b in flight], float)
        xy = np.array([[b['x'], b['y']] for b in flight])
        xfit, yfit = np.polyfit(t, xy[:,0], 1), np.polyfit(t, xy[:,1], 2)
        prediction = np.column_stack([np.polyval(xfit,t), np.polyval(yfit,t)])
        error = float(np.linalg.norm(prediction-xy, axis=1).max())
        h = player['xyxy'][3]-player['xyxy'][1]
        diameters = [b['diameter'] for b in flight if b.get('diameter')]
        diameter = float(np.median(diameters)) if diameters else .1*h
        # A free-flight ascent slows toward the apex. A dribble, stationary held
        # ball, major direction change or unrelated ball does not meet this gate.
        if (error > .5*diameter or yfit[0] <= 0 or yfit[1] >= -2
                or xy[0,1]-xy[:,1].min() < .3*h):
            rejected.append(dict(frame=ball['frame'], player_id=pid, stage=3,
                reason='release_flight_inconsistent', error_px=error))
            continue
        near = [(b, ownership(b)) for b in flight if b['frame']-ball['frame'] <= 10]
        support = [b for b, (owner, _, _) in near if owner == pid]
        possible = [b for b, (_, d, _) in near if d is not None]
        score = len(support)/max(1, len(possible))
        separated = [b for b in flight if _distance(b, player) >= .2 and b['y'] < ball['y']]
        if len(support) < 3 or score < .8 or len(separated) < 2:
            rejected.append(dict(frame=ball['frame'], player_id=pid, stage=4,
                reason='insufficient_observed_release_support', support_frames=[b['frame'] for b in support],
                support_ratio=score))
            continue
        candidates.append(dict(pid=pid, ball=ball, following=following, player=player,
            support=support, score=score, error=error,
            max_gap=max(b['frame']-a['frame']-1 for a,b in zip(flight,flight[1:])),
            quality='first_observed_departure' if distance > .12 else 'observed_departure'))
    identities = {c['pid'] for c in candidates}
    if len(identities) > 1:
        result['association_reason'] = 'competing_release_tracks'
    elif candidates:
        best = min(candidates, key=lambda c: c['ball']['frame'])
        release = best['ball']['frame']
        pid = best['pid']
        result.update(shooter_id=pid, shooter_status='associated_estimate',
            association_reason='unique_observed_departure_and_consistent_flight',
            association_score=best['score'], association_evidence_frames=len(best['support']),
            estimated_release_frame=release, release_quality=best['quality'],
            release_window_start=release, release_window_end=best['following']['frame'],
            identity_score=best['player'].get('identity_score'),
            association_ball_source=','.join(sorted({b['source'] for b in best['support']})),
            association_frames=[b['frame'] for b in best['support']],
            flight_fit_error_px=best['error'], flight_max_observation_gap=best['max_gap'])
        feet = []
        for f in range(max(0, release-8), release+1):
            for p in by_frame.get(f, {}).get('players', []):
                if p.get('player_id') == pid:
                    x1, y1, x2, y2 = p['xyxy']
                    feet.append((f, (x1+x2)/2, y2, y2-y1))
        if len(feet) >= 3:
            samples = np.array(feet)
            spread = np.ptp(samples[:,1:3], axis=0)/np.median(samples[:,3])
            if spread[0] <= .12 and spread[1] <= .04:
                # Choose an actual pre-departure detection, not a fitted or
                # interpolated ground point. Feet must be temporally stable.
                f, x, y, _ = feet[-2]
                result.update(location_frame=f, foot_x=x, foot_y=y,
                              ground_contact_reason='stable_observed_pre_departure_feet')
            else:
                result['ground_contact_reason'] = 'moving_or_airborne_ground_contact'
        else:
            result['ground_contact_reason'] = 'insufficient_observed_ground_contact'
    if result['shooter_id'] is None:
        owners = [ownership(b)[0] for b in balls]
        counts = Counter(p for p in owners if p is not None)
        result['proximity_evidence_frames'] = max(counts.values(), default=0)
        if not counts:
            result['association_reason'] = 'no_unambiguous_ball_player_evidence'
        elif rejected:
            best_rejection = max(rejected, key=lambda r: r['stage'])
            result['association_reason'] = best_rejection['reason']
            result['association_evidence_frames'] = len(best_rejection.get('support_frames', []))
    result['association_diagnostics'] = rejected
    result['exclusion_reason'] = (result['association_reason'] if result['shooter_id'] is None else
                                  result['ground_contact_reason'] if result['location_frame'] is None else '')
    return result
