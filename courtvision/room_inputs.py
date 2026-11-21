"""Opt-in miniature-hoop inputs for the unchanged trajectory classifiers.

This is a development profile, not a geometric made/missed rule. Only real
measurements enter the network. Court mode keeps its original input contract.
"""
import numpy as np

PROFILE = "miniature_half_time_v1"
CNN_PROFILE = "miniature_observed_window_v4"
TIME_SCALE = 0.5


def observed_short_window(sampler, xy, start, end, hoop, anchor):
    """Return a short view only when it is supported throughout by real points.

    A miniature flight can reach the floor inside the standard room window.
    A shorter view focuses on the basket, but cannot safely replace sparse
    evidence. No prediction, label or direction of travel selects this view.
    Timestamp snapping is limited to the existing one-tick tolerance.
    """
    scale = 0.375
    first = anchor-round(.75*30*scale)
    last = anchor+round(1.25*30*scale)
    if first < start or last > end:
        return None
    observed = np.flatnonzero(np.isfinite(xy).all(axis=1))+start
    if not len(observed):
        return None
    frames = np.linspace(first, last, 32).astype(int)
    for j, tick in enumerate(frames):
        nearest = observed[np.argmin(abs(observed-tick))]
        if abs(nearest-tick) <= 1:
            frames[j] = nearest
    # Every slot must be measured; repeated slots are not independent evidence.
    if not np.isfinite(xy[frames-start]).all():
        return None
    seen = np.unique(frames)
    if len(seen) < 16 or sum(seen < anchor) < 6 or sum(seen > anchor) < 6:
        return None
    raw = sampler.trajectory_features(xy, start, frames, hoop)
    raw[:, 2:4] *= scale
    return raw, dict(time_scale=scale, sampled_ticks=frames.tolist(),
                     observed=int(len(seen)), observed_before=int(sum(seen < anchor)),
                     observed_after=int(sum(seen > anchor)))


def profile_for_model(model_name):
    return CNN_PROFILE if model_name == "cnn" else PROFILE


def prepare_room_input(sampler, xy, start, end, hoop, anchor, recovery_points=()):
    """Fill supported gaps, then sample a shorter physical-time window.

    The original proposal/anchor remains authoritative. Recovery must agree
    with at least six existing measurements near the same interaction. It may
    fill a gap, never overwrite a primary observation or invent a coordinate.
    """
    xy = np.array(xy, dtype=float, copy=True)
    width = hoop[2] - hoop[0]
    if xy.shape != (end-start+1, 2) or not np.isfinite(hoop).all() or width <= 0:
        raise ValueError("Expected a finite hoop and one x/y slot per recorded tick.")
    cx = (hoop[0]+hoop[2])/2
    recovery = {int(t): np.array([x,y], float) for t,x,y in recovery_points
                if start <= t <= end and np.isfinite([x,y]).all()}
    shared = sum(np.isfinite(xy[t-start]).all() and
                 np.linalg.norm(point-xy[t-start]) < .25*width
                 for t,point in recovery.items() if abs(t-anchor) <= 15)
    fills = []
    if anchor >= start and shared >= 6:
        for t,point in recovery.items():
            if (abs(t-anchor) <= 25 and abs(point[0]-cx) <= 3*width
                    and abs(point[1]-hoop[1]) <= 3*width
                    and not np.isfinite(xy[t-start]).all()):
                xy[t-start] = point
                fills.append(t)
    if not start <= anchor <= end:
        return None, dict(profile=PROFILE, reason="insufficient_track", observed=0,
                          recovered_ticks=[], post_contact_observations=0)
    first = max(start, anchor-round(.75*30*TIME_SCALE))
    last = min(end, anchor+round(1.25*30*TIME_SCALE))
    frames = np.linspace(first, last, 32).astype(int)
    observed = np.flatnonzero(np.isfinite(xy).all(axis=1))+start
    if len(observed):
        for j,tick in enumerate(frames):
            nearest = observed[np.argmin(abs(observed-tick))]
            # A one-tick timestamp snap is not interpolation. Never leave the
            # available recording; count repeated measurements only once.
            if abs(nearest-tick) <= 1:
                frames[j] = nearest
    raw = sampler.trajectory_features(xy, start, frames, hoop)
    raw[:,2:4] *= TIME_SCALE
    seen = np.unique(frames[raw[:,4].astype(bool)])
    post = [int(t) for t in observed if anchor < t <= anchor+10
            and abs(xy[t-start,0]-cx) <= 3*width
            and abs(xy[t-start,1]-hoop[1]) <= 3*width]
    metadata = dict(profile=PROFILE, time_scale=TIME_SCALE,
                    recovered_ticks=sorted(fills), agreeing_observations=int(shared),
                    sampled_ticks=frames.tolist(), observed=int(len(seen)),
                    observed_before=int(sum(seen<anchor)), observed_after=int(sum(seen>anchor)),
                    post_contact_observations=len(post))
    return raw, metadata


def prepare_cnn_room_input(sampler, xy, start, end, hoop, anchor, recovery_points=()):
    """Select real delayed-exit evidence and widen sparse CNN inputs.

    Keep the original anchor and gap filling. A late run must occur before the
    track leaves the basket neighbourhood; a floor rebound cannot supply it.
    Neither class predictions nor scores participate in selecting an input.
    """
    recovery_points = tuple(recovery_points)
    raw, info = prepare_room_input(sampler, xy, start, end, hoop, anchor, recovery_points)
    info.update(profile=CNN_PROFILE, original_observed=info['observed'],
                delayed_contact_ticks=[], delayed_contact_supported=False)
    if raw is None:
        return raw, info
    xy = np.array(xy, dtype=float, copy=True)
    recovery = {int(t): (x, y) for t, x, y in recovery_points}
    for tick in info['recovered_ticks']:
        xy[tick-start] = recovery[tick]
    observed = np.flatnonzero(np.isfinite(xy).all(axis=1)) + start
    width = hoop[2]-hoop[0]
    cx = (hoop[0]+hoop[2])/2
    run, supported = [], []
    for tick in observed:
        if not anchor < tick <= anchor+20:
            continue
        point = xy[tick-start]
        # Stop at the first observed departure. Later re-entry may be a floor
        # rebound or retrieval. Missing coordinates are never fabricated.
        if abs(point[0]-cx) > 1.5*width or abs(point[1]-hoop[1]) > 1.5*width:
            break
        if run and tick-run[-1] > 3:
            run = []
        run.append(int(tick))
        if len(run) >= 3:
            supported = run.copy()
            break
    info.update(delayed_contact_ticks=supported, delayed_contact_supported=bool(supported))
    # Half of the 32 input slots should be distinct observations. Dense tracks
    # start with the existing one-second view; sparse tracks get the original
    # two-second training span, with real-point recovery and timestamp snapping.
    if info['observed'] < 16:
        scale = 1.0
        first = max(start, anchor-round(.75*30*scale))
        last = min(end, anchor+round(1.25*30*scale))
        frames = np.linspace(first, last, 32).astype(int)
        if len(observed):
            for j, tick in enumerate(frames):
                nearest = observed[np.argmin(abs(observed-tick))]
                if abs(nearest-tick) <= 1:
                    frames[j] = nearest
        raw = sampler.trajectory_features(xy, start, frames, hoop)
        raw[:, 2:4] *= scale
        seen = np.unique(frames[raw[:, 4].astype(bool)])
        info.update(time_scale=scale, sampled_ticks=frames.tolist(), observed=int(len(seen)),
                    observed_before=int(sum(seen < anchor)), observed_after=int(sum(seen > anchor)))
    info.update(short_window_used=False, previous_time_scale=info['time_scale'],
                previous_observed=info['observed'])
    # Preserve the existing quality gate. A short window cannot turn unsupported
    # basket evidence into a classification, or shorten a sparse expanded view.
    supported = (info['time_scale'] == TIME_SCALE and info['observed'] >= 16
                 and info['observed_before'] and info['observed_after']
                 and (info['post_contact_observations'] >= 3
                      or info['delayed_contact_supported']))
    candidate = observed_short_window(sampler, xy, start, end, hoop, anchor) if supported else None
    if candidate is not None:
        raw, selected = candidate
        info.update(selected, short_window_used=True)
    return raw, info


def score_room_input(models, xy, start, end, hoop, anchor, recovery_points, model_name):
    prepare = prepare_cnn_room_input if model_name == 'cnn' else prepare_room_input
    raw, info = prepare(models.sampler, xy, start, end, hoop, anchor, recovery_points)
    minimum = models.config["features"]["minimum_observed_points"]
    reason = "neural_model"
    if raw is None or info["observed"] < minimum or not info["observed_before"] or not info["observed_after"]:
        reason = "insufficient_track"
    elif info["post_contact_observations"] < 3 and not info.get('delayed_contact_supported', False):
        reason = "basket_interaction_not_observed"
    prediction = dict(predicted="unknown", reason=reason, observed=info["observed"])
    if reason == "neural_model":
        if model_name == 'cnn':
            # Horizontal direction should not change the outcome. Average two
            # views of the same observed trajectory, before training-time
            # normalisation inside predict(). Keep y, vy, visibility and time.
            reflected = raw.copy()
            reflected[:, [0, 2]] *= -1
            views = models.classifiers[model_name].predict(np.stack([raw, reflected]))
            score = float(np.mean([view['made_score'] for view in views]))
            prediction.update(views[0])
            prediction.update(made_score=score, predicted='made' if score >= .5 else 'missed')
            info['orientation_made_scores'] = [float(view['made_score']) for view in views]
        else:
            prediction.update(models.classifiers[model_name].predict(raw[None])[0])
    return dict(predictions={model_name:prediction}, room_input=info)
