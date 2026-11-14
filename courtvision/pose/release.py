"""Release-frame detection, with and without a tracked ball.

- ``ball_release`` (SPL): among frames where the ball is within 1.5 ft of a wrist, the frame of
  maximum ball height. The shooting hand is the wrist nearer the ball at that frame.
- ``ballfree_release`` (own video, live demo): the first frame where the shooting wrist is above its
  shoulder and the elbow is within ``elbow_tolerance`` degrees of its maximum extension, where the
  maximum is taken only over frames with the wrist above the shoulder, up to the wrist's highest
  point. (A straight arm hanging down before the shot must not set the maximum.) The 15 degree
  default was chosen by comparing tolerances against the ball-based release on all SPL trials
  (pose_01 section 3.2); it is a design choice made on SPL, not a held-out result.

Both return a ``Release``. When nothing is found, frame is None and ``reason`` says why.
"""
import warnings
from dataclasses import dataclass

import numpy as np

from courtvision.pose import kinematics
from courtvision.pose.kinematics import SIDES, UP_3D


@dataclass(frozen=True)
class Release:
    frame: int | None
    time: float | None
    hand: str | None
    reason: str = ""
    hand_margin: float | None = None   # ball_release: |left - right| wrist-to-ball distance (ft)

    @property
    def found(self):
        return self.frame is not None


def not_found(reason):
    return Release(None, None, None, reason)


def ball_release(trial, radius=1.5):
    """Release for an SPLTrial from its ball track."""
    wrists = trial.coco17()[:, [kinematics.JOINTS["wrist"][0], kinematics.JOINTS["wrist"][1]]]
    if not np.isfinite(trial.ball).all(axis=1).any():
        return not_found("no ball positions")
    distance = np.linalg.norm(trial.ball[:, None] - wrists, axis=2)   # [T, 2], NaN if missing
    near = np.fmin(distance[:, 0], distance[:, 1]) <= radius
    if not near.any():
        return not_found(f"ball never within {radius} ft of a wrist")
    frame = int(np.argmax(np.where(near, trial.ball[:, 2], -np.inf)))
    left, right = distance[frame]
    hand = "left" if np.isnan(right) or left < right else "right"
    margin = float(abs(left - right)) if np.isfinite([left, right]).all() else None
    return Release(frame, float(trial.times[frame]), hand, "", margin)


def ballfree_release(points, times, side=None, up=UP_3D, elbow_tolerance=15.0, search=None):
    """Release from body motion only.

    points: [T, 17, D] COCO17 coordinates (NaN where missing). side: shooting side, or None to
    use the wrist that rises highest above its shoulder. search: optional (first, last) frame
    range, inclusive, to look in.
    """
    first, last = search if search is not None else (0, len(points) - 1)
    frames = np.arange(first, last + 1)
    rise = {s: kinematics.wrist_height(points, s, up, relative_to="shoulder")[frames] for s in SIDES}
    if side is None:
        best = {s: np.nanmax(r) if np.isfinite(r).any() else -np.inf for s, r in rise.items()}
        side = max(best, key=best.get)
    if not np.isfinite(rise[side]).any():
        return not_found("shoulder or wrist not visible")
    peak = int(np.nanargmax(rise[side]))
    if rise[side][peak] <= 0:
        return not_found("wrist never above shoulder")
    raised = rise[side][:peak + 1] > 0
    elbow = kinematics.elbow_angle(points, side)[frames][:peak + 1]
    if not np.isfinite(elbow[raised]).any():
        return not_found("elbow angle unavailable")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        extended = raised & (elbow >= np.nanmax(elbow[raised]) - elbow_tolerance)
    if not extended.any():
        return not_found("no extended elbow before the wrist peak")
    frame = int(frames[np.argmax(extended)])
    return Release(frame, float(times[frame]), side)


def own_shot_release(frames, times, keypoints, start_frame, end_frame, before=15, side=None):
    """Ball-free release for one extracted own-footage shot (pose_01 section 3.7).

    frames, times, keypoints: arrays from outputs/pose/own_keypoints/<shot_uid>.npz. The search
    covers the labelled window plus ``before`` frames, because some label sets start just before
    release. ``side`` is the player's shooting hand; without it, the wrist that rises highest, which
    picked the other wrist on 25 of 100 own shots (task 10d). ``Release.frame`` is an index into these
    arrays; ``frames[release.frame]`` is the video frame.
    """
    frames = np.asarray(frames)
    first = int(np.searchsorted(frames, max(start_frame - before, frames[0])))
    last = int(np.searchsorted(frames, min(end_frame, frames[-1])))
    points = kinematics.image_points(keypoints)
    return ballfree_release(points, times, side=side, up=kinematics.UP_IMAGE, search=(first, last))
