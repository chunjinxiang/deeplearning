"""Joint angles and heights from COCO17 keypoints, in 3D (SPL) or 2D (video).

All functions take coordinates [..., 17, D] in COCO17 order with NaN for missing joints:
D = 3 for SPL (feet, z up; use ``SPLTrial.coco17()``) or D = 2 for video (pixels, y down; use
``image_points`` to drop low-confidence joints). ``up`` gives the vertical direction:
``UP_3D`` or ``UP_IMAGE``. NaN propagates; nothing is filled.
"""
import numpy as np

UP_3D = np.array([0.0, 0.0, 1.0])
UP_IMAGE = np.array([0.0, -1.0])
SIDES = ("left", "right")
JOINTS = {"shoulder": (5, 6), "elbow": (7, 8), "wrist": (9, 10),
          "hip": (11, 12), "knee": (13, 14), "ankle": (15, 16)}


def joint(points, name, side):
    return points[..., JOINTS[name][SIDES.index(side)], :]


def image_points(keypoints, min_conf=0.3):
    """YOLO keypoints [..., 17, 3] (x, y, conf) -> [..., 17, 2] with NaN below min_conf."""
    keypoints = np.asarray(keypoints, float)
    xy = keypoints[..., :2].copy()
    xy[~(keypoints[..., 2] >= min_conf)] = np.nan
    return xy


def joint_angle(a, b, c):
    """Angle ABC at b in degrees; NaN if any point is missing or two points coincide."""
    u, v = np.asarray(a, float) - b, np.asarray(c, float) - b
    norms = np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cosine = np.sum(u * v, axis=-1) / norms
    cosine = np.where(norms > 1e-9, cosine, np.nan)
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def elbow_angle(points, side):
    """Shoulder-elbow-wrist angle; 180 is a straight arm."""
    return joint_angle(joint(points, "shoulder", side), joint(points, "elbow", side), joint(points, "wrist", side))


def knee_angle(points, side):
    """Hip-knee-ankle angle; 180 is a straight leg."""
    return joint_angle(joint(points, "hip", side), joint(points, "knee", side), joint(points, "ankle", side))


def shoulder_elevation(points, side):
    """Hip-shoulder-elbow angle: 0 with the arm along the trunk, 180 with the arm straight up."""
    return joint_angle(joint(points, "hip", side), joint(points, "shoulder", side), joint(points, "elbow", side))


def torso_length(points):
    """Median distance from mid-shoulder to mid-hip over all frames."""
    shoulders = (joint(points, "shoulder", "left") + joint(points, "shoulder", "right")) / 2
    hips = (joint(points, "hip", "left") + joint(points, "hip", "right")) / 2
    lengths = np.linalg.norm(shoulders - hips, axis=-1)
    return float(np.nanmedian(lengths)) if np.isfinite(lengths).any() else np.nan


def wrist_height(points, side, up=UP_3D, relative_to="hip", normalise=False):
    """Height of one wrist above the mid-hip (or the same-side shoulder) along ``up``.

    Units are those of the points (feet or pixels), or torso lengths with normalise=True.
    """
    if relative_to == "hip":
        reference = (joint(points, "hip", "left") + joint(points, "hip", "right")) / 2
    elif relative_to == "shoulder":
        reference = joint(points, "shoulder", side)
    else:
        raise ValueError("relative_to must be 'hip' or 'shoulder'.")
    height = (joint(points, "wrist", side) - reference) @ np.asarray(up, float)
    return height / torso_length(points) if normalise else height
