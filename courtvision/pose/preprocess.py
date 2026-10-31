"""Release-anchored windows and normalisation for model-ready pose sequences.

Window: 1.0 s before to 0.3 s after the release on each recording's real timestamps, resampled
to 48 frames (``GRID48``). A resampled value whose neighbouring source frames are missing stays NaN.

Normalisation is one transform per sequence:
- 3D (SPL, feet, z up): rotate about the vertical so the shooter faces +y with their right at +x
  (from the shoulder and hip lines averaged over the window), centre on the mid-hip at release,
  divide by the median torso length, and mirror left-handed shooters.
- 2D (video, pixels, y down): flip y to point up, centre on the mid-hip at release, divide by the
  median torso length (joints below the confidence threshold are not used for centre or scale),
  and mirror left-handed shooters. The confidence channel is kept.
Mirroring flips the lateral axis and swaps left/right joints, so every shooter becomes
right-handed. Centring once per sequence keeps the jump and the knee drop in the data.
"""
import warnings

import numpy as np

from courtvision.pose import kinematics

GRID48 = np.linspace(-1.0, 0.3, 48)
# COCO17 index of each joint's left/right partner (nose maps to itself).
FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
LEFT_HIP, RIGHT_HIP = kinematics.JOINTS["hip"]
LEFT_SHOULDER, RIGHT_SHOULDER = kinematics.JOINTS["shoulder"]


def window(times, values, release_time, grid=GRID48):
    """values [T, ...] resampled at release_time + grid (seconds).

    NaN where a neighbouring source frame is missing or the grid point is outside the recording;
    nothing is filled across gaps.
    """
    values = np.asarray(values, float)
    flat = values.reshape(len(values), -1)
    t = release_time + np.asarray(grid, float)
    out = np.full((len(t), flat.shape[1]), np.nan)
    for column in range(flat.shape[1]):
        valid = np.isfinite(flat[:, column])
        if valid.sum() < 2:
            continue
        resampled = np.interp(t, times, np.where(valid, flat[:, column], 0.0), left=np.nan, right=np.nan)
        complete = np.interp(t, times, valid.astype(float), left=0.0, right=0.0)
        out[:, column] = np.where(complete > 0.999, resampled, np.nan)
    return out.reshape((len(t),) + values.shape[1:])


def mirror(sequence):
    """Flip the lateral axis (x) and swap left/right joints. Works on [..., 17, C]."""
    out = np.asarray(sequence, float)[..., FLIP, :].copy()
    out[..., 0] *= -1
    return out


def mid_hip(points):
    return (points[..., LEFT_HIP, :] + points[..., RIGHT_HIP, :]) / 2


def at_release(values, grid=GRID48):
    """Value of a [48, D] series at t = 0, interpolated between the grid points around the release."""
    return np.array([np.interp(0.0, grid, values[:, d]) for d in range(values.shape[1])])


def facing_rotation(sequence):
    """3x3 rotation about z that turns the shooter's right (shoulder and hip lines) to +x, so forward is +y."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        right = np.nanmean((sequence[:, RIGHT_SHOULDER] - sequence[:, LEFT_SHOULDER])
                           + (sequence[:, RIGHT_HIP] - sequence[:, LEFT_HIP]), axis=0)
    angle = np.arctan2(right[1], right[0])
    c, s = np.cos(-angle), np.sin(-angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def face_forward(sequence):
    """3D window in feet, rotated to face +y and centred horizontally on the mid-hip at release.

    Height (z) stays measured from the floor, so a virtual camera can be placed above it.
    """
    out = sequence @ facing_rotation(sequence).T
    centre = at_release(mid_hip(out))
    out[..., :2] -= centre[:2]
    return out


def normalise_3d(sequence, hand="right"):
    """[48, 17, 3] SPL window (feet) -> facing-normalised sequence in torso lengths, plus the torso length (ft)."""
    out = face_forward(sequence)
    out[..., 2] -= at_release(mid_hip(out))[2]
    torso = kinematics.torso_length(out)
    out /= torso
    return (mirror(out) if hand == "left" else out), torso


def normalise_2d(keypoints, hand="right", min_conf=0.3):
    """[48, 17, 3] image keypoints (x, y, confidence; pixels, y down) -> normalised (x, y up, confidence).

    Returns the sequence and the torso length in pixels.
    """
    keypoints = np.asarray(keypoints, float)
    xy = keypoints[..., :2] * [1.0, -1.0]
    reliable = np.where((keypoints[..., 2] >= min_conf)[..., None], xy, np.nan)
    centre = at_release(mid_hip(reliable))
    torso = kinematics.torso_length(reliable)
    out = np.concatenate([(xy - centre) / torso, keypoints[..., 2:3]], axis=-1)
    return (mirror(out) if hand == "left" else out), torso
