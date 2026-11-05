"""Synthetic form faults on facing-normalised 3D sequences.

Input: [48, 17, 3] sequences from ``preprocess.normalise_3d`` (torso lengths; the shooter faces +y,
their right is +x, z is up; everyone is right-handed after mirroring), sampled at ``GRID48``
seconds from release. Each fault has a magnitude, ramps in and out smoothly over its phase and
returns ``(faulted, labels)``, where labels hold the fault type, magnitude, unit, affected joints and
affected frames. Magnitude 0 returns an unchanged copy.

Bones are kept by construction: limbs are moved by rotations about their parent joint, and legs
are re-solved with each frame's own thigh and shank lengths, so every bone keeps the length it has
in the same frame of the original (SPL bone lengths vary from frame to frame, so the check is
per frame). ``timing_shift`` moves the upper body of another time rigidly into the current pelvis
frame, then restores the frame's own hip-shoulder lengths and shoulder width (a few constraint
projection passes) and rebuilds the arms with the frame's own lengths.

The load phase of ``reduced_knee_bend`` is the whole window before release, because the deepest
knee bend comes 0.25-0.85 s before release depending on the player (pose_01 section 3.3).
"""
import numpy as np

from courtvision.pose import kinematics
from courtvision.pose.extract import EDGES
from courtvision.pose.preprocess import GRID48
from courtvision.pose.spl import COCO17

NOSE, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 0, 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 11, 12, 13, 14, 15, 16
LATERAL, FORWARD = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
PHASES = {"elbow_flare": (-0.4, 0.05), "reduced_knee_bend": (-1.0, 0.0), "short_follow_through": (0.0, 0.3),
          "timing_shift": (-1.0, 0.3), "guide_hand_push": (-0.15, 0.1)}


# ---------------------------------------------------------------- helpers

def ramp(times, start, end, rise=0.08):
    """Weight 0..1 over [start, end] with raised-cosine edges of ``rise`` seconds (no edge at the window end)."""
    times = np.asarray(times, float)
    weight = np.zeros_like(times)
    inside = (times >= start) & (times <= end)
    up = np.clip((times - start) / rise, 0, 1) if start > times[0] else np.ones_like(times)
    down = np.clip((end - times) / rise, 0, 1) if end < times[-1] else np.ones_like(times)
    weight[inside] = (0.5 - 0.5 * np.cos(np.pi * np.minimum(up, down)))[inside]
    return weight


def rotate(points, pivot, axis, angle):
    """Rotate points [..., 3] about ``pivot`` around unit ``axis`` by ``angle`` radians (Rodrigues)."""
    v = points - pivot
    axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    cos, sin = np.cos(angle)[..., None], np.sin(angle)[..., None]
    return (pivot + v * cos + np.cross(axis, v) * sin
            + axis * np.sum(axis * v, axis=-1, keepdims=True) * (1 - cos))


def bone_lengths(sequence):
    """[T, 12] lengths of the COCO17 bones in ``extract.EDGES``."""
    return np.stack([np.linalg.norm(sequence[:, a] - sequence[:, b], axis=-1) for a, b in EDGES], axis=1)


def max_bone_change(original, faulted):
    """Largest per-frame relative change of any bone length."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(np.nanmax(np.abs(bone_lengths(faulted) / bone_lengths(original) - 1)))


def labels(kind, magnitude, unit, joints, weight):
    return {"type": kind, "magnitude": float(magnitude), "unit": unit,
            "joints": [COCO17[j] for j in joints], "frames": np.flatnonzero(weight > 0).tolist()}


def unchanged(sequence, kind, magnitude, unit, joints):
    return sequence.copy(), labels(kind, magnitude, unit, joints, np.zeros(len(sequence)))


# ---------------------------------------------------------------- faults

def elbow_flare(sequence, degrees, times=GRID48):
    """Shooting elbow further out: rotate the shooting arm about the shoulder around the forward axis."""
    joints = [R_ELBOW, R_WRIST]
    if degrees == 0:
        return unchanged(sequence, "elbow_flare", degrees, "deg", joints)
    weight = ramp(times, *PHASES["elbow_flare"])
    out = sequence.copy()
    rows = weight > 0
    shoulder = out[rows, R_SHOULDER][:, None]
    angle = np.radians(degrees) * weight[rows][:, None]
    out[np.ix_(rows, joints)] = rotate(out[np.ix_(rows, joints)], shoulder, FORWARD, angle)
    return out, labels("elbow_flare", degrees, "deg", joints, weight)


def rotate_2d(points, pivot, angle):
    """Rotate points [..., 2] about ``pivot`` by ``angle`` radians (counter-clockwise with y up)."""
    v = points - pivot
    cos, sin = np.cos(angle)[..., None], np.sin(angle)[..., None]
    return pivot + np.concatenate([v[..., :1] * cos - v[..., 1:] * sin, v[..., :1] * sin + v[..., 1:] * cos], axis=-1)


def elbow_flare_2d(sequence, degrees, times=GRID48):
    """``elbow_flare`` on a normalised 2D window [48, 17, C] (x, y up; right-handed after mirroring) seen from
    behind the shooter: the shooting arm rotates about the shoulder in the image plane, away from the body."""
    joints = [R_ELBOW, R_WRIST]
    if degrees == 0:
        return unchanged(sequence, "elbow_flare_2d", degrees, "deg", joints)
    weight = ramp(times, *PHASES["elbow_flare"])
    out = np.array(sequence, float)
    shoulder = out[:, R_SHOULDER, :2]
    for joint in joints:
        out[:, joint, :2] = rotate_2d(out[:, joint, :2], shoulder, -np.radians(degrees) * weight)
    return out, labels("elbow_flare_2d", degrees, "deg", joints, weight)


def short_follow_through_2d(sequence, fraction, times=GRID48):
    """``short_follow_through`` on a normalised 2D window: after release the forearm rotates about the elbow,
    in the image plane, towards 90 degrees from the upper arm as seen in the image."""
    joints = [R_WRIST]
    if fraction == 0:
        return unchanged(sequence, "short_follow_through_2d", fraction, "fraction", joints)
    weight = ramp(times, *PHASES["short_follow_through"], rise=0.05)
    out = np.array(sequence, float)
    shoulder, elbow, wrist = out[:, R_SHOULDER, :2], out[:, R_ELBOW, :2], out[:, R_WRIST, :2]
    upper, fore = shoulder - elbow, wrist - elbow
    cosine = np.sum(upper * fore, axis=1) / (np.linalg.norm(upper, axis=1) * np.linalg.norm(fore, axis=1))
    angle = np.arccos(np.clip(cosine, -1, 1))
    towards_upper = -np.sign(upper[:, 0] * fore[:, 1] - upper[:, 1] * fore[:, 0])
    out[:, R_WRIST, :2] = rotate_2d(wrist, elbow, towards_upper * fraction * weight * np.clip(angle - np.pi / 2, 0, None))
    return out, labels("short_follow_through_2d", fraction, "fraction", joints, weight)


def solve_knee(hip, ankle, thigh, shank, bend_towards):
    """Knee position for given hip and ankle with fixed segment lengths, bending like ``bend_towards``."""
    axis = hip - ankle
    distance = np.linalg.norm(axis, axis=-1, keepdims=True)
    axis = axis / distance
    distance = np.minimum(distance, thigh[:, None] + shank[:, None] - 1e-9)
    along = (shank[:, None] ** 2 - thigh[:, None] ** 2 + distance ** 2) / (2 * distance)
    across = np.sqrt(np.clip(shank[:, None] ** 2 - along ** 2, 0, None))
    side = bend_towards - ankle
    side = side - axis * np.sum(side * axis, axis=-1, keepdims=True)
    side = side / np.linalg.norm(side, axis=-1, keepdims=True)
    return ankle + along * axis + across * side


def reduced_knee_bend(sequence, fraction, times=GRID48):
    """Shallower knee bend in the load phase: feet stay planted, the pelvis and upper body rise."""
    joints = [L_HIP, R_HIP, L_KNEE, R_KNEE] + list(range(0, 11))
    if fraction == 0:
        return unchanged(sequence, "reduced_knee_bend", fraction, "fraction", joints)
    weight = ramp(times, *PHASES["reduced_knee_bend"])
    out = sequence.copy()
    rows = np.flatnonzero(weight > 0)
    legs = ((L_HIP, L_KNEE, L_ANKLE), (R_HIP, R_KNEE, R_ANKLE))
    shift = []
    for hip, knee, ankle in legs:
        h, k, a = sequence[rows, hip], sequence[rows, knee], sequence[rows, ankle]
        thigh, shank = np.linalg.norm(h - k, axis=1), np.linalg.norm(k - a, axis=1)
        flexion = np.pi - np.radians(kinematics.joint_angle(h, k, a))
        angle = np.pi - flexion * (1 - fraction * weight[rows])
        reach = np.sqrt(thigh ** 2 + shank ** 2 - 2 * thigh * shank * np.cos(angle))
        direction = (h - a) / np.linalg.norm(h - a, axis=1, keepdims=True)
        shift.append(a + reach[:, None] * direction - h)
    shift = np.nanmean(shift, axis=0)                           # pelvis moves as one rigid body
    upper = [j for j in range(17) if j not in (L_KNEE, R_KNEE, L_ANKLE, R_ANKLE)]
    out[np.ix_(rows, upper)] += shift[:, None]
    for hip, knee, ankle in legs:
        thigh = np.linalg.norm(sequence[rows, hip] - sequence[rows, knee], axis=1)
        shank = np.linalg.norm(sequence[rows, knee] - sequence[rows, ankle], axis=1)
        out[rows, knee] = solve_knee(out[rows, hip], out[rows, ankle], thigh, shank, sequence[rows, knee])
    return out, labels("reduced_knee_bend", fraction, "fraction", joints, weight)


def short_follow_through(sequence, fraction, times=GRID48):
    """After release the shooting elbow bends back towards 90 degrees instead of staying extended."""
    joints = [R_WRIST]
    if fraction == 0:
        return unchanged(sequence, "short_follow_through", fraction, "fraction", joints)
    weight = ramp(times, *PHASES["short_follow_through"], rise=0.05)
    out = sequence.copy()
    rows = weight > 0
    s, e, w = sequence[rows, R_SHOULDER], sequence[rows, R_ELBOW], sequence[rows, R_WRIST]
    elbow = np.radians(kinematics.joint_angle(s, e, w))
    bend = fraction * weight[rows] * np.clip(elbow - np.pi / 2, 0, None)
    axis = np.cross(w - e, s - e)                               # rotating forearm towards upper arm
    straight = np.linalg.norm(axis, axis=1) < 1e-9
    axis[straight] = -LATERAL                                    # straight arm: flex in the sagittal plane
    out[rows, R_WRIST] = rotate(w, e, axis, bend)
    return out, labels("short_follow_through", fraction, "fraction", joints, weight)


def pelvis_frames(sequence):
    """Per-frame mid-hip and rotation [T, 3, 3] whose columns are the horizontal hip line, forward and up."""
    origin = (sequence[:, L_HIP] + sequence[:, R_HIP]) / 2
    across = sequence[:, R_HIP] - sequence[:, L_HIP]
    across[:, 2] = 0
    across /= np.linalg.norm(across, axis=1, keepdims=True)
    up = np.broadcast_to([0.0, 0.0, 1.0], across.shape)
    return origin, np.stack([across, np.cross(up, across), up], axis=-1)


def unit(vectors):
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def timing_shift(sequence, milliseconds, times=GRID48, passes=20):
    """Upper body runs ``milliseconds`` late (positive) or early (negative) relative to the legs."""
    joints = list(range(0, 11))
    if milliseconds == 0:
        return unchanged(sequence, "timing_shift", milliseconds, "ms", joints)
    shifted_times = np.clip(times - milliseconds / 1000, times[0], times[-1])
    shifted = np.stack([[np.interp(shifted_times, times, sequence[:, j, d]) for d in range(3)]
                        for j in range(17)], axis=0).transpose(2, 0, 1)
    # Upper body of the shifted time, carried rigidly into the current pelvis frame.
    origin, rotation = pelvis_frames(sequence)
    origin_s, rotation_s = pelvis_frames(shifted)
    local = np.einsum("tji,tkj->tki", rotation_s, shifted - origin_s[:, None])
    moved = origin[:, None] + np.einsum("tij,tkj->tki", rotation, local)

    def length(a, b):
        return np.linalg.norm(sequence[:, a] - sequence[:, b], axis=1, keepdims=True)

    out = sequence.copy()
    left, right = moved[:, L_SHOULDER].copy(), moved[:, R_SHOULDER].copy()
    width = length(L_SHOULDER, R_SHOULDER)
    for _ in range(passes):                     # satisfy hip-shoulder lengths and shoulder width together
        left = sequence[:, L_HIP] + length(L_HIP, L_SHOULDER) * unit(left - sequence[:, L_HIP])
        right = sequence[:, R_HIP] + length(R_HIP, R_SHOULDER) * unit(right - sequence[:, R_HIP])
        across = right - left
        correction = (np.linalg.norm(across, axis=1, keepdims=True) - width) / 2 * unit(across)
        left, right = left + correction, right - correction
    out[:, L_SHOULDER], out[:, R_SHOULDER] = left, right
    for shoulder, elbow, wrist in ((L_SHOULDER, L_ELBOW, L_WRIST), (R_SHOULDER, R_ELBOW, R_WRIST)):
        out[:, elbow] = out[:, shoulder] + length(shoulder, elbow) * unit(moved[:, elbow] - moved[:, shoulder])
        out[:, wrist] = out[:, elbow] + length(elbow, wrist) * unit(moved[:, wrist] - moved[:, elbow])
    middle = (out[:, L_SHOULDER] + out[:, R_SHOULDER]) / 2
    middle_moved = (moved[:, L_SHOULDER] + moved[:, R_SHOULDER]) / 2
    out[:, 0:5] = moved[:, 0:5] + (middle - middle_moved)[:, None]
    weight = np.ones(len(times))
    return out, labels("timing_shift", milliseconds, "ms", joints, weight)


def guide_hand_push(sequence, centimetres, torso_cm, times=GRID48):
    """Guide hand pushes sideways at release: the guide arm swings about its shoulder towards the shooting side."""
    joints = [L_ELBOW, L_WRIST]
    if centimetres == 0:
        return unchanged(sequence, "guide_hand_push", centimetres, "cm", joints)
    weight = ramp(times, *PHASES["guide_hand_push"], rise=0.05)
    out = sequence.copy()
    rows = weight > 0
    s, w = sequence[rows, L_SHOULDER], sequence[rows, L_WRIST]
    target = w + LATERAL * (centimetres / torso_cm) * weight[rows][:, None]
    a, b = w - s, target - s
    axis = np.cross(a, b)
    cosine = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    angle = np.arccos(np.clip(cosine, -1, 1))
    turning = np.linalg.norm(axis, axis=1) > 1e-12
    moved = out[np.ix_(rows, joints)]
    moved[turning] = rotate(moved[turning], s[turning][:, None], axis[turning][:, None], angle[turning][:, None])
    out[np.ix_(rows, joints)] = moved
    return out, labels("guide_hand_push", centimetres, "cm", joints, weight)


FAULTS = {"elbow_flare": elbow_flare, "reduced_knee_bend": reduced_knee_bend,
          "short_follow_through": short_follow_through, "timing_shift": timing_shift,
          "guide_hand_push": guide_hand_push}
MAGNITUDES = {"elbow_flare": [0, 5, 10, 15, 20], "reduced_knee_bend": [0, 0.15, 0.3, 0.45, 0.6],
              "short_follow_through": [0, 0.2, 0.4, 0.6, 0.8], "timing_shift": [-111, -83, -55, -28, 28, 55, 83, 111],
              "guide_hand_push": [0, 3, 6, 9, 12]}


AFFECTED_JOINTS = {"elbow_flare": [R_ELBOW, R_WRIST],
                   "reduced_knee_bend": [L_HIP, R_HIP, L_KNEE, R_KNEE] + list(range(0, 11)),
                   "short_follow_through": [R_WRIST], "timing_shift": list(range(0, 11)),
                   "guide_hand_push": [L_ELBOW, L_WRIST]}
RISE = {"short_follow_through": 0.05, "guide_hand_push": 0.05}


def affected(kind, magnitude, times=GRID48):
    """(joint indices, frame indices) a fault changes, as in its labels, without needing a sequence."""
    if magnitude == 0:
        return AFFECTED_JOINTS[kind], []
    if kind == "timing_shift":
        return AFFECTED_JOINTS[kind], list(range(len(times)))
    weight = ramp(times, *PHASES[kind], rise=RISE.get(kind, 0.08))
    return AFFECTED_JOINTS[kind], np.flatnonzero(weight > 0).tolist()


def inject(sequence, kind, magnitude, torso_cm=None, times=GRID48):
    if kind == "guide_hand_push":
        return guide_hand_push(sequence, magnitude, torso_cm, times)
    return FAULTS[kind](sequence, magnitude, times)


# ---------------------------------------------------------------- measured effect

def frontal_abduction(sequence):
    """Shooting upper-arm angle away from vertical in the frontal (x-z) plane, degrees, outward positive."""
    arm = sequence[:, R_ELBOW] - sequence[:, R_SHOULDER]
    return np.degrees(np.arctan2(arm[:, 0], arm[:, 2]))


def knee_flexion_depth(sequence, times=GRID48):
    """Deepest knee flexion (180 - angle) in the load phase, mean of both legs, degrees."""
    phase = (times >= PHASES["reduced_knee_bend"][0]) & (times <= 0)
    knees = [kinematics.knee_angle(sequence, side)[phase] for side in kinematics.SIDES]
    return float(np.nanmean([180 - np.nanmin(k) for k in knees]))


def extension_lag(sequence, times=GRID48):
    """Time of fastest shooting-elbow extension minus time of fastest knee extension, ms."""
    elbow = np.gradient(kinematics.elbow_angle(sequence, "right"), times)
    knee = np.gradient(np.nanmean([kinematics.knee_angle(sequence, s) for s in kinematics.SIDES], axis=0), times)
    return float((times[np.nanargmax(elbow)] - times[np.nanargmax(knee)]) * 1000)


def measured_change(kind, original, faulted, torso_cm=None, times=GRID48):
    """One number per fault that should track its magnitude."""
    if kind == "elbow_flare":
        return float(np.nanmax(frontal_abduction(faulted) - frontal_abduction(original)))
    if kind == "reduced_knee_bend":
        return 1 - knee_flexion_depth(faulted, times) / knee_flexion_depth(original, times)
    if kind == "short_follow_through":
        after = times > 0
        return float(np.nanmean(kinematics.elbow_angle(original, "right")[after]
                                - kinematics.elbow_angle(faulted, "right")[after]))
    if kind == "timing_shift":
        return extension_lag(faulted, times) - extension_lag(original, times)
    if kind == "guide_hand_push":
        return float(np.nanmax(faulted[:, L_WRIST, 0] - original[:, L_WRIST, 0]) * torso_cm)
    raise ValueError(kind)
