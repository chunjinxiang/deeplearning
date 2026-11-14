"""Virtual cameras: project 3D SPL sequences to 2D like a phone or webcam would see them.

Coordinates come from ``preprocess.face_forward`` (feet; the shooter faces +y with their right at
+x, the mid-hip at release is at x = y = 0, z is height above the floor). A camera stands
``distance`` metres from that point at ``height`` metres. Yaw 0 places it directly behind the
shooter looking where they face, as in the own footage; positive yaw moves it towards the
shooter's right. Positive pitch tilts it downwards. Projection is a pinhole with unit focal
length, then ``preprocess.normalise_2d`` (so the result does not depend on image size).
"""
from dataclasses import dataclass

import numpy as np

from courtvision.pose import preprocess

FEET_TO_METRES = 0.3048
RANGES = {"yaw": (-70.0, 70.0), "pitch": (-5.0, 25.0), "distance": (4.0, 15.0), "height": (0.8, 2.2)}


@dataclass(frozen=True)
class Camera:
    yaw: float        # degrees
    pitch: float      # degrees, positive looks down
    distance: float   # metres, horizontal, to the mid-hip at release
    height: float     # metres above the floor

    def axes(self):
        """Camera position and its right, up and forward unit vectors (metres, world frame)."""
        yaw, pitch = np.radians(self.yaw), np.radians(self.pitch)
        position = np.array([self.distance * np.sin(yaw), -self.distance * np.cos(yaw), self.height])
        right = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        forward = np.array([-np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), -np.sin(pitch)])
        up = np.cross(right, forward)
        return position, right, up, forward


def random_camera(rng):
    return Camera(**{name: float(rng.uniform(low, high)) for name, (low, high) in RANGES.items()})


def project(points_ft, camera):
    """[..., 17, 3] points in feet -> image points [..., 17, 3] (x, y down, confidence 1; NaN joints get 0)."""
    position, right, up, forward = camera.axes()
    relative = np.asarray(points_ft, float) * FEET_TO_METRES - position
    depth = relative @ forward
    if np.nanmin(depth) <= 0:
        raise ValueError("A joint is behind the camera.")
    x = (relative @ right) / depth
    y = -(relative @ up) / depth
    confidence = np.isfinite(x).astype(float)
    return np.stack([x, y, confidence], axis=-1)


def augment(sequence_2d, rng, noise=0.0, dropout=0.0):
    """Gaussian keypoint noise (in normalised units) and random joint dropout (NaN, confidence 0)."""
    out = np.array(sequence_2d, float)
    out[..., :2] += rng.normal(0.0, noise, out[..., :2].shape) if noise else 0.0
    if dropout:
        dropped = rng.random(out.shape[:-1]) < dropout
        out[dropped, :2] = np.nan
        out[dropped, 2] = 0.0
    return out


def virtual_view(sequence_ft, camera, rng=None, noise=0.0, dropout=0.0):
    """Facing-forward 3D window (feet) -> normalised 2D sequence [48, 17, 3] seen by ``camera``.

    SPL shooters are all right-handed, so no mirroring is needed after projection.
    """
    view, _ = preprocess.normalise_2d(project(sequence_ft, camera), hand="right")
    if noise or dropout:
        view = augment(view, rng or np.random.default_rng(), noise, dropout)
    return view
