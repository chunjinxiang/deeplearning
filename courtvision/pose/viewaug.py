"""Task 10e: view-augmented enrolment. Queries stay raw 2D; only the references are lifted and rendered.

Each reference is lifted to 3D by frozen MotionBERT and turned about the image's vertical axis, and the turn's movement
of each joint is added to the real 2D reference. So view 0 is the reference itself, MotionBERT's own 2D error is not
added, and the eyes and ears (no H36M joint of their own) move with the head. Then ``preprocess.normalise_2d``, as for
B2. Rendering is orthographic, and the root's depth is unknown: it counts as level with the release position.

Scores, with B2 against the rendered views:
- ``nearest``: the view with the smallest mean distance to its references in B2's whitened PCA space, then B2 against
  that view. B2 is trained across views, so this space hides view and the pick is poor.
- ``nearest-raw``: the same with unwhitened distance, which does find the view (true 3D: a shot at +45 picks +40).
- ``min``: the lowest B2 distance over all views.

``aligned`` first turns each reference to the set's median facing, from the lifted hips and shoulders. It is for
references taken from different cameras, where the same turn of every reference never lines them up.
"""
import numpy as np

from courtvision.pose import baselines, dense, evaluate, live, motionbert, preprocess, train

YAWS = tuple(range(-60, 61, 10))
PITCHES = (-10.0, 0.0, 10.0)
ROOT = motionbert.ROOT_JOINT


def true_lift(sequences, root_depth=False):
    """What a perfect lift would give from canonical 3D windows [n, 48, 17, 3+]: H36M, x right, y up, depth away from a
    camera behind the shooter. ``root_depth`` keeps the root's forward travel, which no root-relative model can see."""
    points = motionbert.coco_to_h36m_3d(np.asarray(sequences)[..., :3])
    relative = points - points[:, :, ROOT:ROOT + 1]
    out = np.stack([relative[..., 0], relative[..., 2], relative[..., 1]], axis=-1).astype(float)
    if root_depth:
        out[..., 2] += points[:, :, ROOT:ROOT + 1, 1]
    return out


def to_reference_units(output, scale):
    """Model output [n, 48, 17, 3] (box units, y down, depth away from the camera), per-window box width ``scale`` ->
    root-relative torso units: x right, y up, depth away from the camera."""
    points = np.asarray(output, float) * (np.asarray(scale, float) / 2)[:, None, None, None]
    points = points - points[:, :, ROOT:ROOT + 1]
    points[..., 1] *= -1
    return points


def lift(backbone, windows):
    """Frozen MotionBERT's 3D output for 2D windows [n, 48, 17, 3], in reference units, H36M joints."""
    windows = np.asarray(windows, float)
    _, scale = motionbert.normalise(motionbert.coco_to_h36m(train.model_input(windows)), backbone.variant.normalisation)
    return to_reference_units(backbone.run(windows, backbone.model), np.broadcast_to(scale, (len(windows),)))


def facing(lifted):
    """Each window's facing angle in degrees, from the lifted hip and shoulder lines (x right, depth)."""
    line = (lifted[..., motionbert.RIGHT_HIP, :] - lifted[..., motionbert.LEFT_HIP, :]
            + lifted[..., motionbert.RIGHT_SHOULDER, :] - lifted[..., motionbert.LEFT_SHOULDER, :]).mean(axis=-2)
    return np.degrees(np.arctan2(line[..., 2], line[..., 0]))


def turned(lifted, yaw, pitch=0.0):
    """Image x and y of root-relative points seen by a camera turned by ``yaw`` towards the shooter's right (as
    ``project.Camera``) and tilted by ``pitch`` further downwards. Orthographic. ``yaw`` may be one value per window."""
    yaw = np.radians(np.asarray(yaw, float))[..., None, None]
    x, y, depth = lifted[..., 0], lifted[..., 1], lifted[..., 2]
    across = x * np.cos(yaw) + depth * np.sin(yaw)
    along = depth * np.cos(yaw) - x * np.sin(yaw)
    tilt = np.radians(float(pitch))
    return across, y * np.cos(tilt) + along * np.sin(tilt)


def render(windows, lifted, yaw, pitch=0.0):
    """2D windows [n, 48, 17, 3] with lifted H36M points -> the same windows seen from a turned camera, normalised
    as B2's input. ``yaw`` is one value, or one per window."""
    windows = np.asarray(windows, float)
    yaw = np.broadcast_to(np.asarray(yaw, float), (len(windows),))
    across, up = turned(lifted, yaw, pitch)
    still_x, still_y = turned(lifted, np.zeros(len(windows)))
    hips = np.nan_to_num(preprocess.mid_hip(windows[..., :2]))                         # [n, 48, 2]
    shift_x = across - still_x + hips[..., None, 0] * (np.cos(np.radians(yaw))[:, None, None] - 1)
    shift_y = up - still_y
    tokens = motionbert.COCO_FROM_H36M
    out = windows.copy()
    out[..., 0] += shift_x[..., tokens]
    out[..., 1] += shift_y[..., tokens]
    image = np.stack([out[..., 0], -out[..., 1], out[..., 2]], axis=-1)
    return np.array([preprocess.normalise_2d(window, "right")[0] for window in image])


def view_grid(pitches=(0.0,), yaws=YAWS):
    return [(float(yaw), float(pitch)) for pitch in pitches for yaw in yaws]


class Views:
    """B2 and the rendered views of each reference set, shared by the ``nearest`` and ``min`` scorers."""

    def __init__(self, components=None, aligned=False, pitches=(0.0,), yaws=YAWS, b2=None, device=None, known=None):
        self.b2 = b2 or baselines.PCAMahalanobis(components)
        self.live = b2 is not None
        self.aligned, self.grid = aligned, view_grid(pitches, yaws)
        self.backbone = motionbert.MotionBERTTokens("mb-frozen", device=device)
        self.key, self.fitted_key, self.pending = None, None, None
        self.memo, self.lifted = {}, dict(known or {})                       # ``known``: 3D by window, for the oracle

    def fit(self, train_sequences, metadata, validation=None):
        faults = tuple(sorted(validation.info.fault.unique())) if validation is not None else ()
        self.key = (tuple(sorted(metadata.participant.unique())) if metadata is not None else "live", faults)
        self.pending = (train_sequences, metadata, validation)
        self.backbone.fit(None, None)
        return self

    def really_fit(self):
        """B2 is fitted only when something is not remembered yet, so ``nearest`` and ``min`` share one pass."""
        if not self.live and self.fitted_key != self.key:
            self.b2.fit(*self.pending)
            self.fitted_key = self.key

    def lifted_points(self, windows):
        """Lifted windows, each computed once."""
        keys = [dense.array_key(window) for window in np.ascontiguousarray(windows)]
        missing = [i for i, key in enumerate(keys) if key not in self.lifted]
        if missing:
            points = lift(self.backbone, windows[missing])
            self.lifted.update({keys[i]: point for i, point in zip(missing, points)})
        return np.array([self.lifted[key] for key in keys])

    def rendered(self, references):
        """All views of a reference set [views, k, 48, 17, 3]."""
        references = np.asarray(references, float)
        lifted = self.lifted_points(references)
        offsets = np.zeros(len(references))
        if self.aligned:
            angles = facing(lifted)
            offsets = angles - np.median(angles)
        return np.array([render(references, lifted, offsets + yaw, pitch) for yaw, pitch in self.grid])

    def prepared(self, references):
        """(embedded views [views, k, d], per-view reference mean [views, d], precision [views, d, d])."""
        from sklearn.covariance import LedoitWolf
        key = ("views", self.key, dense.array_key(references))
        if key not in self.memo:
            self.really_fit()
            views = self.rendered(references)
            embedded = np.array([self.b2.project(view) for view in views])
            precision = np.array([LedoitWolf().fit(view).precision_ for view in embedded])
            self.memo[key] = embedded, embedded.mean(axis=1), precision
        return self.memo[key]

    def matrix(self, queries, references):
        """(B2 distance of each query to each view [n, views], nearest view [n] in whitened and in unwhitened space)."""
        key = ("matrix", self.key, dense.array_key(queries), dense.array_key(references))
        if key not in self.memo:
            embedded, means, precision = self.prepared(references)
            self.really_fit()
            q = self.b2.project(queries)
            distances = distance_matrix(q, means, precision)
            scale = np.sqrt(self.b2.pca.explained_variance_)
            self.memo[key] = distances, nearest_view(q, embedded), nearest_view(q * scale, embedded * scale)
        return self.memo[key]


def distance_matrix(queries, means, precisions):
    """Mahalanobis distance of queries [n, d] to each view [views, n]: means [views, d], precisions [views, d, d]."""
    out = []
    for mean, precision in zip(means, precisions):
        difference = queries - mean
        out.append(np.sqrt(np.einsum("ni,ij,nj->n", difference, precision, difference)))
    return np.stack(out, axis=1)


def nearest_view(queries, embedded):
    """Index of the view with the smallest mean distance from each query [n, d] to its references [views, k, d]."""
    gaps = np.linalg.norm(queries[:, None, None] - embedded[None], axis=-1)
    return gaps.mean(axis=2).argmin(axis=1)


class ViewAugmented(evaluate.Scorer):
    def __init__(self, views, mode="nearest"):
        if mode not in ("nearest", "nearest-raw", "min"):
            raise ValueError(f"unknown view mode {mode!r}")
        self.views, self.mode = views, mode
        self.name = f"viewaug-{'aligned-' if views.aligned else ''}{mode}"
        self.live_model = views.live

    def fit(self, train_sequences, metadata, validation=None):
        self.views.fit(train_sequences, metadata, validation)
        self.fold_info = dict(getattr(self.views.b2, "fold_info", {}))
        return self

    def score(self, queries, references):
        distances, nearest, nearest_raw = self.views.matrix(queries, references)
        if self.mode == "min":
            return distances.min(axis=1)
        return distances[np.arange(len(distances)), nearest_raw if self.mode == "nearest-raw" else nearest]

    @property
    def parameters(self):
        return int(self.views.b2.parameters)


def live_views(aligned=False, pitches=(0.0,)):
    """Views on the live B2, for own footage: no fold, so the only change from B2 is the views."""
    return Views(aligned=aligned, pitches=pitches, b2=live.final_b2())
