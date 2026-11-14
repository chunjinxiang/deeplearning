"""Task 10h: scorers on frozen MotionBERT that try to take the legs and the camera out, with no new training.

- V1, ``LegsMasked``: hips, knees and ankles go in with confidence 0, and coordinates are centred on the shoulder midpoint in every
  frame, so block 1's attention has no leg input to mix in. Root and belly are built from the hips, so they are invisible too. Pooled
  over all tokens, or over the upper tokens. The ``fixed`` scale is the one that counts: ``crop`` measures the box of the visible joints,
  so with no legs it would rescale to the arms.
- V2, ``BodyFrame3D``: frozen MotionBERT's 3D output, turned per shot so the shoulder line at release faces a fixed direction, then scored
  like A on the upper-body joints, centred on the shoulders in every frame.
- Fusion: the better of these + A, at equal weights.

Components are chosen as A's were: the validation search per fold, then the median as the fixed count.
"""
import json

import numpy as np

from courtvision.pose import dense, evaluate, motionbert, upper
from courtvision.pose.shot_index import ROOT

RESULTS_JSON = ROOT / "data/pose/deep_last.json"
LOWER = upper.LOWER_JOINTS
H36M_UPPER = [9, 11, 14, 12, 15, 13, 16]         # H36M indices of A's joints: nose, shoulders, elbows, wrists
H36M_SHOULDERS = [motionbert.LEFT_SHOULDER, motionbert.RIGHT_SHOULDER]
FIXED_BLOCK = "mb-frozen-block1-fixed"
KEYS = ("v1", "v1-upper", "v1-crop", "v1-upper-crop", "v2")
ELIGIBLE = ("v1", "v1-upper", "v2")              # the crop rows are sensitivity rows
LABELS = {"v1": "V1: legs masked, all tokens", "v1-upper": "V1: legs masked, upper tokens", "v1-crop": "V1, crop scale, all tokens", "v1-upper-crop": "V1, crop scale, upper tokens",
          "v2": "V2: 3D, body-facing frame"}
SHARED_FUSION = "deep-fusion"


def legs_masked(sequences):
    """Windows [n, 48, 17, 3] centred on the shoulder midpoint in every frame, with the hips, knees and ankles at confidence 0."""
    x = np.array(sequences, float)
    x[..., :2] -= upper.shoulder_centres(x)[:, :, None]
    x[:, :, LOWER] = 0.0
    return x


class LegsMaskedTokens(motionbert.MotionBERTTokens):
    def tokens(self, sequences):
        return super().tokens(legs_masked(sequences))


class LegsMasked(motionbert.PooledScorer):
    """Block 1 with the legs masked at the input, then the same PCA and Mahalanobis scoring as block 1."""

    def __init__(self, scale="fixed", upper_only=False, components=None):
        backbone = FIXED_BLOCK if scale == "fixed" else "mb-frozen-block1"
        super().__init__(backbone, 0, components)
        self.upper_only = upper_only
        self.name = f"v1-legs-masked-{scale}-{'upper' if upper_only else 'all'}"
        self.tokens = motionbert.H36MDense(LegsMaskedTokens(backbone, 0))

    def features(self, sequences):
        reduced = self.tokens.project(sequences)
        reduced = reduced[:, :, upper.UPPER_TOKENS] if self.upper_only else reduced
        return np.nan_to_num(reduced.reshape(len(reduced), -1))


def body_frame(points, release=upper.RELEASE_INDEX):
    """3D output [n, 48, 17, 3] -> A's joints [n, 48, 7, 3]: turned about the vertical so the shoulder line at release lies along +x, in
    torso lengths, centred on the shoulder midpoint in every frame."""
    points = np.asarray(points, np.float32)
    line = points[:, release, motionbert.RIGHT_SHOULDER] - points[:, release, motionbert.LEFT_SHOULDER]
    angle = np.arctan2(line[:, 2], line[:, 0])
    cos, sin = np.cos(angle)[:, None, None], np.sin(angle)[:, None, None]
    x, y, z = points[..., 0], points[..., 1], points[..., 2]
    turned = np.stack([x * cos + z * sin, y, z * cos - x * sin], axis=-1)
    centres = turned[:, :, H36M_SHOULDERS].mean(axis=2, keepdims=True)
    torso = np.linalg.norm(turned[:, :, motionbert.NECK] - turned[:, :, motionbert.ROOT_JOINT], axis=-1)
    return (turned - centres)[:, :, H36M_UPPER] / np.maximum(np.median(torso, axis=1), 1e-6)[:, None, None, None]


class BodyFrame3D(motionbert.LiftedScorer):
    """A's scoring on frozen MotionBERT's 3D output in a body-facing frame."""

    def __init__(self, components=None):
        super().__init__("mb-frozen", 0, components)
        self.name = "v2-body-frame-3d"

    def features(self, sequences):
        key = dense.array_key(sequences)
        if key not in self.cache:                      # the component search scores the same arrays again and again
            if len(self.cache) >= 12:
                self.cache.pop(next(iter(self.cache)))
            points = self.backbone.run(sequences, self.backbone.model)
            self.cache[key] = np.nan_to_num(body_frame(points).reshape(len(points), -1))
        return self.cache[key]


def saved():
    return json.loads(RESULTS_JSON.read_text(encoding="utf-8")) if RESULTS_JSON.is_file() else {}


def scorer(key, components=None):
    """An unfitted scorer; ``components`` is the fixed count, or None for the validation search."""
    if key == "v2":
        return BodyFrame3D(components)
    return LegsMasked("crop" if key.endswith("crop") else "fixed", "upper" in key, components)


class FusionDistance:
    """The fusion as a positive distance, for the 0-100 mapping: softplus, log(1 + exp(z)). A z-score can be negative, so its ratio to the
    references means nothing. Softplus is positive and keeps a player's shots in order, so every AUC is the same, and above 0 it grows like z,
    as A's distance does. exp was tried first: its tail let one SPL player set the fault anchor, and medium faults scored 57 instead of 40."""

    fixed_components = None

    def __init__(self, scorer):
        self.scorer = scorer

    def fit(self, train_sequences, metadata, validation=None):
        self.scorer.fit(train_sequences, metadata, validation)
        return self

    def score(self, queries, references):
        return np.logaddexp(0.0, self.scorer.score(queries, references))


def mapping_maker(key):
    """A function returning the unfitted scorer that the 0-100 mapping of ``key`` is fitted on."""
    make = maker(key)
    return (lambda: FusionDistance(make())) if key == "fusion" else make


def maker(key, shared=None):
    """A function returning an unfitted scorer with the saved component count. ``fusion`` is the better variant + A, equal weights."""
    shared = {} if shared is None else shared
    results = saved()
    components = results.get("components", {})
    if key == "fusion":
        best = results["best"]
        pair = shared.setdefault(SHARED_FUSION, upper.Parts(SHARED_FUSION, upper.upper_part(upper.saved_components()["a"]), scorer(best, components[best])))
        return lambda: upper.FixedWeight(pair, 0.5)
    return lambda: scorer(key, components.get(key))
