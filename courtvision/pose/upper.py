"""Task 10g: upper-body-focused scoring, with no new training.

The lower body varies between normal shots (jump or set shot, step-back, distance), while the faults tested on own footage are
arm faults. These scorers leave the legs out, or give them less weight:
- A, ``BodyPart`` on nose, shoulders, elbows and wrists: B2 on those joints, centred on the shoulder midpoint in every frame.
  Windows are centred once, at release, which keeps the jump, and on SPL the shoulder midpoint moves a median of 0.44 torso
  lengths within a window, so centring once would leave a jump or step-back in the upper-body coordinates. The scale stays
  torso length: shoulder width collapses when a shooter turns side-on (variation across shots 0.30, within a shot 0.10,
  against 0.04 for torso length). ``a-release`` centres once, at release, as a sensitivity check.
- B, ``FixedWeight``: A and the lower body as separate B2 scorers, z-scored against the player's enrolment and combined with a
  fixed weight: 0.8 upper + 0.2 lower, and 0.6 + 0.4 as a sensitivity check. 1.0 + 0 is A: within a player, z-scoring keeps the
  order of the shots, so every AUC is the same.
- C, ``UpperBlockPooled``: frozen MotionBERT block 1, pooled over the upper-body tokens. Block 1's spatial attention has already
  mixed all joints, so these tokens aren't free of the legs.
- D, A + C at equal weights, as in task 10e.

The validation search picks 240 components for A, which keeps 99.9998% of the variance. After whitening, the last components blow
up tiny details of noiseless mocap: on fold 0, elbow flare at 20 degrees on random cameras falls from 0.995 to 0.614 with keypoint
noise of 0.03 torso lengths, while 80 components keep 0.914. ``a-noise`` and ``b-noise`` choose components the same way on the
validation player, but with keypoint noise, ``KEYPOINT_NOISE``. They were added before own footage was scored, as sensitivity rows.
"""
import json
import warnings

import numpy as np

from courtvision.pose import baselines, evaluate, fusion, motionbert
from courtvision.pose.preprocess import GRID48
from courtvision.pose.shot_index import ROOT

RESULTS_JSON = ROOT / "data/pose/upper_body.json"
UPPER_JOINTS = [0, 5, 6, 7, 8, 9, 10]            # COCO nose, shoulders, elbows, wrists
LOWER_JOINTS = [11, 12, 13, 14, 15, 16]          # COCO hips, knees, ankles
UPPER_TOKENS = list(range(8, 17))                # H36M thorax (called neck in the code), neck (nose), head, shoulders, elbows, wrists
SHOULDERS = [5, 6]
RELEASE_INDEX = int(np.argmin(np.abs(GRID48)))
BLOCK = "mb-frozen-block1"
KEYPOINT_NOISE = 0.01                            # torso lengths, as in training (``train.TrainConfig.noise``)
FITTED_ON_ALL = ("a", "a-release", "a-noise", "b", "b-0.6", "b-noise")  # fitted on all 5 SPL players, as live B2 is; C and D are means of fold models


def shoulder_centres(sequences):
    """Shoulder midpoint [n, 48, 2], from the visible shoulders. A frame with neither takes the shot's median."""
    x = np.asarray(sequences, float)
    shoulders = np.where(x[:, :, SHOULDERS, 2:3] > 0, x[:, :, SHOULDERS, :2], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN slices are filled below
        centres = np.nanmean(shoulders, axis=2)
        fallback = np.nanmedian(centres, axis=1, keepdims=True)
    return np.nan_to_num(np.where(np.isnan(centres), fallback, centres))


def part_coordinates(sequences, joints, centring):
    """x, y of some joints [n, 48, j, 2]. ``centring``: None keeps the window's own centre, "release" recentres once on the
    shoulder midpoint at release, "frame" recentres on it in every frame. A joint that isn't visible stays at 0."""
    x = np.asarray(sequences, float)
    points = baselines.coordinates(x)[:, :, joints]
    if centring is None:
        return points
    centres = shoulder_centres(x)
    centres = centres[:, None, RELEASE_INDEX] if centring == "release" else centres
    return np.where(x[:, :, joints, 2:3] > 0, points - centres[:, :, None], 0.0)


class BodyPart(baselines.PCAMahalanobis):
    """B2 on some joints: PCA on the training players, Mahalanobis distance to the references."""

    def __init__(self, name, joints, centring=None, components=None):
        super().__init__(components)
        self.name, self.joints, self.centring = name, joints, centring

    def features(self, sequences):
        return np.nan_to_num(part_coordinates(sequences, self.joints, self.centring).reshape(len(sequences), -1))


class UpperBlockPooled(motionbert.PooledScorer):
    """Block 1's reduced tokens, on the upper-body joints only. The same PCA and Mahalanobis scoring as block 1."""

    def __init__(self, seed=0, components=None):
        super().__init__(BLOCK, seed, components)
        self.name = f"{BLOCK}-upper-pooled-seed{seed}"

    def features(self, sequences):
        reduced = self.tokens.project(sequences)[:, :, UPPER_TOKENS]
        return np.nan_to_num(reduced.reshape(len(reduced), -1))


class Parts(fusion.Pair):
    """Any two scorers, sharing fits and remembered distances as ``fusion.Pair`` does. Validation is optional, for a final fit."""

    def __init__(self, name, first, second):
        self.name, self.kind, self.components = name, "parts", None
        self.b2, self.other = first, second
        self.pending, self.key, self.fitted_key, self.fitted_train = None, None, None, None
        self.memo, self.counts = {}, {}

    def fit(self, train_sequences, metadata, validation=None):
        kinds = tuple(sorted(validation.info.fault.unique())) if validation is not None else ()
        train_key = tuple(sorted(metadata.participant.unique()))
        self.key = (train_key, kinds)
        self.pending = (train_sequences, metadata, validation, train_key)
        return self


class FixedWeight(fusion.FusionScorer):
    """``weight`` x the first scorer's z-score + (1 - weight) x the second's. The weight is fixed, never chosen on test players."""

    def __init__(self, pair, weight):
        super().__init__(pair, "equal")
        self.fixed, self.weight = weight, weight
        self.name = f"{pair.name}-{weight:g}"

    def fit(self, train_sequences, metadata, validation=None):
        self.pair.fit(train_sequences, metadata, validation)
        self.weight, self.fold_info = self.fixed, {"weight": self.fixed}
        return self


def upper_part(components=None):
    return BodyPart("upper-b2", UPPER_JOINTS, "frame", components)


def upper_release_part(components=None):
    return BodyPart("upper-b2-release", UPPER_JOINTS, "release", components)


def upper_noise_part(components=None):
    return BodyPart("upper-b2-noise", UPPER_JOINTS, "frame", components)


def lower_part(components=None):
    return BodyPart("lower-b2", LOWER_JOINTS, None, components)


def saved_components():
    """The fixed component counts: the median of each part's validation-chosen counts over the folds, as B2 got 160."""
    return json.loads(RESULTS_JSON.read_text(encoding="utf-8")).get("components", {}) if RESULTS_JSON.is_file() else {}


def maker(key, shared, components=None):
    """A function returning an unfitted scorer: a, a-release, lower, b, b-0.6, c or d. ``shared`` keeps pairs between variants."""
    components = components or {}
    a, release, noisy, lower = components.get("a"), components.get("a-release"), components.get("a-noise"), components.get("lower")
    if key == "a":
        return lambda: upper_part(a)
    if key == "a-release":
        return lambda: upper_release_part(release)
    if key == "a-noise":
        return lambda: upper_noise_part(noisy)
    if key == "b-noise":
        pair = shared.setdefault("upper-weighted-noise", Parts("upper-weighted-noise", upper_noise_part(noisy), lower_part(lower)))
        return lambda: FixedWeight(pair, 0.8)
    if key == "lower":
        return lambda: lower_part(lower)
    if key == "c":
        return UpperBlockPooled
    if key in ("b", "b-0.6"):
        pair = shared.setdefault("upper-weighted", Parts("upper-weighted", upper_part(a), lower_part(lower)))
        return lambda: FixedWeight(pair, 0.8 if key == "b" else 0.6)
    if key == "d":
        pair = shared.setdefault("upper-fusion", Parts("upper-fusion", upper_part(a), UpperBlockPooled()))
        return lambda: FixedWeight(pair, 0.5)
    raise ValueError(f"unknown variant {key!r}")


def final(key, spl, shared, components):
    """A variant fitted on all 5 SPL players, as live B2 is."""
    views, metadata = evaluate.training_data(sorted(spl[1].participant.unique()), spl)
    return maker(key, shared, components)().fit(views, metadata)
