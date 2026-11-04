"""Live scoring with the final pose models: B2 for the consistency score, B5-kNN for the deviation map.

UI-free, so the live demo, the dashboard and the tests share it.

- ``final_b2``: B2 (PCA + Mahalanobis, 160 components = the median of the five folds' validation-chosen
  numbers) fitted on all SPL players' 2D training views; cached in outputs/pose/models/.
- ``shot_window``: exactly the training preprocessing of an own-footage shot (``datasets.own_sequence``):
  resample to the 48-frame grid around the release, normalise in 2D, mirror by the shooting hand.
- ``FormScorer``: a shot against a profile's references. Score 0-100 = percentile of the shot's B2
  distance among the references' own leave-one-out distances (100 = as close as the closest reference);
  per-phase scores the same way on the B5-kNN deviation map; the top deviating joint and phase as one
  plain sentence.
- Identification: nearest profile by *relative* B2 distance (the distance divided by the profile's
  median leave-one-out reference distance, so profiles with looser references are not favoured);
  "unknown player" above ``identity_threshold`` (default: the equal-error-rate threshold on the SPL
  folds, where rejecting a known player and accepting an unknown one are equally likely).

Usage: python -m courtvision.pose.live threshold
"""
import json
import pickle

import numpy as np

from courtvision.pose import baselines, datasets, dense, evaluate, preprocess
from courtvision.pose.preprocess import GRID48
from courtvision.pose.shot_index import ROOT

FINAL_COMPONENTS = 160
MODELS_DIR = ROOT / "outputs/pose/models"
IDENTITY_JSON = ROOT / "data/pose/identity_threshold.json"
ENROLMENT_SHOTS = 10
MIN_PROFILE_SHOTS = 5               # enrolment goes on collecting while fewer shots than this remain
OUTLIER_SDS = 3.0                   # enrolment outlier rule, see ``flag_outliers``
OUTLIER_RULE = "B2 leave-one-out distance above median + 3 x 1.4826 x MAD of the enrolment shots"
PHASES = {"load": (-1.0, -0.45), "set": (-0.45, -0.1), "release": (-0.1, 0.05), "follow-through": (0.05, 0.31)}
PHASE_FRAMES = {name: np.flatnonzero((GRID48 >= start) & (GRID48 < end)) for name, (start, end) in PHASES.items()}
# After mirroring every player shoots with the right hand (COCO even indices are the right side).
JOINT_NAMES = ["head"] * 5 + ["guide shoulder", "shooting shoulder", "guide elbow", "shooting elbow", "guide hand",
                             "shooting hand", "guide-side hip", "shooting-side hip", "guide-side knee",
                             "shooting-side knee", "guide-side foot", "shooting-side foot"]
QUIET_Z = 1.5                       # largest deviation below this many reference SDs: "close to your usual shots"


def final_b2(path=None, rebuild=False):
    """B2 with ``FINAL_COMPONENTS`` components fitted on all SPL players' 2D training views (cached)."""
    path = path or MODELS_DIR / "b2_final.pkl"
    if path.is_file() and not rebuild:
        with open(path, "rb") as f:
            return pickle.load(f)
    spl = evaluate.load_spl()
    views, metadata = evaluate.training_data(sorted(spl[1].participant.unique()), spl)
    model = baselines.PCAMahalanobis(FINAL_COMPONENTS).fit(views, metadata)
    model.train = None                                       # not needed for scoring; keeps the cache small
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    return model


def shot_window(times, keypoints, release_time, hand):
    """(normalised sequence [48, 17, 3] or None, reason) from a track's keypoints [K, 17, 3] in pixels."""
    raw = preprocess.window(np.asarray(times, float), np.asarray(keypoints, float), release_time)
    missing = datasets.incomplete_fraction(raw)
    if missing > datasets.MAX_MISSING_FRAMES:
        return None, f"{missing:.0%} of window frames incomplete"
    sequence, torso = preprocess.normalise_2d(raw, hand)
    if not np.isfinite(torso):
        return None, "torso not visible"
    return sequence, ""


def leave_one_out_distances(b2, windows):
    """B2 distance of each window [k, 48, 17, 3] to the other windows."""
    windows = np.asarray(windows, float)
    return np.array([b2.score(windows[i:i + 1], windows[np.arange(len(windows)) != i])[0] for i in range(len(windows))])


def flag_outliers(b2, windows, sds=OUTLIER_SDS):
    """Enrolment shots far from the others: a shot is flagged when its leave-one-out B2 distance is above
    median + ``sds`` x 1.4826 x MAD (robust SDs), with the MAD floored at 1% of the median."""
    distances = leave_one_out_distances(b2, windows)
    median = float(np.median(distances))
    mad = max(float(np.median(np.abs(distances - median))), 0.01 * median)
    limit = median + sds * 1.4826 * mad
    return {"distances": distances.tolist(), "median": median, "mad": mad, "limit": limit,
            "flagged": np.flatnonzero(distances > limit).tolist()}


def percentile_score(value, references):
    """0-100: 100 at or below the smallest reference value, 0 at or above the largest, linear in between
    along the sorted references (the shot's place among the profile's own reference distances)."""
    ordered = np.sort(np.asarray(references, float))
    if len(ordered) == 1:
        return 100.0 if value <= ordered[0] else 0.0
    return float(100.0 * (1.0 - np.interp(value, ordered, np.linspace(0.0, 1.0, len(ordered)))))


class FormScorer:
    """Scores shots against one profile's normalised reference windows [k, 48, 17, 3]."""

    def __init__(self, references, b2=None):
        self.references = np.asarray(references, float)
        self.b2 = b2 or final_b2()
        self.knn = dense.raw_scorer("knn")
        k = len(self.references)
        others = [self.references[np.arange(k) != i] for i in range(k)]
        self.loo_distances = leave_one_out_distances(self.b2, self.references)
        self.typical_distance = float(np.median(self.loo_distances))
        loo_maps = np.array([self.knn.deviation_map(self.references[i:i + 1], others[i])[0] for i in range(k)])
        self.loo_cells = self.cells(loo_maps)                                  # [k, phases, joints]
        self.loo_phases = np.nanmean(self.loo_cells, axis=2)                   # [k, phases]

    @staticmethod
    def cells(maps):
        """Mean deviation per phase and joint: [..., 48, 17] -> [..., phases, 17]."""
        return np.stack([np.nanmean(maps[..., frames, :], axis=-2) for frames in PHASE_FRAMES.values()], axis=-2)

    def direction(self, query, phase, joint):
        """'higher'/'lower' or 'further out'/'closer in' (from the body midline): the larger of the two changes."""
        frames = PHASE_FRAMES[phase]
        q, r = query[frames, joint, :2], np.nanmean(self.references[:, frames, joint, :2], axis=0)
        q_mid, r_mid = preprocess.mid_hip(query[frames, :, :2])[:, 0], np.nanmean(
            preprocess.mid_hip(self.references[:, frames, :, :2])[..., 0], axis=0)
        vertical = float(np.nanmean(q[:, 1] - r[:, 1]))
        outward = float(np.nanmean(np.abs(q[:, 0] - q_mid) - np.abs(r[:, 0] - r_mid)))
        if abs(vertical) >= abs(outward):
            return "higher" if vertical > 0 else "lower"
        return "further out" if outward > 0 else "closer in"

    def relative_distance(self, query):
        """B2 distance of a shot to the references divided by the profile's median leave-one-out distance."""
        return float(self.b2.score(np.asarray(query, float)[None], self.references)[0]) / self.typical_distance

    def score(self, query):
        """Score card for one normalised shot window [48, 17, 3]."""
        query = np.asarray(query, float)
        distance = float(self.b2.score(query[None], self.references)[0])
        deviation = self.knn.deviation_map(query[None], self.references)[0]
        cells = self.cells(deviation)
        phases = {name: percentile_score(np.nanmean(cells[i]), self.loo_phases[:, i]) for i, name in enumerate(PHASES)}
        spread = np.nanstd(self.loo_cells, axis=0)
        z = (cells - np.nanmean(self.loo_cells, axis=0)) / np.maximum(spread, 0.05 * np.abs(np.nanmean(self.loo_cells, axis=0)) + 1e-6)
        phase_index, joint = np.unravel_index(int(np.nanargmax(z)), z.shape)
        phase = list(PHASES)[phase_index]
        direction = self.direction(query, phase, int(joint))
        label = f"{JOINT_NAMES[joint]} {direction} than your usual shots"
        sentence = (f"{phase.capitalize()}: {label}" if z[phase_index, joint] >= QUIET_Z
                    else f"{phase.capitalize()}: close to your usual shots (largest difference: {label})")
        return {"distance": distance, "relative_distance": distance / self.typical_distance,
                "score": percentile_score(distance, self.loo_distances), "phases": phases,
                "map": deviation, "top": {"phase": phase, "joint": int(joint), "name": JOINT_NAMES[joint],
                                          "direction": direction, "z": float(z[phase_index, joint])},
                "sentence": sentence}


# ---------------------------------------------------------------- identification threshold

def identity_threshold(k=ENROLMENT_SHOTS, seed=evaluate.SEED, write=True):
    """Default "unknown player" threshold on the relative B2 distance, from the SPL folds (fixed camera).

    Per fold, B2 with ``FINAL_COMPONENTS`` components is fitted on the training players; each test
    player's clean queries are scored against their own first k references (genuine) and against every
    other player's k references seen through the same camera; the nearest of those is the impostor a
    real unenrolled player would meet. The default threshold is the equal-error rate point: the share
    of genuine shots rejected equals the share of unenrolled shots accepted.
    """
    splits = json.loads(datasets.SPLITS.read_text(encoding="utf-8"))
    spl = evaluate.load_spl()
    players = sorted(splits["trials_per_participant"])
    genuine, impostor, correct = [], [], []
    for fold in splits["folds"]:
        views, metadata = evaluate.training_data(fold["train"], spl, seed)
        b2 = baselines.PCAMahalanobis(FINAL_COMPONENTS).fit(views, metadata)
        test = fold["test"][0]
        protocol = evaluate.cached_protocol(test, "fixed", spl, seed)
        clean = protocol.queries[(protocol.info.fault == "clean").to_numpy()]
        own = FormScorer(protocol.references[:k], b2)
        others = [FormScorer(evaluate.identity_references(p, test, "fixed", spl, seed, k), b2)
                  for p in players if p != test]
        mine = np.array([own.relative_distance(q) for q in clean])
        nearest = np.array([min(o.relative_distance(q) for o in others) for q in clean])
        genuine.append(mine)
        impostor.append(nearest)
        correct.append(mine < nearest)
    genuine, impostor = np.concatenate(genuine), np.concatenate(impostor)
    candidates = np.sort(np.concatenate([genuine, impostor]))
    gaps = np.array([abs((genuine > t).mean() - (impostor <= t).mean()) for t in candidates])
    threshold = float(candidates[int(np.argmin(gaps))])
    result = {"threshold": threshold, "measure": "B2 distance / profile's median leave-one-out reference distance",
              "rule": "equal error rate on the SPL folds", "references": k, "components": FINAL_COMPONENTS,
              "condition": "fixed camera (SPL virtual views)", "genuine_shots": int(len(genuine)),
              "genuine_rejected": float((genuine > threshold).mean()),
              "unenrolled_player_accepted": float((impostor <= threshold).mean()),
              "nearest_profile_correct": float(np.concatenate(correct).mean()),
              "open_set_auc": evaluate.auc(genuine, impostor),
              "at_95pct_genuine_accept": {"threshold": float(np.percentile(genuine, 95)),
                                          "unenrolled_player_accepted":
                                              float((impostor <= np.percentile(genuine, 95)).mean())}}
    if write:
        IDENTITY_JSON.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    return result


def load_identity_threshold():
    return json.loads(IDENTITY_JSON.read_text(encoding="utf-8"))["threshold"]


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["threshold"]:
        print(json.dumps(identity_threshold(), indent=1))
