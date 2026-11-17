"""Live scoring with the final pose models: B2 for the consistency score, B5-kNN for the deviation map.

UI-free, so the live demo, the dashboard and the tests share it.

- ``final_b2``: B2 (PCA + Mahalanobis, 160 components = the median of the five folds' validation-chosen
  numbers) fitted on all SPL players' 2D training views; cached in outputs/pose/models/.
- ``shot_window``: exactly the training preprocessing of an own-footage shot (``datasets.own_sequence``):
  resample to the 48-frame grid around the release, normalise in 2D, mirror by the shooting hand.
- ``FormScorer``: a shot against a profile's references: consistency score 0-100, per-phase scores from
  the B5-kNN deviation map, and the top deviating joint and phase as one plain sentence. The score comes
  from the relative distance r (B2 distance / the profile's median leave-one-out distance) through the
  mapping in data/pose/score_calibration.json (``fit_score_calibration``): a logistic in log r fitted on
  SPL under leave-one-player-out so a typical clean shot of an unseen player scores 80 and a typical
  medium synthetic fault 40. If the file is missing, it falls back to the percentile of the shot among
  the references' own distances. It measures repeatability of the player's own motion, never make/miss.
  Score normalisation (``FormScorer(norm=...)``): "spread" divides the B2 distance by the enrolment median
  + c robust SDs of the profile's leave-one-out distances, so a loosely repeated enrolment tolerates more;
  "median" (r itself) is the earlier score, kept for comparison. Phase bars and identity always use r.
- Identification (a suggestion only): nearest profile by *relative* B2 distance, so profiles with looser
  references are not favoured; "unknown player" above ``identity_threshold`` (the equal-error-rate
  threshold on the SPL folds, where rejecting a known player and accepting an unknown one are equally
  likely). ``identity_confidence`` says how unusual such a close shot would be for an unenrolled player.

Usage: python -m courtvision.pose.live threshold | calibrate
"""
import json
import pickle
import time

import numpy as np
import pandas as pd

from courtvision.pose import baselines, datasets, dense, evaluate, faults, preprocess
from courtvision.pose.preprocess import GRID48
from courtvision.pose.shot_index import ROOT

FINAL_COMPONENTS = 160
MODELS_DIR = ROOT / "outputs/pose/models"
IDENTITY_JSON = ROOT / "data/pose/identity_threshold.json"
CALIBRATION_JSON = ROOT / "data/pose/score_calibration.json"
UPPER_CALIBRATION_JSON = ROOT / "data/pose/score_calibration_upper.json"
LOWER_JOINTS = range(11, 17)        # COCO hips, knees, ankles
LEG_DISCOUNT = 2.0                  # with the upper-body score, a leg joint is named only if its deviation is this many times larger
ANCHOR_CLEAN, ANCHOR_FAULT = 80.0, 40.0   # calibrated score of a typical clean shot and of a typical medium fault
MEDIUM_LEVELS = (2, 3)              # the middle two of each fault's four magnitudes
SPL_COMMIT = "a3f9cffbde917b1e1747cedd6ec25dfab18c6051"
ENROLMENT_SHOTS = 10
MIN_PROFILE_SHOTS = 5               # enrolment goes on collecting while fewer shots than this remain
OUTLIER_SDS = 3.0                   # enrolment outlier rule, see ``flag_outliers``
OUTLIER_RULE = "B2 leave-one-out distance above median + 3 x 1.4826 x MAD of the enrolment shots"
ROBUST_SD = 1.4826                  # MAD to standard deviation for normally distributed values
SCORE_NORMS = ("spread", "median")  # see ``FormScorer``; "spread" is the default, "median" the earlier score
SPREAD_CANDIDATES = (0, 1, 2)       # robust SDs added to the median; ``choose_spread`` picks one on SPL
SPREAD_CLEAN_TOLERANCE = 3.0        # rule: nested SPL clean median stays within this of the 80 anchor ...
SPREAD_MIN_FAULT_GAP = 25.0         # ... medium faults stay at least this far below clean ...
SPREAD_MAX_ENROLMENT_SD = 7.0       # ... and the SD of the clean score across enrolment sets stays below this
ENROLMENT_DRAWS = 15                # random enrolment sets per player for that SD
SPOT_NEIGHBOUR = 3                  # a shot's spot is compared with its 3rd nearest enrolment shot
PHASES = {"load": (-1.0, -0.45), "set": (-0.45, -0.1), "release": (-0.1, 0.05), "follow-through": (0.05, 0.31)}
PHASE_FRAMES = {name: np.flatnonzero((GRID48 >= start) & (GRID48 < end)) for name, (start, end) in PHASES.items()}
# After mirroring every player shoots with the right hand (COCO even indices are the right side).
JOINT_NAMES = ["head"] * 5 + ["guide shoulder", "shooting shoulder", "guide elbow", "shooting elbow", "guide hand",
                             "shooting hand", "guide-side hip", "shooting-side hip", "guide-side knee",
                             "shooting-side knee", "guide-side foot", "shooting-side foot"]
QUIET_Z = 1.5                       # largest deviation below this many reference SDs: "close to your usual shots"
QUIET_SCORE = 85.0                  # from this score on, the sentence says the same whatever the largest deviation
# A "close to your usual shots" sentence names a phase instead when the phase scores disagree with it: the lowest phase is below a
# typical medium fault (each phase's mapping puts that at ANCHOR_FAULT), or at least the clean-to-fault gap below the other phases' median.
PHASE_LOW = ANCHOR_FAULT
PHASE_GAP = ANCHOR_CLEAN - ANCHOR_FAULT


def final_b2(path=None, rebuild=False):
    """B2 with ``FINAL_COMPONENTS`` components fitted on all SPL players' 2D training views (cached)."""
    path = path or MODELS_DIR / "b2_final.pkl"
    if path.is_file() and not rebuild:
        with open(path, "rb") as f:
            return pickle.load(f)
    spl = evaluate.load_spl()
    views, metadata = evaluate.training_data(sorted(spl[1].participant.unique()), spl)
    model = baselines.PCAMahalanobis(FINAL_COMPONENTS).fit(views, metadata)
    model.train, model.fitted = None, {}                     # not needed for scoring; keeps the cache small
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    return model


def final_part(key, path=None, rebuild=False):
    """Task 10g: an upper-body ("a") or lower-body ("lower") scorer fitted on all SPL players' 2D training views (cached)."""
    from courtvision.pose import upper                       # upper needs fusion, which needs this module
    path = path or MODELS_DIR / f"upper_final_{key}.pkl"
    if path.is_file() and not rebuild:
        with open(path, "rb") as f:
            return pickle.load(f)
    spl = evaluate.load_spl()
    views, metadata = evaluate.training_data(sorted(spl[1].participant.unique()), spl)
    model = upper.maker(key, {}, upper.saved_components())().fit(views, metadata)
    model.train, model.fitted = None, {}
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
    stats = profile_normalisation(distances)
    limit = stats["median"] + sds * ROBUST_SD * stats["mad"]
    return {"distances": distances.tolist(), "median": stats["median"], "mad": stats["mad"], "limit": limit,
            "flagged": np.flatnonzero(distances > limit).tolist()}


def profile_normalisation(distances):
    """Median and spread (MAD, floored at 1% of the median) of a profile's leave-one-out B2 distances."""
    distances = np.asarray(distances, float)
    median = float(np.median(distances))
    return {"median": median, "mad": max(float(np.median(np.abs(distances - median))), 0.01 * median),
            "shots": int(len(distances))}


def denominator(stats, c):
    """What a B2 distance is divided by: the profile's median + c robust SDs."""
    return stats["median"] + c * ROBUST_SD * stats["mad"]


def shot_spot(keypoints, box, frame_size):
    """Where a shot was taken in the frame: (hip x / frame width, half the log of box height / frame height),
    from one frame's keypoints [17, 3] and box. Half, because a size change matters less than a sideways move."""
    width, high = frame_size
    return [float(np.mean(np.asarray(keypoints)[[11, 12], 0]) / width), float(0.5 * np.log((box[3] - box[1]) / high))]


def spot_distance(spot, spots, neighbour=SPOT_NEIGHBOUR):
    """Distance from a shot's spot to the ``neighbour``-th nearest of the enrolment spots."""
    distances = np.sort(np.linalg.norm(np.asarray(spots, float) - np.asarray(spot, float), axis=1))
    return float(distances[min(neighbour, len(distances)) - 1])


def percentile_score(value, references):
    """0-100: 100 at or below the smallest reference value, 0 at or above the largest, linear in between
    along the sorted references (the shot's place among the profile's own reference distances)."""
    ordered = np.sort(np.asarray(references, float))
    if len(ordered) == 1:
        return 100.0 if value <= ordered[0] else 0.0
    return float(100.0 * (1.0 - np.interp(value, ordered, np.linspace(0.0, 1.0, len(ordered)))))


def feedback_sentence(phase, label, deviates, phases):
    """The card's one sentence. ``phase`` and ``label`` describe the largest joint deviation; ``deviates`` is whether it counts. A shot
    that would read "close to your usual shots" names its lowest phase instead when that phase score is below ``PHASE_LOW`` or at least
    ``PHASE_GAP`` below the other phases' median, so the sentence never contradicts the phase scores. Text only."""
    if deviates:
        return f"{phase.capitalize()}: {label}"
    lowest, value = min(phases.items(), key=lambda item: item[1])
    others = float(np.median([v for name, v in phases.items() if name != lowest]))
    if value < PHASE_LOW or value <= others - PHASE_GAP:
        return (f"{lowest.capitalize()}: further from your usual shots than the other phases ({value:.0f}/100). "
                f"Largest joint difference: {label}, in {phase}.")
    return f"{phase.capitalize()}: close to your usual shots (largest difference: {label})"


def top_cell(z, upper_focus=False):
    """(phase, joint) of the largest deviation [phases, 17]. With ``upper_focus``, a leg joint must be ``LEG_DISCOUNT`` times larger."""
    ranked = np.array(z, float)
    if upper_focus:
        ranked[:, list(LOWER_JOINTS)] /= LEG_DISCOUNT
    phase, joint = np.unravel_index(int(np.nanargmax(ranked)), ranked.shape)
    return int(phase), int(joint)


class FormScorer:
    """Scores shots against one profile's normalised reference windows [k, 48, 17, 3].

    ``norm`` chooses the headline score: "spread" (default) or "median" (the earlier score). A calibration
    without a mapping for "spread" scores by the median. ``normalisation`` is the profile's stored
    ``profile_normalisation``; without one (older profiles) it is computed from the references.

    ``b2`` is the model behind the score. With ``legs``, a lower-body model, the card also has a legs bar and the named joint comes
    mainly from the upper body. ``identity``, if given, is the model for ``relative_distance``, as the identity threshold was
    calibrated on B2.
    """

    def __init__(self, references, b2=None, calibration="file", norm="spread", normalisation=None, legs=None, identity=None):
        if norm not in SCORE_NORMS:
            raise ValueError(f"norm must be one of {SCORE_NORMS}")
        self.references = np.asarray(references, float)
        self.b2 = b2 or final_b2()
        self.knn = dense.raw_scorer("knn")
        k = len(self.references)
        others = [self.references[np.arange(k) != i] for i in range(k)]
        self.loo_distances = leave_one_out_distances(self.b2, self.references)
        self.typical_distance = float(np.median(self.loo_distances))
        self.legs, self.identity = legs, identity or self.b2
        self.loo_legs = leave_one_out_distances(legs, self.references) if legs is not None else None
        self.identity_typical = self.typical_distance if self.identity is self.b2 else float(np.median(leave_one_out_distances(self.identity, self.references)))
        loo_maps = np.array([self.knn.deviation_map(self.references[i:i + 1], others[i])[0] for i in range(k)])
        self.loo_cells = self.cells(loo_maps)                                  # [k, phases, joints]
        self.loo_phases = np.nanmean(self.loo_cells, axis=2)                   # [k, phases]
        self.calibration = load_score_calibration() if calibration == "file" else calibration
        self.normalisation = normalisation or profile_normalisation(self.loo_distances)
        norms = (self.calibration or {}).get("norms", {})
        self.norm = norm if norm in norms else "median"
        self.score_entry = norms[self.norm] if self.norm in norms else (self.calibration or {}).get("overall")
        self.divisor = denominator(self.normalisation, self.score_entry.get("spread_c", 0) if self.score_entry else 0)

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
        """Identity model's distance of a shot to the references divided by the profile's median leave-one-out distance."""
        return float(self.identity.score(np.asarray(query, float)[None], self.references)[0]) / self.identity_typical

    def legs_bar(self, query):
        """0-100: where the lower-body distance falls among the profile's own leave-one-out distances."""
        return percentile_score(float(self.legs.score(query[None], self.references)[0]), self.loo_legs)

    def score(self, query):
        """Score card for one normalised shot window [48, 17, 3]."""
        query = np.asarray(query, float)
        distance = float(self.b2.score(query[None], self.references)[0])
        deviation = self.knn.deviation_map(query[None], self.references)[0]
        cells = self.cells(deviation)
        phase_means = np.nanmean(cells, axis=1)
        relative = distance / self.typical_distance
        percentile = percentile_score(distance, self.loo_distances)
        if self.calibration:
            score = calibrated(distance / self.divisor, (self.score_entry["slope"], self.score_entry["midpoint"]))
            typical = np.median(self.loo_phases, axis=0)
            phases = {name: calibrated(phase_means[i] / typical[i], (self.calibration["phases"][name]["slope"],
                                                                     self.calibration["phases"][name]["midpoint"]))
                      for i, name in enumerate(PHASES)}
        else:
            score = percentile
            phases = {name: percentile_score(phase_means[i], self.loo_phases[:, i]) for i, name in enumerate(PHASES)}
        spread = np.nanstd(self.loo_cells, axis=0)
        z = (cells - np.nanmean(self.loo_cells, axis=0)) / np.maximum(spread, 0.05 * np.abs(np.nanmean(self.loo_cells, axis=0)) + 1e-6)
        phase_index, joint = top_cell(z, upper_focus=self.legs is not None)
        phase = list(PHASES)[phase_index]
        direction = self.direction(query, phase, int(joint))
        label = f"{JOINT_NAMES[joint]} {direction} than your usual shots"
        deviates = z[phase_index, joint] >= QUIET_Z and score < QUIET_SCORE
        sentence = feedback_sentence(phase, label, deviates, phases)
        return {"distance": distance, "relative_distance": relative, "score": score,
                "normalised_distance": distance / self.divisor, "score_norm": self.norm,
                "score_method": "calibrated" if self.calibration else "percentile", "percentile_score": percentile,
                "phases": phases, **({"legs": self.legs_bar(query)} if self.legs is not None else {}),
                "map": deviation, "top": {"phase": phase, "joint": int(joint), "name": JOINT_NAMES[joint],
                                          "direction": direction, "z": float(z[phase_index, joint])},
                "sentence": sentence}


# ---------------------------------------------------------------- score calibration

def anchored_mapping(clean, fault, high=ANCHOR_CLEAN, low=ANCHOR_FAULT):
    """(slope, midpoint) of score = 100 / (1 + exp(slope x (log r - midpoint))) through (clean, high), (fault, low)."""
    y_clean, y_fault = np.log(100.0 / high - 1), np.log(100.0 / low - 1)
    slope = (y_fault - y_clean) / (np.log(fault) - np.log(clean))
    return float(slope), float(np.log(clean) - y_clean / slope)


def calibrated(value, mapping):
    """Score 0-100 of a relative distance under a (slope, midpoint) mapping: higher value, lower score."""
    return float(100.0 / (1.0 + np.exp(mapping[0] * (np.log(max(value, 1e-9)) - mapping[1]))))


def calibrated_array(values, mapping):
    return 100.0 / (1.0 + np.exp(mapping[0] * (np.log(np.maximum(values, 1e-9)) - mapping[1])))


def load_score_calibration(path=None):
    """The fitted score mapping, or None if the file is missing (then scores fall back to percentiles)."""
    path = path or CALIBRATION_JSON
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def fault_level(kind, magnitude):
    """Rank of a fault's size: 1 (smallest) to 4 (largest)."""
    sizes = sorted({abs(m) for m in faults.MAGNITUDES[kind] if m})
    return sizes.index(abs(magnitude)) + 1


def fault_touches(kind, phase):
    start, end = faults.PHASES[kind]
    first, last = PHASES[phase]
    return start < last and end > first


def calibration_samples(condition="fixed", k=ENROLMENT_SHOTS, seed=evaluate.SEED, log=print, make=None):
    """One row per query of every test player (leave-one-player-out): relative B2 distance and relative
    phase deviations against the player's own first k references, ``condition`` camera."""
    splits = json.loads(datasets.SPLITS.read_text(encoding="utf-8"))
    spl = evaluate.load_spl()
    frames = []
    for fold in splits["folds"]:
        views, metadata = evaluate.training_data(fold["train"], spl, seed)
        b2 = (make() if make else baselines.PCAMahalanobis(FINAL_COMPONENTS)).fit(views, metadata)
        protocol = evaluate.cached_protocol(fold["test"][0], condition, spl, seed)
        scorer = FormScorer(protocol.references[:k], b2, calibration=None)
        table = protocol.info.reset_index(drop=True)[["base", "fault", "magnitude"]].copy()
        table["player"] = protocol.player
        distances = b2.score(protocol.queries, scorer.references)
        table["relative_distance"] = distances / scorer.typical_distance
        for c in SPREAD_CANDIDATES:
            table[f"spread_{c}"] = distances / denominator(scorer.normalisation, c)
        cells = scorer.cells(scorer.knn.deviation_map(protocol.queries, scorer.references))
        table[list(PHASES)] = np.nanmean(cells, axis=2) / np.median(scorer.loo_phases, axis=0)
        table["level"] = [0 if f == "clean" else fault_level(f, m) for f, m in zip(table.fault, table.magnitude)]
        frames.append(table)
        log(f"calibration samples: {protocol.player}, {condition}: {len(table)} queries")
    return pd.concat(frames, ignore_index=True)


def fit_mapping(samples):
    """Mappings from a ``calibration_samples`` table; every player counts equally (mean of per-player medians).
    A phase's fault anchor uses only the faults active in that phase."""
    def typical(rows, column):
        return float(rows.groupby("player")[column].median().mean())

    clean, medium = samples[samples.fault == "clean"], samples[samples.level.isin(MEDIUM_LEVELS)]

    def entry(column, faulted):
        low, high = typical(clean, column), typical(faulted, column)
        slope, midpoint = anchored_mapping(low, high)
        return {"slope": slope, "midpoint": midpoint, "clean_value": low, "fault_value": high}

    return {"overall": entry("relative_distance", medium),
            "phases": {phase: entry(phase, medium[[fault_touches(k, phase) for k in medium.fault]]) for phase in PHASES}}


def score_rows(values, entry):
    return calibrated_array(np.asarray(values, float), (entry["slope"], entry["midpoint"]))


def summary(scores):
    return {"median": float(np.median(scores)), "p25": float(np.percentile(scores, 25)),
            "p75": float(np.percentile(scores, 75))}


def nested_report(samples):
    """Calibrated score distributions when the mapping is fitted without the player it is applied to."""
    frames = []
    for player in samples.player.unique():
        mapping = fit_mapping(samples[samples.player != player])
        rows = samples[samples.player == player].copy()
        rows["score"] = score_rows(rows.relative_distance, mapping["overall"])
        for phase in PHASES:
            rows[f"score {phase}"] = score_rows(rows[phase], mapping["phases"][phase])
        frames.append(rows)
    rows = pd.concat(frames, ignore_index=True)
    clean, medium = rows[rows.fault == "clean"], rows[rows.level.isin(MEDIUM_LEVELS)]
    strong = rows[rows.level == 4]
    return {"clean": summary(clean.score), "medium_faults": summary(medium.score), "largest_faults": summary(strong.score),
            "clean_between_70_and_90": float(clean.score.between(70, 90).mean()),
            "clean_at_least_70": float((clean.score >= 70).mean()),
            "medium_faults_below_60": float((medium.score < 60).mean()),
            "per_player": {p: {"clean": summary(g[g.fault == "clean"].score),
                               "medium_faults": summary(g[g.level.isin(MEDIUM_LEVELS)].score)}
                           for p, g in rows.groupby("player")},
            "per_fault_and_level": {f"{k}|{level}": summary(g.score) for (k, level), g in
                                    rows[rows.fault != "clean"].groupby(["fault", "level"])},
            "phases_clean": {phase: summary(clean[f"score {phase}"]) for phase in PHASES}}


def norm_samples(samples, c):
    """A ``calibration_samples`` table whose relative distance is the one normalised with c robust SDs."""
    return samples.assign(relative_distance=samples[f"spread_{c}"])


def enrolment_stability(k=ENROLMENT_SHOTS, seed=evaluate.SEED, draws=ENROLMENT_DRAWS, make=None):
    """How much a player's clean score depends on which shots were enrolled: for random enrolment sets of clean
    shots (leave-one-player-out, fixed camera), the median normalised distance of the other shots per c."""
    splits = json.loads(datasets.SPLITS.read_text(encoding="utf-8"))
    spl = evaluate.load_spl()
    rng, rows = np.random.default_rng(seed), []
    for fold in splits["folds"]:
        views, metadata = evaluate.training_data(fold["train"], spl, seed)
        b2 = (make() if make else baselines.PCAMahalanobis(FINAL_COMPONENTS)).fit(views, metadata)
        protocol = evaluate.cached_protocol(fold["test"][0], "fixed", spl, seed)
        clean = protocol.queries[(protocol.info.fault == "clean").to_numpy()]
        for draw in range(draws):
            order = rng.permutation(len(clean))
            references, queries = clean[order[:k]], clean[order[k:]]
            stats = profile_normalisation(leave_one_out_distances(b2, references))
            distances = b2.score(queries, references)
            rows.append({"player": protocol.player, "draw": draw,
                         **{f"spread_{c}": float(np.median(distances) / denominator(stats, c)) for c in SPREAD_CANDIDATES}})
    return pd.DataFrame(rows)


def choose_spread(checks):
    """The largest c whose ``checks`` row (clean, medium, enrolment_sd) passes the rule; c = 0 is the fallback."""
    passing = [c for c, row in sorted(checks.items())
               if abs(row["clean"] - ANCHOR_CLEAN) <= SPREAD_CLEAN_TOLERANCE
               and row["clean"] - row["medium"] >= SPREAD_MIN_FAULT_GAP and row["enrolment_sd"] <= SPREAD_MAX_ENROLMENT_SD]
    return max(passing, default=0)


def spread_checks(fixed, stability):
    """The rule's numbers for every candidate c, from fixed-camera samples and ``enrolment_stability``."""
    checks = {}
    for c in SPREAD_CANDIDATES:
        samples = norm_samples(fixed, c)
        report, entry = nested_report(samples), fit_mapping(samples)["overall"]
        scores = stability.assign(score=score_rows(stability[f"spread_{c}"], entry))
        checks[c] = {"clean": report["clean"]["median"], "medium": report["medium_faults"]["median"],
                     "largest": report["largest_faults"]["median"],
                     "enrolment_sd": float(scores.groupby("player").score.std().mean())}
    return checks


def fit_score_calibration(k=ENROLMENT_SHOTS, write=True, log=print, make=None, path=None):
    """Fit the score mapping on SPL under leave-one-player-out and save it; ``make`` and ``path``, for another score than B2."""
    fixed, random = calibration_samples("fixed", k, log=log, make=make), calibration_samples("random", k, log=log, make=make)
    mapping = fit_mapping(fixed)
    checks = spread_checks(fixed, enrolment_stability(k, make=make))
    c = choose_spread(checks)
    spread = norm_samples(fixed, c)
    norms = {"median": {**mapping["overall"], "spread_c": 0},
             "spread": {**fit_mapping(spread)["overall"], "spread_c": c}}
    result = {"method": "logistic in log relative distance: score = 100 / (1 + exp(slope x (log r - midpoint)))",
              "relative_distance": "B2 distance to the references / median leave-one-out distance of the references",
              "anchors": {"typical clean shot": ANCHOR_CLEAN, "typical medium fault": ANCHOR_FAULT,
                          "medium fault": "magnitude levels 2-3 of 4", "typical": "mean of per-player medians"},
              **mapping,
              "norms": norms,
              "spread": {"denominator": f"median + c x {ROBUST_SD} x MAD of the profile's leave-one-out distances",
                         "c": c, "candidates": {str(key): value for key, value in checks.items()},
                         "rule": f"largest c with nested clean median within {SPREAD_CLEAN_TOLERANCE:g} of {ANCHOR_CLEAN:g}, "
                                 f"medium faults at least {SPREAD_MIN_FAULT_GAP:g} below clean, and SD of the clean score "
                                 f"across enrolment sets at most {SPREAD_MAX_ENROLMENT_SD:g}"},
              "source": {"data": f"SPL Open Data 3D free throws, commit {SPL_COMMIT}, 2D virtual views",
                         "scheme": "leave-one-player-out: unseen players' shots against their own references",
                         "players": int(fixed.player.nunique()), "references": k, "components": make().fixed_components if make else FINAL_COMPONENTS,
                         "camera": "fixed (one camera per player)", "clean_shots": int((fixed.fault == "clean").sum()),
                         "faulted_shots": int((fixed.fault != "clean").sum())},
              "date": time.strftime("%Y-%m-%d"),
              "note": "A consistency score: how close a shot is to the player's own references. It is not a make/miss "
                      "probability and does not predict made shots.",
              "report_fixed_camera_nested": nested_report(fixed), "report_random_camera_nested": nested_report(random),
              "report_spread_fixed_camera_nested": nested_report(spread),
              "report_spread_random_camera_nested": nested_report(norm_samples(random, c))}
    if write:
        (path or CALIBRATION_JSON).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    return result


# ---------------------------------------------------------------- identification threshold

def identity_block(k, seed=evaluate.SEED):
    """Genuine vs unenrolled relative distances on the SPL folds (fixed camera) with k references.

    Per fold, B2 with ``FINAL_COMPONENTS`` components is fitted on the training players; each test
    player's clean queries are scored against their own first k references (genuine) and against every
    other player's k references seen through the same camera; the nearest of those is the impostor a
    real unenrolled player would meet. The threshold is the equal-error rate point: the share of genuine
    shots rejected equals the share of unenrolled shots accepted.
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
        own = FormScorer(protocol.references[:k], b2, calibration=None)
        others = [FormScorer(evaluate.identity_references(p, test, "fixed", spl, seed, k), b2, calibration=None)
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
    return {"threshold": threshold, "references": k, "genuine_shots": int(len(genuine)),
            "genuine_rejected": float((genuine > threshold).mean()),
            "unenrolled_player_accepted": float((impostor <= threshold).mean()),
            "nearest_profile_correct": float(np.concatenate(correct).mean()),
            "open_set_auc": evaluate.auc(genuine, impostor),
            "impostor_percentiles": np.percentile(impostor, np.arange(0, 101, 2)).round(4).tolist()}


def identity_threshold(ks=(ENROLMENT_SHOTS, 5), write=True):
    """Unknown-player thresholds per number of references (equal-error rate on the SPL folds)."""
    blocks = {str(k): identity_block(k) for k in ks}
    result = {"threshold": blocks[str(ks[0])]["threshold"], "references": ks[0],
              "measure": "B2 distance / profile's median leave-one-out reference distance",
              "rule": "equal error rate on the SPL folds", "components": FINAL_COMPONENTS,
              "condition": "fixed camera (SPL virtual views)",
              "confidence": "share of unenrolled SPL players' shots further from the profile than this shot",
              "by_references": blocks}
    if write:
        IDENTITY_JSON.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    return result


def load_identity_block(references=ENROLMENT_SHOTS):
    """The threshold block for the number of references closest to a profile's."""
    blocks = json.loads(IDENTITY_JSON.read_text(encoding="utf-8"))["by_references"]
    return blocks[min(blocks, key=lambda k: abs(int(k) - references))]


def identity_confidence(relative_distance, block):
    """Share of unenrolled SPL players' shots that lie further from a profile than this shot."""
    percentiles = np.asarray(block["impostor_percentiles"])
    return float(1.0 - np.interp(relative_distance, percentiles, np.linspace(0.0, 1.0, len(percentiles))))


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["threshold"]:
        print(json.dumps(identity_threshold(), indent=1))
    elif sys.argv[1:] == ["calibrate"]:
        print(json.dumps(fit_score_calibration(), indent=1))
