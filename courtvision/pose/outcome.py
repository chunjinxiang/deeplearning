"""Outcome-from-pose test: does the pose up to release predict made / missed? Pre-registered in docs/pose_plan.md ("Outcome-from-pose test",
16 Nov), before any feature or result. A separate question from the consistency score; no frozen scorer, mapping or result changes.

Data: labelled real shots with made or missed from the 6 Nov solo videos (phone A) and the old own adaptation shots (reserved own clips and the
online videos are never read). 4 people (p1 = old navy, p2 = old red). Each of the 7 recording groups enrols its first 10 usable windows, and
those shots are left out. Features: (a) kinematics up to release, (b) frozen V1 upper's consistency against the group's enrolment, (c) frozen
block 1 upper-body tokens, mean-pooled. The main run masks every frame after release (confidence 0, zero coordinates) in references and shots;
the secondary run uses the full window (-1.0 to +0.3 s) as the frozen scorers take it.

Usage: python -m courtvision.pose.outcome features | evaluate | all
Results: data/pose/outcome_results.json; features cached in outputs/pose/outcome/ (git-ignored).
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from courtvision.pose import preprocess
from courtvision.pose.shot_index import ROOT

RESULTS_JSON = ROOT / "data/pose/outcome_results.json"
CACHE = ROOT / "outputs/pose/outcome/features.npz"
GRID = preprocess.GRID48
RELEASE_ROW = int(np.argmin(np.abs(GRID)))           # the grid frame at release; later frames are after release
ENROL = 10
PCA_COMPONENTS = 10
JOINT_CONF = 0.3
SEED, BOOTSTRAP, REPEATS, PERMUTATIONS = 0, 2000, 5, 20
SESSION_PEOPLE = {"p1": "p1", "p2": "p2", "p3": "p3", "p4": "p4"}
OLD_PEOPLE = {"navy": "p1", "red": "p2"}             # data/pose/session_20261106_players.csv
# COCO joints, right-handed after normalisation: the shooting side is the right
R_SHOULDER, R_ELBOW, R_WRIST = 6, 8, 10
KNEES = ((11, 13, 15), (12, 14, 16))                 # hip, knee, ankle
KINEMATICS = ["elbow_angle_at_release", "wrist_above_shoulder_at_release", "smallest_knee_angle", "wrist_speed_before_release"]
B_MASKED = ["distance_ratio", "load_ratio", "set_ratio", "release_ratio"]
B_FULL = ["score", "load", "set", "release", "follow-through"]


def log(message):
    print(message, flush=True)


# ---------------------------------------------------------------- windows and features

def masked(windows):
    """Windows [n, 48, 17, 3] with every frame after release at confidence 0 and zero coordinates."""
    out = np.array(windows, float)
    out[:, RELEASE_ROW + 1:] = 0.0
    return out


def angle(a, b, c):
    """Angle at b in degrees, for points [..., 2]."""
    u, v = a - b, c - b
    cosine = np.sum(u * v, -1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def kinematics(window):
    """(a) for one normalised window [48, 17, 3] (torso units, y up, right-handed): only frames up to release are used."""
    w = np.array(window, float)
    xy = np.where(w[..., 2:] >= JOINT_CONF, w[..., :2], np.nan)
    r = RELEASE_ROW
    elbow = float(angle(xy[r, R_SHOULDER], xy[r, R_ELBOW], xy[r, R_WRIST]))
    height = float(xy[r, R_WRIST, 1] - xy[r, R_SHOULDER, 1])
    load = (GRID >= -1.0) & (GRID <= -0.1)
    knees = np.concatenate([angle(xy[load, hip], xy[load, knee], xy[load, ankle]) for hip, knee, ankle in KNEES])
    knee = float(np.nanmin(knees)) if np.isfinite(knees).any() else np.nan
    last = np.flatnonzero((GRID >= -0.1) & (np.arange(len(GRID)) <= r))
    steps = np.linalg.norm(np.diff(xy[last, R_WRIST], axis=0), axis=-1) / np.diff(GRID[last])
    speed = float(np.nanmean(steps)) if np.isfinite(steps).any() else np.nan
    return [elbow, height, knee, speed]


def session_rows():
    """Labelled real 6 Nov solo shots on phone A with made or missed, in recording order, with their usable windows."""
    from courtvision.pose import final_tests, session
    review = session.load_review().set_index("shot_id")
    rows = []
    for shooter, shots in final_tests.session_shots().items():
        for shot in shots:
            if shot["A"] is None:
                continue
            rows.append({"group": shooter, "person": SESSION_PEOPLE[shooter], "source": "session", "shot": shot["shot_id"],
                         "outcome": review.loc[shot["shot_id"], "made/missed"], "window": shot["A"]})
    return rows


def old_rows():
    """Labelled old own adaptation shots (reserved clips excluded by construction), in session order, with their usable windows."""
    from app.pose import distill_eval
    from courtvision.pose import datasets, score_diagnosis
    _, table = score_diagnosis.own_shots()
    index = distill_eval.adaptation_index().set_index("shot_uid", drop=False)
    rows = []
    for key, group in score_diagnosis.players(table).items():
        shots = index.loc[group.shot_uid]
        for uid, window in distill_eval.usable_windows(shots, datasets.KEYPOINTS).items():
            rows.append({"group": score_diagnosis.group_name(key), "person": OLD_PEOPLE[key[1]], "source": "old", "shot": uid,
                         "outcome": shots.loc[uid, "outcome"], "window": window})
    return rows


def consistency(profile, window, mapped):
    """(b) for one shot against a group's enrolment: the masked run's ratios, or the full run's calibrated scores."""
    card = profile.score(window)
    if mapped:
        return [card["score"], *[card["phases"][name] for name in ("load", "set", "release", "follow-through")]]
    from courtvision.pose import live
    cells = profile.cells(profile.knn.deviation_map(np.asarray(window, float)[None], profile.references)[0])
    ratios = np.nanmean(cells, axis=1) / np.median(profile.loo_phases, axis=0)
    phases = list(live.PHASES)
    return [card["relative_distance"], *[float(ratios[phases.index(name)]) for name in ("load", "set", "release")]]


def pooled_tokens(block, windows, upto_release):
    """(c) frozen block 1's reduced tokens [n, 48, 17, D], mean over the upper-body tokens and (main run) the frames up to release."""
    from courtvision.pose import upper
    tokens = np.asarray(block.tokens.project(np.ascontiguousarray(windows)), float)[:, :, upper.UPPER_TOKENS]
    if upto_release:
        tokens = tokens[:, :RELEASE_ROW + 1]
    return np.nanmean(tokens, axis=(1, 2))


def build_features():
    """Every feature, once; cached. The frozen fits come through frozen.load (all its checks), at the freeze's thread count."""
    from courtvision.pose import final_tests, frozen, live, threads
    fits = frozen.load(["V1 upper", "block 1"])
    rows = [r for r in session_rows() + old_rows() if r["outcome"] in ("made", "missed")]
    groups = {}
    for row in rows:
        groups.setdefault(row["group"], []).append(row)
    kept, a, b_masked, b_full, references = [], [], [], [], {}
    with threads.freeze_threads():
        for name, members in groups.items():
            enrol, later = members[:ENROL], members[ENROL:]
            refs = np.array([m["window"] for m in enrol])
            references[name] = [m["shot"] for m in enrol]
            masked_profile = live.FormScorer(masked(refs), fits["V1 upper"])
            full_profile = live.FormScorer(refs, fits["V1 upper"], calibration=final_tests.mapping_of("V1 upper"))
            for m in later:
                kept.append(m)
                a.append(kinematics(m["window"]))
                b_masked.append(consistency(masked_profile, masked(m["window"][None])[0], mapped=False))
                b_full.append(consistency(full_profile, m["window"], mapped=True))
            log(f"{name}: enrolled {len(enrol)}, {len(later)} shots")
        windows = np.array([m["window"] for m in kept])
        c_masked = pooled_tokens(fits["block 1"], masked(windows), upto_release=True)
        c_full = pooled_tokens(fits["block 1"], windows, upto_release=False)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, a=np.array(a), b_masked=np.array(b_masked), b_full=np.array(b_full), c_masked=c_masked, c_full=c_full,
             y=np.array([m["outcome"] == "made" for m in kept]), person=np.array([m["person"] for m in kept]),
             group=np.array([m["group"] for m in kept]), source=np.array([m["source"] for m in kept]), shot=np.array([m["shot"] for m in kept]),
             references=json.dumps(references))
    log(f"features: {len(kept)} shots, {int(np.sum([m['outcome'] == 'made' for m in kept]))} made")


# ---------------------------------------------------------------- models and evaluation

def model(kind, ab_columns, c_columns):
    from sklearn.compose import ColumnTransformer
    from sklearn.decomposition import PCA
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    parts = []
    if ab_columns:
        parts.append(("ab", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), ab_columns))
    if c_columns:
        parts.append(("c", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                                     ("pca", PCA(PCA_COMPONENTS, random_state=SEED))]), c_columns))
    head = (LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000) if kind == "logistic" else
            HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, class_weight="balanced", random_state=SEED))
    return Pipeline([("features", ColumnTransformer(parts)), ("model", head)])


def matrix(data, sets, run):
    """(X, ab column indices, c column indices, names) for feature sets among a, b, c, in the masked or full run."""
    blocks, names = [], []
    if "a" in sets:
        blocks.append(data["a"]), names.extend(KINEMATICS)
    if "b" in sets:
        blocks.append(data[f"b_{run}"]), names.extend(B_MASKED if run == "masked" else B_FULL)
    ab = list(range(len(names)))
    if "c" in sets:
        c = data[f"c_{run}"]
        blocks.append(c), names.extend(f"block1_{k}" for k in range(c.shape[1]))
    c_columns = list(range(len(ab), len(names)))
    return np.concatenate(blocks, axis=1), ab, c_columns, names


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p)) if len(set(y)) == 2 else float("nan")


def bootstrap_ci(y, p, person, seed=SEED, resamples=BOOTSTRAP):
    """95% CI of the pooled AUC, resampling shots within each person."""
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(person == name) for name in np.unique(person)]
    values = []
    for _ in range(resamples):
        pick = np.concatenate([rng.choice(m, len(m)) for m in members])
        values.append(auc(y[pick], p[pick]))
    values = np.array(values)
    values = values[np.isfinite(values)]
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def leave_one_person_out(X, y, person, kind, ab, c, groups=None):
    """Pooled out-of-fold probabilities over the 4 people, and the AUC drop when each feature group is permuted in the test fold."""
    p = np.zeros(len(y))
    permuted = {name: np.zeros((PERMUTATIONS, len(y))) for name in (groups or {})}
    rng = np.random.default_rng(SEED)
    for held in np.unique(person):
        test, train = person == held, person != held
        fitted = model(kind, ab, c).fit(X[train], y[train])
        p[test] = fitted.predict_proba(X[test])[:, 1]
        for name, columns in (groups or {}).items():
            for k in range(PERMUTATIONS):
                shuffled = X[test].copy()
                shuffled[:, columns] = shuffled[rng.permutation(len(shuffled))][:, columns]
                permuted[name][k, test] = fitted.predict_proba(shuffled)[:, 1]
    return p, {name: float(np.mean([auc(y, row) for row in values])) for name, values in permuted.items()}


def within_person(X, y, person, kind, ab, c):
    """Stratified CV inside each person (up to 5 folds, as many as the person's made shots allow), repeated; mean AUC per person."""
    from sklearn.model_selection import RepeatedStratifiedKFold
    out = {}
    for name in np.unique(person):
        rows = np.flatnonzero(person == name)
        folds = int(min(5, y[rows].sum(), (~y[rows]).sum()))
        if folds < 2:
            out[name] = None
            continue
        splitter = RepeatedStratifiedKFold(n_splits=folds, n_repeats=REPEATS, random_state=SEED)
        values, p, fold = [], np.zeros(len(rows)), 0
        for train, test in splitter.split(X[rows], y[rows]):
            fitted = model(kind, ab, c).fit(X[rows][train], y[rows][train])
            p[test] = fitted.predict_proba(X[rows][test])[:, 1]
            fold += 1
            if fold % folds == 0:
                values.append(auc(y[rows], p))
        out[name] = float(np.mean(values))
    done = [v for v in out.values() if v is not None]
    return {"per_person": out, "mean": float(np.mean(done)) if done else None}


ROWS = [  # (label, model, feature sets, run); the first is the pre-registered main test
    ("main: logistic, a+b+c, masked", "logistic", "abc", "masked"),
    ("logistic, a only", "logistic", "a", "masked"),
    ("logistic, b only, masked", "logistic", "b", "masked"),
    ("logistic, c only, masked", "logistic", "c", "masked"),
    ("gradient boosting, a+b+c, masked", "boosting", "abc", "masked"),
    ("secondary: logistic, a+b+c, full window", "logistic", "abc", "full"),
    ("secondary: logistic, b only, full window", "logistic", "b", "full"),
]


def evaluate():
    data = dict(np.load(CACHE, allow_pickle=False))
    y, person = data["y"].astype(bool), data["person"]
    results = {"preregistered": "docs/pose_plan.md, Outcome-from-pose test (16 Nov)", "shots": int(len(y)), "made": int(y.sum()),
               "per_person": {name: {"shots": int((person == name).sum()), "made": int(y[person == name].sum())} for name in np.unique(person)},
               "per_group": {name: {"shots": int((data["group"] == name).sum()), "made": int(y[data["group"] == name].sum())}
                             for name in np.unique(data["group"])},
               "enrolment_left_out": json.loads(str(data["references"])), "rows": []}
    for label, kind, sets, run in ROWS:
        X, ab, c, names = matrix(data, sets, run)
        groups = None
        if label.startswith("main"):
            groups = {"a kinematics": list(range(0, 4)), "b consistency": list(range(4, 8)), "c block 1": c}
        p, permuted = leave_one_person_out(X, y, person, kind, ab, c, groups)
        pooled = auc(y, p)
        row = {"row": label, "model": kind, "features": sets, "window": run, "leave_one_person_out": {
                   "pooled_auc": pooled, "ci": bootstrap_ci(y, p, person), "per_person_auc": {n: auc(y[person == n], p[person == n]) for n in np.unique(person)}},
               "within_person": within_person(X, y, person, kind, ab, c)}
        if permuted:
            row["permutation_auc_drop"] = {name: pooled - value for name, value in permuted.items()}
        results["rows"].append(row)
        log(f"{label}: LOPO AUC {pooled:.3f} {row['leave_one_person_out']['ci']}, within {row['within_person']['mean']:.3f}")
    rates = np.array([(y[person == n].sum() - y[i]) / ((person == n).sum() - 1) for i, n in enumerate(person)])
    results["baselines"] = {"chance": 0.5, "base_rate": {"pooled_auc": auc(y, rates), "ci": bootstrap_ci(y, rates, person),
                                                         "note": "each shot gets its person's make rate from that person's other shots"}}
    X, ab, _, names = matrix(data, "ab", "masked")
    fitted = model("logistic", ab, []).fit(X, y)
    coefficients = fitted.named_steps["model"].coef_[0]
    results["main_coefficients_ab"] = dict(sorted(zip(names, map(float, coefficients)), key=lambda kv: -abs(kv[1])))
    main = results["rows"][0]["leave_one_person_out"]
    results["decision"] = {"rule": "pose helps only if the main row's leave-one-person-out pooled AUC has a 95% CI lower bound above 0.5",
                           "ci_lower": main["ci"][0], "pose_helps": bool(main["ci"][0] > 0.5)}
    temporary = RESULTS_JSON.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, RESULTS_JSON)
    log(f"decision: pose helps = {results['decision']['pose_helps']} (CI lower {main['ci'][0]:.3f})")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["features", "evaluate", "all"])
    args = parser.parse_args()
    if args.step in ("features", "all"):
        build_features()
    if args.step in ("evaluate", "all"):
        evaluate()


if __name__ == "__main__":
    main()
