"""The final tests, run once on the frozen scorers, exactly as pre-registered in docs/pose_plan.md ("Online test videos", "Recording-session
test", "One rule for all candidates"). Results go in data/pose/final_tests.json after every step.

- online: olsino, babic and hamforfree. Every frozen scorer, arm faults and the knee check, and the one rule for all candidates.
- angle: the 6 Nov session, phone A against phone B, with the knee check, and the "Deep" option rule.
- crossday: p1 and p2, enrolled on the 26 Oct footage against the same day.

Keypoints: stock yolo11m-pose at 1280 px, the shooter's known hand and ``release.own_shot_release``, searching 0.5 s either side of the
candidate's release, with the tracking gap converted to each video's frame rate. Faults are the 2D synthetic ones. Every scorer comes from
``frozen.load``, which refuses anything that isn't the frozen fit.

Usage: python -m courtvision.pose.final_tests online | angle | crossday | all
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from courtvision.pose import adapt_data, datasets, deep_last, evaluate, faults, frozen, live, online, preprocess, release, score_diagnosis, session
from courtvision.pose.shot_index import ROOT

RESULTS_JSON = ROOT / "data/pose/final_tests.json"
ARM = {"elbow_flare": (faults.elbow_flare_2d, (15, 20)), "short_follow_through": (faults.short_follow_through_2d, (0.6, 0.8))}
KNEE = (0.45, 0.6)
SEARCH_S = 0.5
BOOTSTRAP = 2000
SEED = 0
MAX_SCORE_LOSS = 5.0
NO_RATIO = ("B2 + block 1", "V1 upper + A")            # z-score sums: a ratio to the references means nothing
RULE_CANDIDATES = ("V1 upper", "V1 upper + A", "V3-early", "V3-aug", "A-real")
DEEP_CANDIDATES = ("V1 upper", "V1 upper + A", "block 1")


def log(message):
    print(message, flush=True)


def load():
    return json.loads(RESULTS_JSON.read_text(encoding="utf-8")) if RESULTS_JSON.is_file() else {}


def save(results):
    temporary = RESULTS_JSON.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, RESULTS_JSON)


# ---------------------------------------------------------------- the knee check

def reduced_knee_bend_2d(sequence, fraction, times=preprocess.GRID48):
    """The knee check, as pre-registered: in the load phase, with the same ramp, feet stay planted and, for each leg, the knee is blended by
    ``fraction`` towards the straight line from hip to ankle, and the hip is blended away from the ankle towards a straight leg of thigh + shank
    length, both in image space. Joints above the hips don't move."""
    out = np.array(sequence, float)
    weight = faults.ramp(times, *faults.PHASES["reduced_knee_bend"]) * fraction
    for hip, knee, ankle in ((faults.L_HIP, faults.L_KNEE, faults.L_ANKLE), (faults.R_HIP, faults.R_KNEE, faults.R_ANKLE)):
        h, k, a = (np.array(sequence, float)[:, joint, :2] for joint in (hip, knee, ankle))
        thigh, shank = np.linalg.norm(h - k, axis=1), np.linalg.norm(k - a, axis=1)
        axis = (h - a) / np.linalg.norm(h - a, axis=1, keepdims=True)
        on_line = a + axis * np.sum((k - a) * axis, axis=1, keepdims=True)
        straight = a + axis * (thigh + shank)[:, None]
        out[:, knee, :2] = k + weight[:, None] * (on_line - k)
        out[:, hip, :2] = h + weight[:, None] * (straight - h)
    return out


def faulted(windows, knee=True):
    """{(fault, size): faulted windows} for the arm faults, and the knee check if asked."""
    out = {(kind, size): np.array([function(window, size)[0] for window in windows]) for kind, (function, sizes) in ARM.items() for size in sizes}
    if knee:
        out.update({("knee", size): np.array([reduced_knee_bend_2d(window, size) for window in windows]) for size in KNEE})
    return out


# ---------------------------------------------------------------- windows

def shot_window(path, box, release_frame, fps, hand):
    """(normalised window [48, 17, 3], None) of the person in ``box``, or (None, why not)."""
    if not path.is_file():
        return None, "no poses"
    frames, detections = session.load_window(path)
    track = session.person_track(frames.astype(float), detections, [float(v) for v in box], int(release_frame), max_gap=session.gap_frames(fps))
    if track is None:
        return None, "no track"
    keypoints = np.full((len(frames), 17, 3), np.nan)
    keypoints[np.searchsorted(frames, track["frames"].astype(int))] = track["keypoints"]
    times, look = frames / fps, round(SEARCH_S * fps)
    found = release.own_shot_release(frames, times, keypoints, int(release_frame) - look, int(release_frame) + look, before=0, side=hand)
    if not found.found:
        return None, "no release"
    raw = preprocess.window(times, keypoints, times[found.frame])
    if datasets.incomplete_fraction(raw) > datasets.MAX_MISSING_FRAMES:
        return None, "incomplete"
    sequence, torso = preprocess.normalise_2d(raw, hand)
    return (sequence, None) if np.isfinite(torso) else (None, "no torso")


def online_shots():
    """{video: list of {"shot_id", "A": window or None, "why"}}, labelled real shots in time order."""
    review = online.load_review()
    rates = pd.read_csv(online.MANIFEST).set_index("recording").fps
    out = {}
    for video, rows in review[review["real shot (Y/N)"] == "Y"].groupby("recording", sort=False):
        shots = []
        for shot in rows.sort_values("release_frame", key=lambda column: column.astype(int)).itertuples():
            window, why = shot_window(online.POSES / "accurate" / f"{shot.shot_id}.npz", [shot.x1, shot.y1, shot.x2, shot.y2], shot.release_frame, float(rates[video]), shot.hand)
            shots.append({"shot_id": shot.shot_id, "A": window, "why": why})
        out[video] = shots
    return out


def session_shots():
    """{shooter: list of {"shot_id", "A", "B", "why"}}, labelled real shots in order of the recordings' start time."""
    review = session.load_review()
    manifest = pd.read_csv(session.MANIFEST)
    rates, starts = manifest.set_index(["phone", "recording"]).fps, manifest[manifest.phone == "A"].set_index("recording").recorded_utc
    hands = session.load_ids()["shooting_hand"]
    rows = review[(review["real shot (Y/N)"] == "Y") & review.recording.str.startswith("individual")].copy()
    rows["start"] = rows.recording.map(starts)
    out = {}
    for shot in rows.sort_values(["start", "release_frame"]).itertuples():
        hand = hands[shot.shooter]
        a, why = shot_window(session.pose_file(shot.shot_id), [shot.x1, shot.y1, shot.x2, shot.y2], shot.release_frame, float(rates["A", shot.recording]), hand)
        b = None
        if shot.phone_b_match in session.MATCHED:
            b, _ = shot_window(session.POSES / "accurate" / "B" / f"{shot.shot_id}.npz", [shot.phone_b_x1, shot.phone_b_y1, shot.phone_b_x2, shot.phone_b_y2],
                               shot.phone_b_release_frame, float(rates["B", shot.recording]), hand)
        out.setdefault(shot.shooter, []).append({"shot_id": shot.shot_id, "A": a, "B": b, "why": why})
    return out


def split(shots):
    """(10 enrolment windows, later shots): the first 10 usable phone A shots, with no outlier review, and every shot after them."""
    usable = [index for index, shot in enumerate(shots) if shot["A"] is not None]
    if len(usable) < live.ENROLMENT_SHOTS:
        return None, []
    last = usable[live.ENROLMENT_SHOTS - 1]
    return np.array([shots[index]["A"] for index in usable[:live.ENROLMENT_SHOTS]]), shots[last + 1:]


# ---------------------------------------------------------------- scoring

def mapping_of(name):
    row = json.loads(frozen.FROZEN_JSON.read_text(encoding="utf-8"))["scorers"][name]["mapping"]
    return None if row is None else json.loads((ROOT / row["file"]).read_text(encoding="utf-8"))


def distance_model(name, scorer):
    """The model behind the 0-100 score: the fusion's mapping was fitted on softplus of its z-score."""
    return deep_last.FusionDistance(scorer) if name == "V1 upper + A" else scorer


def score_group(name, scorer, references, windows, knee=True):
    """{"clean", "r", "score", cells}: distances of clean and faulted windows against one enrolment, r and the app's 0-100 score."""
    clean = np.asarray(scorer.score(windows, references), float)
    out = {"clean": clean, **{key: np.asarray(scorer.score(values, references), float) for key, values in faulted(windows, knee).items()}}
    typical = float(np.median(live.leave_one_out_distances(scorer, references)))
    out["r"] = None if name in NO_RATIO else clean / typical
    mapping = mapping_of(name)
    if mapping is not None:
        model = distance_model(name, scorer)
        profile = live.FormScorer(references, model, calibration=mapping)
        values = np.asarray(model.score(windows, references), float)
        out["score"] = live.calibrated_array(values / profile.divisor, (profile.score_entry["slope"], profile.score_entry["midpoint"]))
    return out


def shooter_auc(group, kinds):
    """Mean AUC over the fault cells of these kinds, for one shooter: clean later shots against the same shots with a fault."""
    return float(np.mean([evaluate.auc(group["clean"], values) for key, values in group.items() if isinstance(key, tuple) and key[0] in kinds]))


def resampled(group, picks):
    return {key: (values[picks] if isinstance(values, np.ndarray) else values) for key, values in group.items()}


def bootstrap(groups, statistic, reference, names, seed=SEED, resamples=BOOTSTRAP):
    """{name: [low, high]} of the paired difference from ``reference``, resampling shooters, then shots within each shooter.
    ``groups``: {name: {shooter: group}}; ``statistic(groups of one scorer) -> value``."""
    rng = np.random.default_rng(seed)
    shooters = sorted(groups[reference])
    differences = {name: [] for name in names}
    for _ in range(resamples):
        chosen = rng.choice(len(shooters), len(shooters), replace=True)
        picks = [(f"{shooters[i]}#{n}", shooters[i], rng.integers(0, len(groups[reference][shooters[i]]["clean"]), len(groups[reference][shooters[i]]["clean"]))) for n, i in enumerate(chosen)]
        value = lambda name: statistic({key: resampled(groups[name][shooter], index) for key, shooter, index in picks})
        base = value(reference)
        for name in names:
            differences[name].append(value(name) - base)
    return {name: np.percentile(values, [2.5, 97.5]).tolist() for name, values in differences.items()}


def mean_auc(kinds):
    return lambda groups: float(np.mean([shooter_auc(group, kinds) for group in groups.values()]))


def median_score(groups):
    return float(np.mean([np.median(group["score"]) for group in groups.values()]))


def median_r(groups):
    return float(np.mean([np.median(group["r"]) for group in groups.values()]))


def summary(groups):
    """Per scorer: fault AUC (arm, knee), r and 0-100 clean medians, per shooter and as the mean over shooters."""
    first = next(iter(groups.values()))
    row = {"arm_auc": mean_auc(ARM)(groups), "knee_auc": mean_auc(("knee",))(groups) if any(key[0] == "knee" for key in first if isinstance(key, tuple)) else None,
           "per_shooter": {shooter: {"shots": int(len(group["clean"])), "arm_auc": shooter_auc(group, ARM), "median_r": None if group["r"] is None else float(np.median(group["r"])),
                                     "median_score": float(np.median(group["score"])) if "score" in group else None} for shooter, group in groups.items()}}
    row["median_r"] = None if first["r"] is None else median_r(groups)
    row["median_score"] = median_score(groups) if "score" in first else None
    return row


# ---------------------------------------------------------------- the online test

def run_online():
    shots = online_shots()
    scorers = frozen.load(frozen.ONLINE)
    usable = {video: {"labelled_real": len(rows), "usable": sum(row["A"] is not None for row in rows), "reasons": pd.Series([row["why"] for row in rows if row["why"]]).value_counts().to_dict()}
              for video, rows in shots.items()}
    groups = {name: {} for name in scorers}
    for video, rows in shots.items():
        references, later = split(rows)
        windows = np.array([row["A"] for row in later if row["A"] is not None])
        for name, scorer in scorers.items():
            groups[name][video] = score_group(name, scorer, references, windows)
        log(f"online {video}: {len(windows)} later shots scored")
    table = {name: summary(group) for name, group in groups.items()}
    against_b2 = bootstrap(groups, mean_auc(ARM), "B2", [name for name in scorers if name != "B2"])
    knee_b2 = bootstrap(groups, mean_auc(("knee",)), "B2", [name for name in scorers if name != "B2"], seed=SEED + 1)
    against_a = bootstrap(groups, mean_auc(ARM), "A", list(RULE_CANDIDATES), seed=SEED + 2)
    for name in scorers:
        table[name]["arm_ci_vs_b2"] = against_b2.get(name)
        table[name]["knee_ci_vs_b2"] = knee_b2.get(name)
        table[name]["arm_ci_vs_a"] = against_a.get(name)
    rule = one_rule(table)
    results = load()
    results["online"] = {"shots": usable, "later_shots": {video: int(len(group["clean"])) for video, group in groups["B2"].items()}, "scorers": table, "rule": rule}
    save(results)
    log(json.dumps(rule, indent=1))


def one_rule(table):
    """'One rule for all candidates': beat A on the online arm-fault AUC with the CI of the difference above 0, and a median clean score not
    lower than A's by more than 5 points. The highest AUC among those that pass becomes the default; A-real replaces A only if it passes and
    beats the others."""
    a = table["A"]
    checks = {}
    for name in RULE_CANDIDATES:
        row = table[name]
        checks[name] = {"arm_auc": row["arm_auc"], "a_arm_auc": a["arm_auc"], "difference": row["arm_auc"] - a["arm_auc"], "ci": row["arm_ci_vs_a"],
                        "auc_passes": bool(row["arm_ci_vs_a"][0] > 0), "median_score": row["median_score"], "a_median_score": a["median_score"],
                        "score_passes": bool(row["median_score"] >= a["median_score"] - MAX_SCORE_LOSS)}
        checks[name]["passes"] = checks[name]["auc_passes"] and checks[name]["score_passes"]
    passing = [name for name in RULE_CANDIDATES if checks[name]["passes"]]
    best = max(passing, key=lambda name: checks[name]["arm_auc"]) if passing else None
    return {"compared": len(RULE_CANDIDATES), "checks": checks, "passing": passing, "default": best or "A",
            "classical": "A-real" if best == "A-real" else "A", "changes_default": best is not None}


# ---------------------------------------------------------------- the angle test and the Deep option

def run_angle():
    shots = session_shots()
    scorers = frozen.load(frozen.SESSION)
    phones = {phone: {name: {} for name in scorers} for phone in ("A", "B")}
    drops = {name: {} for name in scorers}
    counts = {}
    for shooter, rows in shots.items():
        references, later = split(rows)
        counts[shooter] = {"labelled": len(rows), "usable_phone_a": sum(row["A"] is not None for row in rows), "later": len(later),
                           "later_phone_a": sum(row["A"] is not None for row in later), "later_phone_b": sum(row["B"] is not None for row in later),
                           "later_both": sum(row["A"] is not None and row["B"] is not None for row in later)}
        both = [row for row in later if row["A"] is not None and row["B"] is not None]
        for name, scorer in scorers.items():
            for phone in ("A", "B"):
                windows = np.array([row[phone] for row in later if row[phone] is not None])
                phones[phone][name][shooter] = score_group(name, scorer, references, windows)
            if name not in NO_RATIO:
                typical = float(np.median(live.leave_one_out_distances(scorer, references)))
                pair = [np.asarray(scorer.score(np.array([row[phone] for row in both]), references), float) / typical for phone in ("A", "B")]
                drops[name][shooter] = {"clean": pair[1] - pair[0], "r": pair[1] - pair[0]}
        log(f"angle {shooter}: {counts[shooter]}")
    results = load()
    out = {"counts": counts, "phones": {}}
    for phone, groups in phones.items():
        table = {name: summary(group) for name, group in groups.items()}
        b2 = bootstrap(groups, mean_auc(ARM), "B2", [name for name in scorers if name != "B2"], seed=SEED + 10)
        a = bootstrap(groups, mean_auc(ARM), "A", list(DEEP_CANDIDATES), seed=SEED + 11)
        knee = bootstrap(groups, mean_auc(("knee",)), "B2", [name for name in scorers if name != "B2"], seed=SEED + 12)
        for name in scorers:
            table[name].update({"arm_ci_vs_b2": b2.get(name), "arm_ci_vs_a": a.get(name), "knee_ci_vs_b2": knee.get(name)})
        out["phones"][phone] = table
    ratio = {name: groups for name, groups in drops.items() if groups}
    out["drop"] = {name: float(np.mean([np.median(group["r"]) for group in groups.values()])) for name, groups in ratio.items()}
    out["drop_ci_vs_b2"] = bootstrap(ratio, lambda groups: float(np.mean([np.median(group["r"]) for group in groups.values()])), "B2", [name for name in ratio if name != "B2"], seed=SEED + 13)
    b2_scores = {shooter: float(np.median(phones["B"]["B2"][shooter]["score"])) - float(np.median(phones["A"]["B2"][shooter]["score"])) for shooter in shots}
    out["b2_score_drop"] = {"per_shooter": b2_scores, "mean": float(np.mean(list(b2_scores.values())))}
    out["deep_rule"] = deep_rule(out["phones"])
    results["angle"] = out
    save(results)
    log(json.dumps(out["deep_rule"], indent=1))


def deep_rule(phones):
    """A candidate becomes a selectable "Deep" option, not the default, if it isn't worse than A on phone A and on phone B: the CI of the
    difference in arm-fault AUC from A isn't entirely below 0. If several pass, the one with the higher mean AUC over the two phones."""
    checks = {name: {phone: {"arm_auc": phones[phone][name]["arm_auc"], "a_arm_auc": phones[phone]["A"]["arm_auc"], "ci": phones[phone][name]["arm_ci_vs_a"],
                             "passes": bool(phones[phone][name]["arm_ci_vs_a"][1] >= 0)} for phone in ("A", "B")} for name in DEEP_CANDIDATES}
    passing = [name for name in DEEP_CANDIDATES if all(checks[name][phone]["passes"] for phone in ("A", "B"))]
    chosen = max(passing, key=lambda name: np.mean([checks[name][phone]["arm_auc"] for phone in ("A", "B")])) if passing else None
    return {"checks": checks, "passing": passing, "deep_option": chosen}


# ---------------------------------------------------------------- the cross-day test

def run_crossday():
    shots = session_shots()
    scorers = frozen.load(frozen.SESSION)
    links = pd.read_csv(ROOT / "data/pose/session_20261106_players.csv").dropna(subset=["old_groups"])
    sequences, table = score_diagnosis.own_shots()
    old = {score_diagnosis.group_name(key): sequences[group.row.to_numpy()][:live.ENROLMENT_SHOTS] for key, group in score_diagnosis.players(table).items()}
    out = {}
    for link in links.itertuples():
        same, later = split(shots[link.shooter])
        names = [name.strip() for name in link.old_groups.split(";")]
        for phone in ("A", "B"):
            windows = np.array([row[phone] for row in later if row[phone] is not None])
            rng = np.random.default_rng([SEED, 20, len(windows)])
            picks = [rng.integers(0, len(windows), len(windows)) for _ in range(BOOTSTRAP)]
            for name, scorer in scorers.items():
                today = score_group(name, scorer, same, windows, knee=False)
                before = [score_group(name, scorer, old[group], windows, knee=False) for group in names]
                row = {"shots": int(len(windows)), "old_groups": names, "auc_same_day": shooter_auc(today, ARM), "auc_old": float(np.mean([shooter_auc(group, ARM) for group in before]))}
                if today["r"] is not None:
                    row["gap"] = float(np.mean([np.median(group["r"]) for group in before]) - np.median(today["r"]))
                    gaps = [float(np.mean([np.median(group["r"][p]) for group in before]) - np.median(today["r"][p])) for p in picks]
                    row["gap_ci"] = np.percentile(gaps, [2.5, 97.5]).tolist()
                differences = [float(np.mean([shooter_auc(resampled(group, p), ARM) for group in before])) - shooter_auc(resampled(today, p), ARM) for p in picks[:500]]
                row["auc_difference"] = row["auc_old"] - row["auc_same_day"]
                row["auc_difference_ci"] = np.percentile(differences, [2.5, 97.5]).tolist()
                out.setdefault(link.shooter, {}).setdefault(phone, {})[name] = row
        log(f"cross-day {link.shooter} done")
    results = load()
    results["crossday"] = out
    save(results)


STEPS = {"online": run_online, "angle": run_angle, "crossday": run_crossday}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=[*STEPS, "all"])
    args = parser.parse_args()
    for name, step in STEPS.items():
        if args.command in (name, "all") and name not in load():
            step()
            log(f"{name} done")


if __name__ == "__main__":
    main()
