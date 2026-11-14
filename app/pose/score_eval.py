"""Longer evaluation of the consistency score on own footage (scripted, no video needed).

Per player and recording, in session order: enrol the first 10 usable shots, drop flagged outliers as the
scripted reviewer does, then score all later usable shots. Only own adaptation shots are used; the reserved
own test clips are never loaded. Shots come from the stored keypoints (same detector and preprocessing as
Accurate, offline release); the live path is checked separately by ``app.pose.replay``.

Reported per player: median and middle 50% under each normalisation (spread, median, and absolute: the
distance over the pooled SPL typical distance), with enrolment choices for comparison, and the score drop when
the 2D synthetic faults are applied to the same later shots. The same faults on SPL shots seen from behind
are the positive control: they show the faults themselves work. Mined shots are a secondary row: their player
comes from torso hue and is unconfirmed.

Usage: python -m app.pose.score_eval
"""
import json

import numpy as np
import pandas as pd

from courtvision.pose import baselines, datasets, evaluate, faults, live, score_diagnosis
from courtvision.pose.shot_index import ROOT

RESULTS_JSON = ROOT / "data/pose/live_score_eval.json"
ENROLLED = live.ENROLMENT_SHOTS
FAULTS = {"elbow_flare": faults.elbow_flare_2d, "short_follow_through": faults.short_follow_through_2d}
FAULT_PHASES = {"elbow_flare": "release", "short_follow_through": "follow-through"}     # the phase bar each should lower
SAME_SPOT = 0.10                     # spot distance below which a shot counts as taken at the enrolment spots


def summary(values):
    values = np.asarray(values, float)
    return {"shots": int(len(values)), "median": float(np.median(values)), "p25": float(np.percentile(values, 25)),
            "p75": float(np.percentile(values, 75))}


def enrol(b2, windows):
    """The scripted reviewer: the kept indices of these enrolment windows (flagged outliers dropped)."""
    return np.setdiff1d(np.arange(len(windows)), live.flag_outliers(b2, windows)["flagged"])


def scorers(b2, references, calibration):
    """{normalisation: distance -> score}, for the same references."""
    stats = live.profile_normalisation(live.leave_one_out_distances(b2, references))
    entry = calibration["norms"]
    absolute_distance = float(np.mean([p["typical_distance"] for p in calibration["absolute_reference"]]))

    def mapped(name, divisor):
        mapping = (entry[name]["slope"], entry[name]["midpoint"])
        return lambda distances: live.calibrated_array(np.asarray(distances, float) / divisor, mapping)

    return {"spread": mapped("spread", live.denominator(stats, entry["spread"]["spread_c"])),
            "median": mapped("median", stats["median"]), "absolute": mapped("median", absolute_distance)}, stats


def score_shots(b2, references, queries, calibration):
    distances = b2.score(queries, references)
    score, stats = scorers(b2, references, calibration)
    return {name: summary(function(distances)) for name, function in score.items()}, stats


def fault_check(b2, references, queries, calibration):
    """Paired effect of each 2D fault and size on the same later shots: the drop of the headline score, its AUC
    (clean against faulted distances, for B2) and the drop of the matching phase bar (from the B5-kNN map)."""
    scorer = live.FormScorer(references, b2, calibration=calibration)
    score = scorers(b2, references, calibration)[0]["spread"]
    clean_distance = b2.score(queries, references)
    clean_cards = [scorer.score(q) for q in queries]
    results = {}
    for kind, function in FAULTS.items():
        for level, magnitude in enumerate(sorted(m for m in faults.MAGNITUDES[kind] if m), start=1):
            faulted = np.array([function(q, magnitude)[0] for q in queries])
            distance = b2.score(faulted, references)
            phase = FAULT_PHASES[kind]
            cards = [scorer.score(q) for q in faulted]
            before, after = np.array([c["phases"][phase] for c in clean_cards]), np.array([c["phases"][phase] for c in cards])
            results[f"{kind}|{level}"] = {
                "magnitude": magnitude, "score_clean": float(np.median(score(clean_distance))),
                "score_faulted": float(np.median(score(distance))), "paired_drop": float(np.median(score(clean_distance) - score(distance))),
                "auc": evaluate.auc(clean_distance, distance), "shots_lower": float(np.mean(distance > clean_distance)),
                "phase": phase, "phase_paired_drop": float(np.median(before - after)),
                "phase_auc": evaluate.auc(-before, -after)}
    return results


def spl_control(calibration):
    """The same 2D faults on unseen SPL players (leave-one-player-out, camera behind the shooter)."""
    splits = json.loads(datasets.SPLITS.read_text(encoding="utf-8"))
    spl = evaluate.load_spl()
    rows = []
    for fold in splits["folds"]:
        views, metadata = evaluate.training_data(fold["train"], spl, evaluate.SEED)
        b2 = baselines.PCAMahalanobis(live.FINAL_COMPONENTS).fit(views, metadata)
        references, queries = score_diagnosis.behind_camera_shots(fold["test"][0], spl)
        score = scorers(b2, references, calibration)[0]["spread"]
        clean = b2.score(queries, references)
        for kind, function in FAULTS.items():
            for level, magnitude in enumerate(sorted(m for m in faults.MAGNITUDES[kind] if m), start=1):
                distance = b2.score(np.array([function(q, magnitude)[0] for q in queries]), references)
                rows.append({"key": f"{kind}|{level}", "magnitude": magnitude, "score_clean": float(np.median(score(clean))),
                             "score_faulted": float(np.median(score(distance))),
                             "paired_drop": float(np.median(score(clean) - score(distance))), "auc": evaluate.auc(clean, distance)})
    frame = pd.DataFrame(rows)
    return {key: {column: float(group[column].mean()) for column in ("magnitude", "score_clean", "score_faulted", "paired_drop", "auc")}
            for key, group in frame.groupby("key")}


def evaluate_player(b2, x, group, calibration):
    windows, labelled = x[:ENROLLED], (group.source == "labelled").to_numpy()
    kept = enrol(b2, windows)
    references = windows[kept]
    later = x[ENROLLED:]
    later_rows = group.iloc[ENROLLED:]
    first_half = np.linspace(0, len(x) // 2 - 1, ENROLLED).round().astype(int)
    spaced = np.linspace(0, len(x) - 1, ENROLLED).round().astype(int)
    scores, stats = score_shots(b2, references, later, calibration)
    spots = group[["spot_x", "spot_y"]].to_numpy()
    distance = np.array([live.spot_distance(spots[i], spots[kept]) for i in range(ENROLLED, len(x))])
    same = distance <= SAME_SPOT
    result = {"labelled_shots": int(labelled.sum()), "references": int(len(references)), "dropped_outliers": int(ENROLLED - len(kept)),
              "normalisation": stats, "scores": scores, "same_spot": {"limit": SAME_SPOT, "share": float(same.mean())},
              "enrol_across_first_half": score_shots(b2, x[first_half], x[np.setdiff1d(np.arange(len(x) // 2, len(x)), first_half)], calibration)[0],
              "enrol_across_session_not_deployable": score_shots(b2, x[spaced], x[np.setdiff1d(np.arange(len(x)), spaced)], calibration)[0],
              "faults": fault_check(b2, references, later, calibration)}
    score = scorers(b2, references, calibration)[0]["spread"]
    distances = b2.score(later, references)
    for name, chosen in (("same_spot_scores", same), ("other_spot_scores", ~same)):
        result["same_spot"][name] = summary(score(distances[chosen])) if chosen.any() else None
    return result


def main():
    b2 = live.final_b2()
    calibration = live.load_score_calibration()
    diagnosis = json.loads(score_diagnosis.RESULTS_JSON.read_text(encoding="utf-8"))
    calibration["absolute_reference"] = diagnosis["spl"]["players"]
    sequences, table = score_diagnosis.own_shots(mined=True)
    labelled = table[table.source == "labelled"]
    results = {"shots": "own adaptation shots in session order; the reserved own test clips are not used",
               "enrolment": "first 10 usable shots, flagged outliers dropped", "spread_c": calibration["norms"]["spread"]["spread_c"],
               "spl_control": spl_control(calibration), "players": {}, "with_mined_shots": {}}
    for key, group in score_diagnosis.players(labelled).items():
        name = score_diagnosis.group_name(key)
        results["players"][name] = evaluate_player(b2, sequences[group.row.to_numpy()], group, calibration)
        row = results["players"][name]
        print(name, {k: round(v["median"]) for k, v in row["scores"].items()}, flush=True)
        everyone = table[(table.recording == key[0]) & (table.player == key[1])].reset_index(drop=True)
        first = np.flatnonzero(everyone.source == "labelled")[:ENROLLED]
        x = sequences[everyone.row.to_numpy()]
        rest = np.setdiff1d(np.arange(first[-1] + 1, len(everyone)), first)
        if (everyone.source.iloc[rest] == "mined").any():
            kept = first[enrol(b2, x[first])]
            results["with_mined_shots"][name] = {"mined_shots": int((everyone.source.iloc[rest] == "mined").sum()),
                                                 "scores": score_shots(b2, x[kept], x[rest], calibration)[0]}
    RESULTS_JSON.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"Saved {RESULTS_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
