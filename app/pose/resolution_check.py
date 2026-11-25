"""Mac demo preparation: how much does stock Accurate's input size change V1 upper? A measurement, not a rule; nothing in the app changes.

- ``extract``: stock yolo11m-pose keypoints of the labelled old own adaptation shots at 960 and 640 px, and again at 1280 px as a check that
  the extraction path reproduces the stored keypoints (outputs/pose/distill/own_keypoints/stock-m-<size>). The stored 1280 px keypoints,
  the validated ones, stay as they are. Never the 6 Nov session, the online videos, the TrackID3x3 test or the reserved own clips.
- ``measure``: per size against the stored 1280 px keypoints, on the shots both sizes made usable:
  - 0-100 scores of the later shots with the app's path (``live.FormScorer``, the frozen V1 upper and its mapping), one profile per group
    from the same enrolment shots (the 1280 px chain's first 10 usable, minus B2's outliers, as in the own-footage arm-fault test);
  - the mean absolute score difference and the Spearman correlation with 1280 px, pooled over the groups;
  - the arm-fault AUC on the injected faults (2D elbow flare and short follow-through, 4 sizes), on the raw V1 upper distance, with a
    paired bootstrap CI of the difference from 1280 px (later shots resampled within groups, seed 0).
- ``parity``: the demo check's data (tools/demo_pose_check.py, for CUDA, MPS and CPU machines): 20 later shot windows of one old own group and its enrolment windows
  (keypoints only) in data/pose/demo_parity_windows.npz, and their V1 upper scores here on CUDA (PyTorch, bf16, as the final tests ran) and
  on the CPU (fp32) in data/pose/demo_parity_reference.json.

Results go in data/pose/resolution_check.json. Usage: python -m app.pose.resolution_check extract | measure | parity
"""
import argparse
import json
import os
import platform

import numpy as np
from scipy.stats import spearmanr

from app.pose import distill_eval, engine
from courtvision.pose import datasets, evaluate, frozen, generalisation, live, pose_eval, score_diagnosis, shot_detect
from courtvision.pose.shot_index import ROOT

RESULTS_JSON = ROOT / "data/pose/resolution_check.json"
PARITY_NPZ = ROOT / "data/pose/demo_parity_windows.npz"
PARITY_JSON = ROOT / "data/pose/demo_parity_reference.json"
VALIDATED = 1280
SIZES = (1280, 960, 640)                       # 1280 again: the extraction path against the stored keypoints
NAMES = {size: f"stock-m-{size}" for size in SIZES}
PARITY_GROUP, PARITY_SHOTS = "02 red", 20
N_BOOTSTRAP = 1000
for _size, _name in NAMES.items():
    pose_eval.add_model(_name, "yolo11m-pose", _size)


def log(message):
    print(message, flush=True)


def update(path, key, value):
    results = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    results[key] = value
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def run_extract():
    for size in SIZES:
        log(f"extracting stock Accurate at {size} px")
        distill_eval.extract_with(NAMES[size])


# ---------------------------------------------------------------- measure

def labelled_uids():
    splits = json.loads(score_diagnosis.SPLITS_OWN.read_text(encoding="utf-8"))
    index = shot_detect.load_shot_index()
    return index.shot_uid[index.shot_uid.isin(splits["adaptation"]["labelled"])].tolist()


def windows_at(folder, uids):
    """{shot_uid: normalised window or None}, each shot's release found from these keypoints."""
    index = shot_detect.load_shot_index().set_index("shot_uid", drop=False)
    return {uid: datasets.own_sequence(index.loc[uid], keypoints_dir=folder)[0] for uid in uids}


def plan_groups():
    """[(group, enrolment uids, later uids)] from the validated 1280 px chain, as ``generalisation.own_groups``."""
    sequences, table = score_diagnosis.own_shots()
    b2, plan = live.final_b2(), []
    for key, group in score_diagnosis.players(table).items():
        x = sequences[group.row.to_numpy()]
        kept = np.setdiff1d(np.arange(score_diagnosis.ENROLLED), live.flag_outliers(b2, x[:score_diagnosis.ENROLLED])["flagged"])
        uids = group.shot_uid.tolist()
        plan.append((score_diagnosis.group_name(key), [uids[i] for i in kept], uids[score_diagnosis.ENROLLED:]))
    return plan


def common(plan, usable):
    return [(name, [u for u in enrolment if u in usable], [u for u in later if u in usable]) for name, enrolment, later in plan]


def scores(plan, windows, model, calibration):
    """{shot_uid: 0-100 score} of the later shots, one profile per group from its enrolment shots (the app's ``FormScorer``)."""
    out = {}
    for _, enrolment, later in plan:
        profile = live.FormScorer(np.array([windows[u] for u in enrolment]), model, calibration=calibration)
        out.update({u: float(profile.score(windows[u])["score"]) for u in later})
    return out


def as_groups(plan, windows):
    return [(name, np.array([windows[u] for u in enrolment]), np.array([windows[u] for u in later])) for name, enrolment, later in plan]


def paired_auc(reference, other, n_bootstrap=N_BOOTSTRAP, seed=evaluate.SEED):
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(n_bootstrap):
        picks = {name: rng.integers(0, group["clean"].shape[1], group["clean"].shape[1]) for name, group in reference.items()}
        differences.append(generalisation.mean_auc(other, picks) - generalisation.mean_auc(reference, picks))
    return {"auc": generalisation.mean_auc(other), "auc_1280": generalisation.mean_auc(reference),
            "difference": generalisation.mean_auc(other) - generalisation.mean_auc(reference), "ci": np.percentile(differences, [2.5, 97.5]).tolist()}


def run_measure():
    uids = labelled_uids()
    stored = windows_at(datasets.KEYPOINTS, uids)
    plan = plan_groups()
    scorer = frozen.saved_fit("V1 upper", "cuda")
    model, calibration = engine.frozen_scorer("v1-upper", "cuda", "torch")
    usable_1280 = {u for u, w in stored.items() if w is not None}
    out = {"note": "A measurement, not a rule. Old own adaptation shots only; stock yolo11m-pose; V1 upper frozen fit and mapping, PyTorch on CUDA.",
           "labelled_shots": len(uids), "usable_stored_1280": len(usable_1280), "sizes": {}}
    for size in SIZES:
        folder = distill_eval.keypoints_folder(NAMES[size])
        windows = windows_at(folder, uids)
        usable = {u for u, w in windows.items() if w is not None}
        both = common(plan, usable & usable_1280)
        a, b = scores(both, stored, model, calibration), scores(both, windows, model, calibration)
        shots = sorted(a)
        x, y = np.array([a[u] for u in shots]), np.array([b[u] for u in shots])
        reference = generalisation.own_distances([scorer], as_groups(both, stored))
        mine = generalisation.own_distances([scorer], as_groups(both, windows))
        row = {"extracted_again" if size == VALIDATED else "imgsz": size, "usable": len(usable), "usable_with_1280": len(usable & usable_1280),
               "groups": {name: {"enrolment": len(e), "later": len(l)} for name, e, l in both}, "later_shots": len(shots),
               "mean_absolute_score_difference": float(np.mean(np.abs(y - x))), "mean_score_difference": float(np.mean(y - x)),
               "max_absolute_score_difference": float(np.max(np.abs(y - x))), "spearman": float(spearmanr(x, y).statistic),
               "arm_fault": paired_auc(reference, mine)}
        if size == VALIDATED:
            same = [u for u in usable & usable_1280]
            row["window_max_difference_from_stored"] = float(max(np.nanmax(np.abs(windows[u] - stored[u])) for u in same))
        out["sizes"][str(size)] = row
        log(f"{size} px: usable {len(usable)}/{len(uids)}, later shots {len(shots)}, mean |score difference| {row['mean_absolute_score_difference']:.2f}, "
            f"Spearman {row['spearman']:.3f}, arm-fault AUC {row['arm_fault']['auc']:.3f} (1280: {row['arm_fault']['auc_1280']:.3f}, "
            f"CI of the difference {np.round(row['arm_fault']['ci'], 3).tolist()})")
    out["stored_1280_arm_fault_auc_all_usable"] = generalisation.mean_auc(generalisation.own_distances([scorer], as_groups(plan, stored)))
    temporary = RESULTS_JSON.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, RESULTS_JSON)


# ---------------------------------------------------------------- parity data for the demo check

def run_parity():
    import torch
    uids = labelled_uids()
    stored = windows_at(datasets.KEYPOINTS, uids)
    name, enrolment, later = next(row for row in plan_groups() if row[0] == PARITY_GROUP)
    later = [u for u in later if stored[u] is not None][:PARITY_SHOTS]
    references, queries = np.array([stored[u] for u in enrolment], np.float32), np.array([stored[u] for u in later], np.float32)
    np.savez_compressed(PARITY_NPZ, references=references, queries=queries, reference_uids=np.array(enrolment), query_uids=np.array(later))
    references, queries = np.load(PARITY_NPZ)["references"], np.load(PARITY_NPZ)["queries"]        # score exactly what is committed
    reference = {"group": name, "scorer": "v1-upper (frozen fit V1 upper, data/pose/score_calibration_v1-upper.json)",
                 "rule": "the demo check: PASS if every score is within 1 point of the CUDA reference",
                 "made_on": {"system": platform.platform(), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}, "scores": {}}
    for device in ("cuda", "cpu"):
        model, calibration = engine.frozen_scorer("v1-upper", device, "torch")
        profile = live.FormScorer(references, model, calibration=calibration)
        cards = [profile.score(window) for window in queries]
        reference["scores"][device] = {"precision": "bf16 autocast (MotionBERT)" if device == "cuda" else "fp32",
                                       "score": [float(c["score"]) for c in cards], "distance": [float(c["distance"]) for c in cards]}
    gap = np.abs(np.array(reference["scores"]["cuda"]["score"]) - np.array(reference["scores"]["cpu"]["score"]))
    reference["cpu_vs_cuda_max_score_difference"] = float(gap.max())
    temporary = PARITY_JSON.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(reference, indent=1) + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, PARITY_JSON)
    log(f"parity: {len(queries)} shots, {len(references)} references, {PARITY_NPZ.stat().st_size / 1e3:.0f} kB; CPU vs CUDA max {gap.max():.2f} points")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["extract", "measure", "parity"])
    {"extract": run_extract, "measure": run_measure, "parity": run_parity}[parser.parse_args().command]()


if __name__ == "__main__":
    main()
