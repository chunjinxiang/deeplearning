"""Post-M3 task: does M3 improve V1 upper's arm-fault detection? Pre-registered in docs/pose_plan.md ("Post-M3 task: M3 in the V1 upper
chain") before any result. Development data, not an independent test; nothing in the app changes.

The earlier own-footage arm-fault test (tasks 10g and 10h), run twice on the same shots: once on stock Accurate's keypoints and once on M3's
(1280 px, extracted for task 12c's agreement check), each with the frozen V1 upper and the raw distance. The groups, the enrolment shots
(the first 10 usable, minus B2's outliers) and the later shots are fixed from the stock chain, and both chains keep only the shots both pose
models made usable. Each chain finds the release and window from its own poses. "M3 helps" only if the paired bootstrap CI of
M3 minus stock is above 0. The frozen A is reported on both chains as a reference.

Only the labelled old own adaptation shots are read: never the 6 Nov session, the online videos, the TrackID3x3 test or the reserved clips.

Usage: python -m courtvision.pose.m3_chain run
"""
import argparse
import json
import os

import numpy as np

from courtvision.pose import datasets, distill, evaluate, frozen, generalisation, live, score_diagnosis, shot_detect, upper_eval
from courtvision.pose.shot_index import ROOT, digest

RESULTS_JSON = ROOT / "data/pose/m3_chain.json"
M3_KEYPOINTS = distill.OUT / "own_keypoints" / "m3-1280"
M3_SHA256 = "0e2023b92c579165dae99732629719eeb3f6797492dca9c74ded7fc6420c0155"
SCORERS = {"v1_upper": "V1 upper", "a": "A"}
RECORDED = {"v1_upper": 0.5828148367302214, "a": 0.6117147381108919}      # data/pose/deep_last.json, own footage, 6 Nov fits
N_BOOTSTRAP = upper_eval.OWN_BOOTSTRAP


def log(message):
    print(message, flush=True)


def m3_windows(uids):
    """{shot_uid: M3's normalised window, or None if M3 made the shot unusable}."""
    index = shot_detect.load_shot_index().set_index("shot_uid", drop=False)
    return {uid: datasets.own_sequence(index.loc[uid], keypoints_dir=M3_KEYPOINTS)[0] for uid in uids}


def plan_groups(sequences, table, b2):
    """[(name, enrolment uids, later uids)] as ``generalisation.own_groups``, from the stock chain."""
    plan = []
    for key, group in score_diagnosis.players(table).items():
        x = sequences[group.row.to_numpy()]
        kept = np.setdiff1d(np.arange(score_diagnosis.ENROLLED), live.flag_outliers(b2, x[:score_diagnosis.ENROLLED])["flagged"])
        uids = group.shot_uid.tolist()
        plan.append((score_diagnosis.group_name(key), [uids[i] for i in kept], uids[score_diagnosis.ENROLLED:]))
    return plan


def common(plan, usable):
    """The plan with only the shots in ``usable``, and what was dropped per group."""
    kept, dropped = [], {}
    for name, enrolment, later in plan:
        kept.append((name, [u for u in enrolment if u in usable], [u for u in later if u in usable]))
        dropped[name] = {"enrolment": [u for u in enrolment if u not in usable], "later": [u for u in later if u not in usable]}
    return kept, dropped


def as_groups(plan, windows):
    """``generalisation.own_distances`` input: [(name, enrolment windows, later windows)]."""
    return [(name, np.array([windows[u] for u in enrolment]), np.array([windows[u] for u in later])) for name, enrolment, later in plan]


def paired(stock, m3, n_bootstrap=N_BOOTSTRAP, seed=evaluate.SEED):
    """AUCs and the bootstrap CI of M3 minus stock: later shots resampled within groups, the same picks for both chains."""
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(n_bootstrap):
        picks = {name: rng.integers(0, group["clean"].shape[1], group["clean"].shape[1]) for name, group in stock.items()}
        differences.append(generalisation.mean_auc(m3, picks) - generalisation.mean_auc(stock, picks))
    a, b = generalisation.mean_auc(stock), generalisation.mean_auc(m3)
    return {"stock_auc": a, "m3_auc": b, "difference": b - a, "ci": np.percentile(differences, [2.5, 97.5]).tolist()}


def breakdown(stock, m3):
    """AUC per group and per fault, both chains (reported, not deciding)."""
    per_group = {name: {"stock": generalisation.mean_auc({name: stock[name]}), "m3": generalisation.mean_auc({name: m3[name]})} for name in stock}
    per_fault = {fault: {"stock": generalisation.mean_auc(upper_eval.of_fault(stock, fault)), "m3": generalisation.mean_auc(upper_eval.of_fault(m3, fault))}
                 for fault in generalisation.OWN_FAULTS}
    return {"per_group": per_group, "per_fault": per_fault}


def helps(ci):
    return bool(ci[0] > 0)


def run():
    if digest(ROOT / ".cache/models/generality-m3-960.pt") != M3_SHA256:
        raise ValueError("generality-m3-960.pt isn't M3")
    sequences, table = score_diagnosis.own_shots()
    labelled = distill_index_uids()
    files = {p.stem for p in M3_KEYPOINTS.glob("*.npz")}
    if not set(labelled) <= files:
        raise ValueError(f"M3's keypoints miss {len(set(labelled) - files)} labelled shots")
    m3 = m3_windows(labelled)
    stock = {uid: sequences[row] for uid, row in zip(table.shot_uid, table.row)}
    usable_m3 = {uid for uid, window in m3.items() if window is not None}
    both = set(stock) & usable_m3
    plan = plan_groups(sequences, table, live.final_b2())
    plan_both, dropped = common(plan, both)
    rebuilt = rebuild_difference(stock)
    out = {"rule": "docs/pose_plan.md, Post-M3 task: M3 in the V1 upper chain. M3 helps only if the 95% CI of M3 minus stock is above 0",
           "note": "Development data (old own adaptation shots), not an independent test. Raw distances, no 0-100 mapping.",
           "m3_keypoints": {"folder": M3_KEYPOINTS.relative_to(ROOT).as_posix(), "weights_sha256": M3_SHA256},
           "shots": {"labelled": len(labelled), "usable_stock": len(stock), "usable_m3": len(usable_m3), "usable_both": len(both),
                     "groups": {name: {"enrolment": len(e), "later": len(l), "dropped": dropped[name]} for name, e, l in plan_both}},
           "check_stock_windows_rebuilt_max_difference": rebuilt}
    stock_groups, m3_groups = as_groups(plan_both, stock), as_groups(plan_both, m3)
    full_groups = as_groups(plan, stock)
    for key, name in SCORERS.items():
        scorer = frozen.saved_fit(name, "cuda")
        a, b = (generalisation.own_distances([scorer], groups) for groups in (stock_groups, m3_groups))
        out[key] = {**paired(a, b), **breakdown(a, b),
                    "stock_all_usable_shots": generalisation.mean_auc(generalisation.own_distances([scorer], full_groups)), "recorded_6_nov": RECORDED[key]}
        log(f"{name}: stock {out[key]['stock_auc']:.4f}, M3 {out[key]['m3_auc']:.4f}, difference {out[key]['difference']:+.4f}, "
            f"CI {np.round(out[key]['ci'], 4).tolist()}; stock on all usable shots {out[key]['stock_all_usable_shots']:.4f} (recorded {RECORDED[key]:.4f})")
    out["m3_helps"] = helps(out["v1_upper"]["ci"])
    temporary = RESULTS_JSON.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, RESULTS_JSON)
    log(f"M3 helps V1 upper: {out['m3_helps']}")


def rebuild_difference(stock):
    """Check: the stored stock windows against ``datasets.own_sequence`` on stock keypoints, the path M3's windows take."""
    index = shot_detect.load_shot_index().set_index("shot_uid", drop=False)
    worst = 0.0
    for uid, window in stock.items():
        again = datasets.own_sequence(index.loc[uid])[0]
        if again is None or again.shape != window.shape or not np.array_equal(np.isnan(again), np.isnan(window)):
            return float("inf")
        worst = max(worst, float(np.nanmax(np.abs(again - window))))
    return worst


def distill_index_uids():
    """The labelled old own adaptation shots, as task 12c's extraction read them."""
    splits = json.loads(score_diagnosis.SPLITS_OWN.read_text(encoding="utf-8"))
    index = shot_detect.load_shot_index()
    return index.shot_uid[index.shot_uid.isin(splits["adaptation"]["labelled"])].tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run"])
    parser.parse_args()
    run()


if __name__ == "__main__":
    main()
