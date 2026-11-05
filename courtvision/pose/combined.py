"""Task 10e: can a combination of models beat B2? Runs each part and collects the results.

- known-hand: what using the known shooting hand changed in the own windows, and B2's own-footage numbers before and
  after. Run after ``datasets --own-only``, ``unlabelled --sequences-only`` and ``app.pose.score_eval``.

Usage: python -m courtvision.pose.combined known-hand
"""
import argparse
import json

import numpy as np
import pandas as pd

from courtvision.pose import datasets, generalisation, live, score_diagnosis
from courtvision.pose.shot_index import ROOT

RESULTS_JSON = ROOT / "data/pose/combined_models.json"
SCORE_EVAL_BEFORE = ROOT / "outputs/pose/results/live_score_eval_wristrule.json"


def load_results():
    return json.loads(RESULTS_JSON.read_text(encoding="utf-8")) if RESULTS_JSON.is_file() else {}


def save_results(results):
    RESULTS_JSON.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8", newline="\n")


def rounded_fault_rows(players):
    """{player: {fault|level: paired score drop and AUC}} from a ``live_score_eval`` result."""
    return {name: {"later_shots": row["scores"]["spread"]["shots"], "median_score": row["scores"]["spread"]["median"],
                   "faults": {key: {"paired_drop": value["paired_drop"], "auc": value["auc"]}
                              for key, value in row["faults"].items()}}
            for name, row in players.items()}


def window_changes():
    """Per adaptation shot: the release frame under the wrist rule and with the known hand."""
    old, old_meta = datasets.load("own_2d_wristrule")
    new, new_meta = datasets.load("own_2d")
    _, table = score_diagnosis.own_shots()
    adaptation = set(table.shot_uid)
    old_frames = old_meta.set_index("shot_uid").release_frame
    new_frames = new_meta.set_index("shot_uid").release_frame
    shared = old_frames.index.intersection(new_frames.index)
    shift = (new_frames[shared] - old_frames[shared]).rename("frames")
    used = shift[shift.index.isin(adaptation)]
    moved = used[used != 0]
    players = old_meta.set_index("shot_uid").player_id
    return {"adaptation_shots": int(len(adaptation)), "shots_with_a_new_release": int(len(moved)),
            "shift_frames": {"median": float(moved.median()) if len(moved) else 0.0, "smallest": float(moved.min()) if len(moved) else 0.0,
                             "largest": float(moved.max()) if len(moved) else 0.0},
            "by_player": {str(k): int(v) for k, v in players[moved.index].value_counts().items()},
            "lost_shots": sorted(set(old_frames.index) - set(new_frames.index)),
            "gained_shots": sorted(set(new_frames.index) - set(old_frames.index)),
            "lost_adaptation_shots": sorted((set(old_frames.index) - set(new_frames.index)) & adaptation)}


def known_hand(log=print):
    groups = generalisation.own_groups()
    distances = generalisation.own_distances([live.final_b2()], groups)
    saved = json.loads(generalisation.RESULTS_JSON.read_text(encoding="utf-8"))["own_footage"]["mb-frozen:3d"]["b2"]
    before = json.loads(SCORE_EVAL_BEFORE.read_text(encoding="utf-8"))["players"]
    after = json.loads((ROOT / "data/pose/live_score_eval.json").read_text(encoding="utf-8"))["players"]
    report = generalisation.own_report(distances)
    result = {"windows": window_changes(),
              "b2_own_footage": {"before": {"mean_auc": saved["mean_auc"], "players": {k: {"r": v["r"], "mean_auc": v["mean_auc"]}
                                                                                       for k, v in saved["players"].items()}},
                                 "after": {"mean_auc": generalisation.mean_auc(distances),
                                           "players": {k: {"r": v["r"], "mean_auc": v["mean_auc"]} for k, v in report.items()},
                                           "later_shots": {name: int(len(later)) for name, _, later in groups}}},
              "score_eval": {"before": rounded_fault_rows(before), "after": rounded_fault_rows(after)}}
    results = load_results()
    results["known_hand"] = result
    save_results(results)
    log(json.dumps({key: result["windows"][key] for key in ("adaptation_shots", "shots_with_a_new_release", "shift_frames", "by_player",
                                                           "lost_adaptation_shots")}))
    log(pd.DataFrame({"before": {k: v["mean_auc"] for k, v in result["b2_own_footage"]["before"]["players"].items()},
                      "after": {k: v["mean_auc"] for k, v in result["b2_own_footage"]["after"]["players"].items()},
                      "r before": {k: v["r"] for k, v in result["b2_own_footage"]["before"]["players"].items()},
                      "r after": {k: v["r"] for k, v in result["b2_own_footage"]["after"]["players"].items()}}).round(3).to_string())
    log(f"mean AUC {result['b2_own_footage']['before']['mean_auc']:.4f} -> {result['b2_own_footage']['after']['mean_auc']:.4f}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["known-hand"])
    args = parser.parse_args()
    if args.command == "known-hand":
        known_hand()


if __name__ == "__main__":
    main()
