"""Post-freeze task A: the task 12 teacher (yolo11x-pose at 1920 px, one pass) as the "max" pose model for video files.

- ``extract``: keypoints of the labelled own adaptation shots from max, into outputs/pose/distill/own_keypoints/teacher-1920.
  Stored Accurate keypoints stay as they are. The reserved own test clips, the 6 Nov session and the online videos are never read.
- ``agreement``: may max feed the frozen scorers? The rule was fixed before the result (docs/pose_plan.md, "Post-freeze task A"):
  with the app's scoring path (``live.FormScorer``, the frozen fit and its mapping, PyTorch on the GPU), each own group enrols its first
  10 usable shots separately per pose model and scores every later shot. Max may feed the scorers only if the Spearman correlation
  between the scores from max and from stock Accurate, pooled over the later shots both made usable, is at least 0.9 for both V1 upper
  and V1 upper + A. Per-group values and the mean score difference are reported, but don't decide.

Results go in data/pose/max_model.json. Usage: python -m app.pose.max_eval extract | agreement
"""
import argparse
import json
import os

import numpy as np
from scipy.stats import spearmanr

from app.pose import distill_eval
from courtvision.pose import datasets, distill, extract, live, score_diagnosis
from courtvision.pose.shot_index import ROOT

RESULTS_JSON = ROOT / "data/pose/max_model.json"
NAME = "teacher-1920"                    # pose_eval.MODELS: yolo11x-pose at 1920 px, one pass
MIN_SPEARMAN = 0.9
EXTRACT_BATCH = 8                        # yolo11x at 1920 px: half the usual batch, as task 12's teacher used
SCORERS = {"v1-upper": ("V1 upper", "score_calibration_v1-upper.json"), "deep": ("V1 upper + A", "score_calibration_fusion.json")}


def load():
    return json.loads(RESULTS_JSON.read_text(encoding="utf-8")) if RESULTS_JSON.is_file() else {}


def save(results):
    temporary = RESULTS_JSON.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, RESULTS_JSON)


def update(key, value):
    results = load()
    results[key] = value
    save(results)


def run_extract():
    extract.BATCH = EXTRACT_BATCH
    distill_eval.extract_with(NAME)


def later_scores(windows, model, calibration):
    """{shot_uid: 0-100 score} of the shots after the first 10 usable ones, through the app's ``FormScorer``."""
    uids = list(windows)
    profile = live.FormScorer(np.array([windows[uid] for uid in uids[:live.ENROLMENT_SHOTS]]), model, calibration=calibration)
    return {uid: float(profile.score(windows[uid])["score"]) for uid in uids[live.ENROLMENT_SHOTS:]}


def compare(mine, accurate):
    """Spearman, mean difference (max minus Accurate) and mean absolute difference over the shots in both."""
    common = [uid for uid in mine if uid in accurate]
    a, b = np.array([mine[u] for u in common]), np.array([accurate[u] for u in common])
    return {"shots": len(common), "spearman": float(spearmanr(a, b).statistic) if len(common) >= 3 else None,
            "mean_difference": float(np.mean(a - b)) if common else None, "mean_absolute_difference": float(np.mean(np.abs(a - b))) if common else None}


def decide(pooled):
    """True if max may feed the scorers: pooled Spearman of at least MIN_SPEARMAN for every scorer."""
    return all(row["spearman"] is not None and row["spearman"] >= MIN_SPEARMAN for row in pooled.values())


def run_agreement():
    from app.pose import engine
    _, table = score_diagnosis.own_shots()
    index = distill_eval.adaptation_index().set_index("shot_uid", drop=False)
    groups = {score_diagnosis.group_name(key): index.loc[group.shot_uid] for key, group in score_diagnosis.players(table).items()}
    folders = {"max": distill_eval.keypoints_folder(NAME), "accurate": datasets.KEYPOINTS}
    windows = {source: {name: distill_eval.usable_windows(group, folder) for name, group in groups.items()} for source, folder in folders.items()}
    out = {"rule": f"max feeds the scorers only if the pooled Spearman is at least {MIN_SPEARMAN} for both scorers", "groups": {}, "pooled": {}}
    for choice in SCORERS:
        model, calibration = engine.frozen_scorer(choice, "cuda", "torch")
        pooled = {"max": {}, "accurate": {}}
        for name in groups:
            scores = {source: later_scores(windows[source][name], model, calibration) for source in folders}
            out["groups"].setdefault(name, {"usable_max": len(windows["max"][name]), "usable_accurate": len(windows["accurate"][name]), "of_shots": len(groups[name])})
            out["groups"][name][choice] = compare(scores["max"], scores["accurate"])
            for source in folders:
                pooled[source].update(scores[source])
        out["pooled"][choice] = compare(pooled["max"], pooled["accurate"])
        distill.log(f"max agreement {choice}: {out['pooled'][choice]}")
    out["max_feeds_scorers"] = decide(out["pooled"])
    update("agreement", out)
    distill.log(f"max feeds the scorers: {out['max_feeds_scorers']}")


STEPS = {"extract": run_extract, "agreement": run_agreement}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=list(STEPS))
    STEPS[parser.parse_args().command]()


if __name__ == "__main__":
    main()
