"""Task 12b, the evaluation, on no locked data. Pre-registered in docs/pose_plan.md. Results go in data/pose/generality_results.json after every step,
and a re-run skips what is done.

- coco: keypoint AP on COCO val2017, by Ultralytics' COCO-style pose metric (pycocotools isn't installed here).
- coco-keypoints: the same, counting only the people who have keypoints, as COCO's own evaluation does. A sensitivity row, not the rule's number.
- trackid: PCK at 0.1 per subset on the TrackID3x3 test videos, with found rates.
- scenes: agreement with the teacher on the validation videos and games.
- jitter: as in task 12, on still players.
- replay (app/pose/generality_replay.py): click and automatic recall on the 1080p clip.
- decide: the rule (task 12b's for L2 and M2; task 12c's for M3, saved apart as ``decision_m3``).

Task 12c adds M3 (``m3-1280``, ``m3-960``). Earlier entries are kept as they are: TrackID rows and pairs are merged, and jitter is
recomputed from the cached detections, which gives the earlier models' numbers again.

Usage: python -m courtvision.pose.generality_eval coco | coco-keypoints | trackid | scenes | jitter | decide [--models name ...]
"""
import argparse
import contextlib
import json
import os

import numpy as np

from courtvision.pose import distill, generality, generality_train, pose_eval
from courtvision.pose.shot_index import ROOT

RESULTS_JSON = ROOT / "data/pose/generality_results.json"
REPLAY_JSON = ROOT / "data/pose/live_replay_12b.json"
LITE, ACCURATE = "own+trackid-960", "stock-m-1280"
L2, M2, M3 = "l2-960", "m2-1280", "m3-1280"
ADDED = {"l2-960": ("generality-l2-960", 960), "l2-640": ("generality-l2-960", 640), "m2-1280": ("generality-m2-960", 1280), "m2-960": ("generality-m2-960", 960),
         "stock-m-960": ("yolo11m-pose", 960), "m3-1280": ("generality-m3-960", 1280), "m3-960": ("generality-m3-960", 960)}
COCO_MODELS = ("stock-n-960", "stock-n-640", LITE, "own+trackid-at-640", L2, "l2-640", ACCURATE, "stock-m-960", M2, "m2-960", M3, "m3-960")
TRACKID_MODELS = (L2, "l2-640", M2, "m2-960", "stock-m-960", M3, "m3-960")
SCENE_MODELS = ("stock-n-960", LITE, L2, ACCURATE, M2, M3)
JITTER_MODELS = (ACCURATE, "stock-n-960", LITE, L2, M2, M3)
SCENES = ("own", "indoor", "outdoor", "basketball51")
MAX_AP_LOSS, MIN_FPS = 0.03, 25.0
for added, row in ADDED.items():
    pose_eval.add_model(added, *row)


def log(message):
    generality.log(message)


def load():
    return json.loads(RESULTS_JSON.read_text(encoding="utf-8")) if RESULTS_JSON.is_file() else {}


def save(results):
    temporary = RESULTS_JSON.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, RESULTS_JSON)


def available(names):
    """The models whose weights exist: M2 may not have been trained."""
    return [name for name in names if pose_eval.MODELS[name][0] in pose_eval.extract.MODELS or (ROOT / ".cache/models" / f"{pose_eval.MODELS[name][0]}.pt").is_file()]


def validate(name, data):
    """AP of one model on one data file. Ultralytics reports mAP 0.5:0.95 with COCO's OKS for pose."""
    weights, imgsz = pose_eval.MODELS[name]
    metrics = pose_eval.load_detector(weights).val(data=str(generality.OUT / f"{data}.yaml"), imgsz=imgsz, batch=8 if imgsz > 960 else 16, device=0, plots=False, verbose=False, workers=4)
    return {"pose_ap": float(metrics.pose.map), "pose_ap50": float(metrics.pose.map50), "box_ap": float(metrics.box.map), "imgsz": imgsz}


def run_coco(names=None, section="coco", data="val_coco"):
    for name in available(names or COCO_MODELS):
        if name not in load().get(section, {}):
            value = validate(name, data)
            results = load()
            results.setdefault(section, {})[name] = value
            save(results)
            log(f"{section} {name}: {value}")


def run_coco_keypoints(names=None):
    run_coco(names, "coco_keypoints_only", "val_coco_keypoints")


def run_scenes(names=None):
    for name in available(names or SCENE_MODELS):
        for scene in SCENES:
            if scene not in load().get("scenes", {}).get(name, {}):
                value = validate(name, f"val_{scene}")
                results = load()
                results.setdefault("scenes", {}).setdefault(name, {})[scene] = value
                save(results)
                log(f"{name} on {scene}: {value}")


def subsets(name):
    """{"indoor", "outdoor", "drone": per-image arrays}."""
    return {**pose_eval.load_subsets(name), **pose_eval.load_subsets(name, pose_eval.extra_videos())}


def subset_row(part):
    return {"images": len(part["oks"]), "pck_0.1": float(part["pck_0.1"].mean()), "pck_0.1_ci_blocks": pose_eval.bootstrap_mean(part["pck_0.1"], part["blocks"]), "found": float(part["found"].mean()),
            "found_ci_blocks": pose_eval.bootstrap_mean(part["found"], part["blocks"]), "detections_per_frame": float(part["detections"].mean())}


def difference(mine, other, key):
    """The paired difference over images, with a CI over 2-second blocks, as frames of one moment aren't independent."""
    values = mine[key] - other[key]
    return {"difference": float(values.mean()), "ci_blocks": pose_eval.bootstrap_mean(values, mine["blocks"])}


def run_trackid(names=None):
    chosen = available(names or TRACKID_MODELS)
    for name in chosen:
        pose_eval.run_model(name, log)
    results = load()
    table = {name: {source: subset_row(part) for source, part in subsets(name).items()} for name in ("stock-n-960", LITE, ACCURATE, *chosen)}
    results.setdefault("trackid", {}).update(table)
    pairs = {f"{L2} vs {LITE}": (L2, LITE), f"{M2} vs {ACCURATE}": (M2, ACCURATE), f"{M3} vs {ACCURATE}": (M3, ACCURATE)}
    for label, (mine, other) in pairs.items():
        if mine in chosen:
            a, b = subsets(mine), subsets(other)
            results.setdefault("trackid_paired", {})[label] = {source: {key: difference(a[source], b[source], key) for key in ("pck_0.1", "found")} for source in a}
    save(results)
    log(json.dumps({name: {source: [round(row["pck_0.1"], 3), round(row["found"], 3)] for source, row in rows.items()} for name, rows in table.items()}))


@contextlib.contextmanager
def results_here():
    """``pose_eval`` writes to task 12's results file. Task 12's record stays as it is."""
    original, distill.RESULTS_JSON = distill.RESULTS_JSON, RESULTS_JSON
    try:
        yield
    finally:
        distill.RESULTS_JSON = original


def run_jitter(names=None):
    with results_here():
        pose_eval.jitter(tuple(available(names or JITTER_MODELS)))


def lite_rule(coco, stock_coco, outdoor, drone_pck, drone_found, recall, lite_recall, fps):
    """L2 replaces the task 12 Lite if all of these hold."""
    checks = {"coco_ap": coco, "stock_coco_ap": stock_coco, "coco_passes": bool(coco >= stock_coco - MAX_AP_LOSS),
              "outdoor_difference": outdoor["difference"], "outdoor_ci": outdoor["ci_blocks"], "outdoor_passes": bool(outdoor["ci_blocks"][1] >= 0),
              "drone_pck_difference": drone_pck["difference"], "drone_pck_ci": drone_pck["ci_blocks"], "drone_found_difference": drone_found["difference"], "drone_found_ci": drone_found["ci_blocks"],
              "drone_passes": bool(drone_pck["ci_blocks"][0] > 0 and drone_found["ci_blocks"][0] > 0),
              "click_recall": recall, "lite_click_recall": lite_recall, "fps": fps, "replay_passes": bool(recall >= lite_recall and fps >= MIN_FPS)}
    checks["qualifies"] = all(checks[key] for key in ("coco_passes", "outdoor_passes", "drone_passes", "replay_passes"))
    return checks


def accurate_rule(coco, stock_coco, outdoor):
    """M2 (or M3, task 12c) is offered as "Accurate (fine-tuned)" if both of these hold."""
    checks = {"coco_ap": coco, "stock_coco_ap": stock_coco, "coco_passes": bool(coco >= stock_coco - MAX_AP_LOSS),
              "outdoor_difference": outdoor["difference"], "outdoor_ci": outdoor["ci_blocks"], "outdoor_passes": bool(outdoor["ci_blocks"][0] > 0)}
    checks["qualifies"] = checks["coco_passes"] and checks["outdoor_passes"]
    return checks


def replay_row(replay, label):
    """Median click recall and FPS at the rule's size, over the repeats."""
    runs = [row for row in replay.values() if row["label"] == label and row["mode"] == "click"]
    return float(np.median([row["matched"] for row in runs])), float(np.median([row["processed_fps"] for row in runs]))


def decide():
    results = load()
    replay = json.loads(REPLAY_JSON.read_text(encoding="utf-8"))
    coco, paired = results["coco"], results["trackid_paired"]
    decision = {"rule": "docs/pose_plan.md, Task 12b: pre-registration"}
    if L2 in coco:
        row = paired[f"{L2} vs {LITE}"]
        recall, fps = replay_row(replay, L2)
        decision["l2"] = lite_rule(coco[L2]["pose_ap"], coco["stock-n-960"]["pose_ap"], row["outdoor"]["pck_0.1"], row["drone"]["pck_0.1"], row["drone"]["found"], recall, replay_row(replay, LITE)[0], fps)
    if M2 in coco:
        decision["m2"] = accurate_rule(coco[M2]["pose_ap"], coco[ACCURATE]["pose_ap"], paired[f"{M2} vs {ACCURATE}"]["outdoor"]["pck_0.1"])
    results["decision"] = decision
    if M3 in coco:
        results["decision_m3"] = {"rule": "docs/pose_plan.md, Task 12c: pre-registration, M3 (M2's rule, unchanged)",
                                  "m3": accurate_rule(coco[M3]["pose_ap"], coco[ACCURATE]["pose_ap"], paired[f"{M3} vs {ACCURATE}"]["outdoor"]["pck_0.1"])}
    save(results)
    log(json.dumps({key: results[key] for key in ("decision", "decision_m3") if key in results}, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["coco", "coco-keypoints", "trackid", "scenes", "jitter", "decide"])
    parser.add_argument("--models", nargs="+", default=None)
    args = parser.parse_args()
    if args.command == "decide":
        decide()
    else:
        {"coco": run_coco, "coco-keypoints": run_coco_keypoints, "trackid": run_trackid, "scenes": run_scenes, "jitter": run_jitter}[args.command](args.models)


if __name__ == "__main__":
    main()
