"""Task 12: the distilled Lite model on our own footage, through the live app and the score.

- ``replay``: the 21-shot clip through the engine at 1080p, the demo setting, with stock Lite re-run beside each student
  so machine load affects both. Task 11b measured the same clip at 4K, so its numbers are not a like-for-like baseline.
  The clip is IMG_3110 0-180 s, a validation block, so no student trained on it. Which frames get dropped varies between
  runs, so the runs the rule depends on are repeated. Results go to data/pose/live_replay_12.json; the task 11b files
  stay as they are.
- ``agreement``: does a student keep the B2 score? The ``score_eval`` protocol, first 10 usable shots enrolled and later
  shots scored, with all keypoints from one model, against Accurate's. Reported per player and recording, and for the shots
  in the validation blocks, because the other shots' frames were in training.

- ``decide``: the rule of task 12, applied to the saved results.

Usage: python -m app.pose.distill_eval clip | replay [--only name ...] | agreement [--models ...] | decide
"""
import argparse
import json
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

from app.pose import replay as replay_test
from app.pose import score_eval
from courtvision.pose import datasets, distill, extract, live, pose_eval, score_diagnosis, shot_detect
from courtvision.pose.shot_index import ROOT

CLIP = replay_test.CLIP
CLIP_1080 = distill.OUT / "replay_clips" / "practice_session_02_first_180s_1080p.mp4"
RESULTS_JSON = ROOT / "data/pose/live_replay_12.json"
HELD_OUT_CLIPS = (CLIP, replay_test.TWO_PLAYER_CLIP)
STUDENTS = {"stock": None, "own": "distill-own-960", "own+trackid": "distill-own-trackid-960"}
RULE_REPEATS = 3
RULE_IMGSZ, RULE_CLIP, MIN_FPS = 960, "1080p", 25.0     # the deciding comparison: the demo setting


def make_clip():
    """A 1080p copy of the replay clip, with the same frames as the labels."""
    CLIP_1080.parent.mkdir(parents=True, exist_ok=True)
    source = ROOT / replay_test.labelled_shots(CLIP).video_path.iloc[0]
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(source), "-vf", "scale=-2:1080",
                    "-c:v", "libx264", "-crf", "20", "-preset", "fast", "-an", str(CLIP_1080)], check=True)
    frames = [int(cv2.VideoCapture(str(path)).get(cv2.CAP_PROP_FRAME_COUNT)) for path in (source, CLIP_1080)]
    assert frames[0] == frames[1], f"frame counts differ: {frames}"
    distill.log(f"1080p clip: {frames[1]} frames")


def weights_of(label):
    name = STUDENTS.get(label)
    return None if name is None else ROOT / ".cache/models" / f"{name}.pt"


def planned_runs(extra_students=()):
    """(key, label, model, input size, mode, clip size, repeat), all on the 1080p clip. The rule uses click at 960 px."""
    runs = []
    for label in (*STUDENTS, *extra_students):
        sizes = (640,) if label.endswith("-640") else (960, 640)
        for size in sizes:
            for mode in ("click", "auto"):
                repeats = RULE_REPEATS if (size, mode) == (960, "click") else 1
                detector = "lite-stock" if label == "stock" else "lite"
                runs += [(f"{label}-{size}-1080p-{mode}-{n}", label, detector, size, mode, "1080p", n) for n in range(repeats)]
    runs += [(f"accurate-1280-1080p-{mode}-0", "accurate", "accurate", 1280, mode, "1080p", 0) for mode in ("click", "auto")]
    return runs


def run_replay(only=None, extra_students=()):
    for label in extra_students:
        STUDENTS[label] = f"distill-{label.split('-')[0].replace('+', '-')}-640" if label.endswith("-640") else label
    results = json.loads(RESULTS_JSON.read_text(encoding="utf-8")) if RESULTS_JSON.is_file() else {}
    for key, label, model, size, mode, clip, repeat in planned_runs(extra_students):
        if key in results or (only and not any(part in key for part in only)):
            continue
        result, _ = replay_test.replay(key, model, size, mode, CLIP, log=lambda m: distill.log(m[:170]),
                                       weights=weights_of(label) if model == "lite" else None, video_file=CLIP_1080)
        results[key] = {**result, "label": label, "clip_size": clip, "repeat": repeat}
        RESULTS_JSON.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8", newline="\n")


# ---------------------------------------------------------------- B2 score agreement

def keypoints_folder(name):
    return distill.OUT / "own_keypoints" / name.replace("+", "_")


def adaptation_index():
    splits = json.loads(score_diagnosis.SPLITS_OWN.read_text(encoding="utf-8"))
    index = shot_detect.load_shot_index()
    return index[index.shot_uid.isin(splits["adaptation"]["labelled"])].reset_index(drop=True)


def extract_with(name):
    """Keypoints of the labelled adaptation shots from one model; stored Accurate keypoints stay as they are."""
    weights, imgsz = pose_eval.MODELS[name]
    folder = keypoints_folder(name)
    extract.extract_shots(adaptation_index(), folder, folder / "quality.csv", weights, model=pose_eval.load_detector(weights), imgsz=imgsz)


def usable_windows(group, folder):
    """{shot_uid: window} of a group's shots from one keypoint folder, in session order."""
    windows = {}
    for shot in group.itertuples():
        sequence, _ = datasets.own_sequence(shot, keypoints_dir=folder)
        if sequence is not None:
            windows[shot.shot_uid] = sequence
    return windows


def later_scores(b2, windows, calibration):
    """{shot_uid: score} for the shots after the first 10 usable ones, as ``score_eval`` enrols them."""
    uids = list(windows)
    x = np.array([windows[uid] for uid in uids])
    kept = score_eval.enrol(b2, x[:live.ENROLMENT_SHOTS])
    references = x[:live.ENROLMENT_SHOTS][kept]
    scored = score_eval.scorers(b2, references, calibration)[0]["spread"](b2.score(x[live.ENROLMENT_SHOTS:], references))
    return dict(zip(uids[live.ENROLMENT_SHOTS:], map(float, scored)))


def rank_agreement(a, b):
    common = [uid for uid in a if uid in b]
    if len(common) < 3:
        return {"shots": len(common), "spearman": None}
    return {"shots": len(common), "spearman": float(spearmanr([a[u] for u in common], [b[u] for u in common]).statistic),
            "median_absolute_difference": float(np.median([abs(a[u] - b[u]) for u in common]))}


def agreement(names):
    b2 = live.final_b2()
    calibration = live.load_score_calibration()
    calibration["absolute_reference"] = json.loads(score_diagnosis.RESULTS_JSON.read_text(encoding="utf-8"))["spl"]["players"]
    _, table = score_diagnosis.own_shots()
    index = adaptation_index().set_index("shot_uid", drop=False)
    groups = {score_diagnosis.group_name(key): index.loc[group.shot_uid] for key, group in score_diagnosis.players(table).items()}
    results = {"method": "first 10 usable shots enrolled, flagged outliers dropped, later shots scored; all keypoints of a "
                         "row from that model; Spearman against Accurate on the shots usable by both", "models": {}}
    accurate = {}
    for group_name, group in groups.items():
        accurate[group_name] = later_scores(b2, usable_windows(group, datasets.KEYPOINTS), calibration)
    held_out = set(index.shot_uid[index.video_id.isin(HELD_OUT_CLIPS)])
    for name in names:
        extract_with(name)
        rows, pooled = {}, {"all": [], "validation blocks": []}
        for group_name, group in groups.items():
            windows = usable_windows(group, keypoints_folder(name))
            mine = later_scores(b2, windows, calibration)
            rows[group_name] = {"usable_shots": len(windows), "of_shots": len(group), **rank_agreement(mine, accurate[group_name])}
            rows[f"{group_name}, validation blocks"] = rank_agreement({u: s for u, s in mine.items() if u in held_out}, accurate[group_name])
        results["models"][name] = rows
        distill.log(f"{name}: {json.dumps(rows)[:400]}")
    pose_eval.update_results("score_agreement", results)


# ---------------------------------------------------------------- the decision rule

def click_runs(results, label, size=RULE_IMGSZ, clip=RULE_CLIP):
    return [row for row in results.values() if row["label"] == label and row["imgsz"] == size and row["mode"] == "click"
            and row["clip_size"] == clip]


def rule(trackid_row, student_runs, stock_runs):
    """The rule of task 12, fixed before any result. Returns the checks, and whether all of them pass:
    - PCK at 0.1 on TrackID3x3 test (mean of Indoor and Outdoor): CI of the paired difference from stock above 0;
    - click recall at 960 px input on the 1080p clip higher than stock Lite's, median of the repeats;
    - at least 25 FPS in those runs (median)."""
    mean = trackid_row["mean_of_subsets"]
    low, high = mean["pck_0.1_difference_ci"]
    recall = float(np.median([row["matched"] for row in student_runs]))
    stock_recall = float(np.median([row["matched"] for row in stock_runs]))
    fps = float(np.median([row["processed_fps"] for row in student_runs]))
    checks = {"pck": mean["pck_0.1"], "pck_difference": mean["pck_0.1_difference"], "pck_ci": [low, high],
              "pck_ci_blocks": mean["pck_0.1_difference_ci_blocks"], "pck_passes": bool(low > 0),
              "click_recall": recall, "stock_click_recall": stock_recall, "of_shots": student_runs[0]["labelled_shots"],
              "click_recall_runs": [row["matched"] for row in student_runs], "stock_click_recall_runs": [row["matched"] for row in stock_runs],
              "recall_passes": recall > stock_recall, "fps": fps, "fps_passes": fps >= MIN_FPS}
    return {**checks, "qualifies": bool(checks["pck_passes"] and checks["recall_passes"] and checks["fps_passes"])}


def choose(checks):
    """Among qualifying students, the higher PCK; None if no student qualifies."""
    passing = {name: row for name, row in checks.items() if row["qualifies"]}
    return max(passing, key=lambda name: passing[name]["pck"]) if passing else None


def paired_shots(mine, other):
    """Shots only one of two runs caught, and the exact sign test on them: is "higher" more than chance on these 21 shots?
    The repeats do not answer that, as they differ only in dropped frames."""
    only_mine = sorted(set(other["missed_shots"]) - set(mine["missed_shots"]))
    only_other = sorted(set(mine["missed_shots"]) - set(other["missed_shots"]))
    changed = len(only_mine) + len(only_other)
    return {"only_mine": only_mine, "only_other": only_other,
            "exact_p": float(binomtest(len(only_mine), changed).pvalue) if changed else 1.0}


def decide():
    results = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    saved = json.loads(distill.RESULTS_JSON.read_text(encoding="utf-8"))["trackid"]["results"]
    stock = click_runs(results, "stock")
    checks = {label: rule(saved[f"{label}-{RULE_IMGSZ}"], click_runs(results, label), stock) for label in ("own", "own+trackid")}
    decision = {"rule": "PCK at 0.1 on TrackID3x3 test beats stock yolo11n-pose (paired CI above 0, mean of Indoor and Outdoor, "
                        "bootstrap over images), and click recall at 960 px on the 1080p clip is higher than stock Lite's, "
                        "median of 3 runs, at 25 FPS or more. All replay runs are at 1080p; task 11b's were at 4K.",
                "checks": checks, "chosen": choose(checks),
                "shots_against_stock": {label: paired_shots(click_runs(results, label)[0], stock[0]) for label in checks}}
    pose_eval.update_results("decision", decision)
    distill.log(json.dumps(decision["checks"], indent=1)[:1800])
    distill.log(f"chosen: {decision['chosen']}")
    return decision


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["clip", "replay", "agreement", "decide"])
    parser.add_argument("--only", nargs="+", default=None)
    parser.add_argument("--extra", nargs="+", default=(), help="more students, e.g. own+trackid-640")
    parser.add_argument("--models", nargs="+", default=["stock-n-960", "own-960", "own+trackid-960"])
    args = parser.parse_args()
    if args.command == "clip":
        make_clip()
    elif args.command == "replay":
        run_replay(args.only, tuple(args.extra))
    elif args.command == "decide":
        decide()
    else:
        agreement(args.models)


if __name__ == "__main__":
    main()
