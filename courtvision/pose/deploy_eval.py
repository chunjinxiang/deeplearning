"""Parity of the exported models with PyTorch. Nothing here changes a model, a setting or a test result. Results go in
data/pose/deploy_results.json after every step, and a re-run skips finished parts.

- keypoints: mean keypoint difference from PyTorch, at the same input size, on 200 old own validation frames (task 12's own_val: IMG_3110
  0-180 s and IMG_3111 360-540 s). People are matched to PyTorch's by box; the difference is in box heights, over joints both see.
- trackid: TrackID3x3 test PCK at 0.1 and found rate per subset, as in task 12, for each export at the app's main size. PyTorch's rows are
  task 12's saved runs at the same sizes.
- scorer: the 0-100 score of v1-upper and deep with MotionBERT on ONNX Runtime against PyTorch, on 50 old own shots. Acceptance, fixed
  before the result: a difference of at most 0.5 points, or the scorer stays on PyTorch.

Usage: python -m courtvision.pose.deploy_eval keypoints | trackid | scorer | sources | all
"""
import argparse
import json
import os
import time

import numpy as np

from courtvision.pose import deploy, distill, export, extract, pose_eval
from courtvision.pose.shot_index import ROOT

RESULTS_JSON = ROOT / "data/pose/deploy_results.json"
FRAMES = 200
SCORED_SHOTS = 50
MAX_SCORE_DIFFERENCE = 0.5
MATCH_IOU = 0.5
VARIANTS = [(backend, int8) for backend, int8 in (("onnx", False), ("openvino", False), ("openvino", True), ("tensorrt", False))]
TORCH_RUNS = {("yolo11n-pose", 960): "stock-n-960", ("yolo11n-pose", 640): "stock-n-640", ("distill-own-trackid-960", 960): "own+trackid-960",
              ("distill-own-trackid-960", 640): "own+trackid-at-640", ("yolo11m-pose", 1280): "stock-m-1280"}


def log(message):
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def load():
    return json.loads(RESULTS_JSON.read_text(encoding="utf-8")) if RESULTS_JSON.is_file() else {}


def save(results):
    temporary = RESULTS_JSON.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, RESULTS_JSON)


def label(choice, imgsz, backend, int8=False):
    return f"{choice}-{imgsz}-{backend}{'-int8' if int8 else ''}"


def exports():
    """(label, choice, weights, size, backend, int8, path) of every export on this machine."""
    out = []
    for choice, (weights, sizes) in export.MODELS.items():
        for imgsz in sizes:
            for backend, int8 in VARIANTS:
                if int8 and choice not in export.INT8 or choice in export.TENSORRT_ONLY and backend != "tensorrt":
                    continue
                path = deploy.export_path(weights, imgsz, backend, int8)
                if path.exists():
                    out.append((label(choice, imgsz, backend, int8), choice, weights, imgsz, backend, int8, path))
    return out


def predict(model, images, imgsz, device):
    """Per image (boxes [n, 4], keypoints [n, 17, 3])."""
    out = []
    for image in images:                                            # one at a time: the exports have a batch of 1, as the app uses
        for result in model.predict(image, imgsz=imgsz, conf=extract.DETECTION_CONF, device=device, verbose=False):
            empty = not len(result.boxes)
            out.append((np.zeros((0, 4)) if empty else result.boxes.xyxy.cpu().numpy().astype(float), np.zeros((0, 17, 3)) if empty else result.keypoints.data.cpu().numpy().astype(float)))
    return out


def keypoint_difference(reference, other):
    """Mean keypoint difference in box heights over matched people and joints both see, the share of PyTorch's people matched, and the
    change in the number of people found."""
    differences, matched, people, extra = [], 0, 0, 0
    for (boxes_a, points_a), (boxes_b, points_b) in zip(reference, other):
        people, extra = people + len(boxes_a), extra + len(boxes_b) - len(boxes_a)
        if not len(boxes_a) or not len(boxes_b):
            continue
        overlap, used = extract.box_iou(boxes_a, boxes_b), set()
        for a in np.argsort(-overlap.max(axis=1)):
            b = int(np.argmax(np.where([j in used for j in range(len(boxes_b))], -1, overlap[a])))
            if overlap[a, b] < MATCH_IOU or b in used:
                continue
            used.add(b)
            matched += 1
            seen = (points_a[a, :, 2] >= extract.VISIBLE_CONF) & (points_b[b, :, 2] >= extract.VISIBLE_CONF)
            if seen.any():
                height = boxes_a[a, 3] - boxes_a[a, 1]
                differences.append(np.mean(np.linalg.norm(points_a[a, seen, :2] - points_b[b, seen, :2], axis=1)) / height)
    return {"mean_difference_box_heights": float(np.mean(differences)) if differences else None, "matched_share": matched / max(people, 1), "people_torch": people,
            "extra_people": extra}


def run_keypoints():
    import cv2
    frames = sorted((distill.OUT / "images/own_val").glob("*.jpg"))
    chosen = [frames[i] for i in np.linspace(0, len(frames) - 1, FRAMES).round().astype(int)]
    images = [cv2.imread(str(path)) for path in chosen]
    results = load()
    table = results.setdefault("keypoints", {})
    references = {}
    for name, choice, weights, imgsz, backend, int8, path in exports():
        if name in table:
            continue
        if (weights, imgsz) not in references:
            references[(weights, imgsz)] = predict(extract.load_weights(export.source(weights)), images, imgsz, "cuda:0")
        device = "cuda:0" if backend == "tensorrt" else "cpu"
        table[name] = keypoint_difference(references[(weights, imgsz)], predict(extract.load_weights(path), images, imgsz, device))
        save(results)
        log(f"keypoints {name}: {table[name]}")


def run_trackid():
    """Each export at the app's main size through task 12's TrackID scoring, with predictions on the export's own device. PyTorch goes through
    the same per-image path on the GPU; task 12's batched runs are kept separately for reference (``trackid_task12``)."""
    results = load()
    table = results.setdefault("trackid", {})
    references = [(label(choice, imgsz, "torch"), choice, weights, imgsz, "torch", False, export.source(weights))
                  for (weights, imgsz) in TORCH_RUNS for choice in [next(key for key, (name, _) in export.MODELS.items() if name == weights)]]
    for name, choice, weights, imgsz, backend, int8, path in exports() + references:
        if imgsz == 640 or name in table:
            continue
        device = "cpu" if backend in ("onnx", "openvino") else "cuda:0"
        original = pose_eval.detections_of
        pose_eval.detections_of = lambda detector, weights_, imgsz_, images: [keypoints for _, keypoints in predict(detector, images, imgsz_, device)]
        try:
            detector = extract.load_weights(path)
            for source_name, video in pose_eval.test_videos() + pose_eval.extra_videos():
                target = pose_eval.EVAL / f"{name}_{video}.npz"
                if not target.is_file():
                    np.savez_compressed(target, **pose_eval.evaluate_video(detector, name, imgsz, source_name, video))
        finally:
            pose_eval.detections_of = original
        subsets = {**pose_eval.load_subsets(name), **pose_eval.load_subsets(name, pose_eval.extra_videos())}
        table[name] = {source_name: {"pck_0.1": float(part["pck_0.1"].mean()), "found": float(part["found"].mean())} for source_name, part in subsets.items()}
        save(results)
        log(f"TrackID {name}: {table[name]}")
    task12 = results.setdefault("trackid_task12", {"note": "task 12's PyTorch runs: batched, rectangular padding; not the same path as the exports"})
    for (weights, imgsz), run in TORCH_RUNS.items():
        choice = next(key for key, (name, _) in export.MODELS.items() if name == weights)
        if imgsz != 640:
            subsets = {**pose_eval.load_subsets(run), **pose_eval.load_subsets(run, pose_eval.extra_videos())}
            task12[label(choice, imgsz, "torch")] = {source_name: {"pck_0.1": float(part["pck_0.1"].mean()), "found": float(part["found"].mean())} for source_name, part in subsets.items()}
    save(results)


def run_scorer():
    """v1-upper and deep: the app's 0-100 score with MotionBERT on PyTorch (GPU) against ONNX Runtime (CPU), on old own shots."""
    from courtvision.pose import deep_last, frozen, live, score_diagnosis
    sequences, table = score_diagnosis.own_shots()
    groups = [sequences[group.row.to_numpy()] for group in score_diagnosis.players(table).values()]
    pairs, left = [], SCORED_SHOTS
    for windows in groups:
        later = windows[live.ENROLMENT_SHOTS:live.ENROLMENT_SHOTS + left]
        pairs.append((windows[:live.ENROLMENT_SHOTS], later))
        left -= len(later)
        if left <= 0:
            break
    results = load()
    out = {}
    mappings = {"v1-upper": ("V1 upper", "score_calibration_v1-upper.json"), "deep": ("V1 upper + A", "score_calibration_fusion.json")}
    for choice, (name, mapping) in mappings.items():
        scores = {}
        for backend in ("torch", "onnx"):
            fit = frozen.saved_fit(name, "cuda" if backend == "torch" else "cpu", backend)
            model = deep_last.FusionDistance(fit) if choice == "deep" else fit
            calibration = live.load_score_calibration(ROOT / "data/pose" / mapping)
            values = []
            for references, later in pairs:
                profile = live.FormScorer(references, model, calibration=calibration)
                values += [profile.score(window)["score"] for window in later]
            scores[backend] = np.array(values)
        difference = np.abs(scores["onnx"] - scores["torch"])
        out[choice] = {"shots": int(len(difference)), "max_difference": float(difference.max()), "mean_difference": float(difference.mean()),
                       "accepted": bool(difference.max() <= MAX_SCORE_DIFFERENCE)}
        log(f"scorer {choice}: {out[choice]}")
    results["scorer"] = {**out, "rule": f"ONNX Runtime is used for the scorer only if the score differs by at most {MAX_SCORE_DIFFERENCE} points"}
    save(results)


def run_scorer_sources():
    """Report only: where v1-upper's difference comes from. PyTorch on the GPU runs MotionBERT in bf16 (``MotionBERTTokens.run``), and ONNX
    Runtime and PyTorch on the CPU in fp32, so the three are compared pairwise. It changes no decision."""
    from courtvision.pose import frozen, live, score_diagnosis
    sequences, table = score_diagnosis.own_shots()
    groups = [sequences[group.row.to_numpy()] for group in score_diagnosis.players(table).values()]
    calibration = live.load_score_calibration(ROOT / "data/pose/score_calibration_v1-upper.json")
    scores = {}
    for key, (device, backend) in {"torch_gpu_bf16": ("cuda", "torch"), "torch_cpu_fp32": ("cpu", "torch"), "onnx_cpu_fp32": ("cpu", "onnx")}.items():
        fit, values, left = frozen.saved_fit("V1 upper", device, backend), [], SCORED_SHOTS
        for windows in groups:
            later = windows[live.ENROLMENT_SHOTS:live.ENROLMENT_SHOTS + left]
            profile = live.FormScorer(windows[:live.ENROLMENT_SHOTS], fit, calibration=calibration)
            values += [profile.score(window)["score"] for window in later]
            left -= len(later)
            if left <= 0:
                break
        scores[key] = np.array(values)
    pairs = {f"{a} vs {b}": float(np.abs(scores[a] - scores[b]).max()) for a, b in (("onnx_cpu_fp32", "torch_cpu_fp32"), ("torch_cpu_fp32", "torch_gpu_bf16"), ("onnx_cpu_fp32", "torch_gpu_bf16"))}
    results = load()
    results["scorer_sources"] = {"scorer": "v1-upper", "shots": int(len(scores["onnx_cpu_fp32"])), "max_difference": pairs}
    save(results)
    log(f"scorer sources: {pairs}")


STEPS = {"keypoints": run_keypoints, "trackid": run_trackid, "scorer": run_scorer, "sources": run_scorer_sources}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=[*STEPS, "all"])
    args = parser.parse_args()
    for name, step in STEPS.items():
        if args.command in (name, "all"):
            step()


if __name__ == "__main__":
    main()
