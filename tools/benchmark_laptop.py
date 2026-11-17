"""The live app's speed table on this machine: pose FPS and ms per frame for every model and backend found here, the per-shot scoring
time of v1-upper (default), upper (A) and deep, and model file sizes. It needs no data, only the model files (tools/setup_demo_machine.md).

Pose speed is the model alone, on frames already decoded; the app also decodes video and tracks, which costs a few ms more. Scoring time
is one shot against a 10-shot profile, on synthetic windows, so it measures time and nothing else.

Usage, from the project root: python tools/benchmark_laptop.py [--device auto|cuda|mps|cpu] [--clip video ...] [--frames 300] [--json out.json]
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from app.pose import engine  # noqa: E402
from courtvision.pose import deploy, export, live  # noqa: E402

CLIPS = (ROOT / "videos/session_20261106/B/random.MOV", ROOT / "outputs/pose/distill/replay_clips/practice_session_02_first_180s_1080p.mp4")
WARMUP = 20
SHOTS = 20


def frames(clip, count):
    capture, out = cv2.VideoCapture(str(clip)), []
    while len(out) < count + WARMUP:
        ok, image = capture.read()
        if not ok:
            break
        if image.shape[0] > 1080:                                   # every clip at 1080p, as in the replay test
            image = cv2.resize(image, (round(image.shape[1] * 1080 / image.shape[0]), 1080), interpolation=cv2.INTER_AREA)
        out.append(image)
    capture.release()
    return out


def pose_rows(device, clips, count, models=None):
    rows = []
    gpu = str(device).startswith("cuda")
    for choice, (weights, sizes) in export.MODELS.items():
        if models and choice not in models or choice in export.TENSORRT_ONLY and not gpu:
            continue
        for imgsz in sizes:
            for backend, int8 in (("torch", False), ("onnx", False), ("openvino", False), ("openvino", True), ("tensorrt", False)):
                if int8 and choice not in export.INT8 or backend == "tensorrt" and not gpu or choice in export.TENSORRT_ONLY and backend not in ("torch", "tensorrt"):
                    continue
                if backend != "torch" and not deploy.export_path(weights, imgsz, backend, int8).exists():
                    continue
                detector = engine.PoseDetector(choice, device=device, imgsz=imgsz, backend=backend, int8=int8)
                for clip, images in clips.items():
                    for image in images[:WARMUP]:
                        detector(image)
                    times = []
                    for image in images[WARMUP:WARMUP + count]:
                        started = time.perf_counter()
                        detector(image)
                        times.append((time.perf_counter() - started) * 1000)
                    rows.append({"model": choice, "imgsz": imgsz, "backend": backend + ("-int8" if int8 else ""), "device": detector.device, "clip": clip,
                                 "ms_per_frame": float(np.mean(times)), "ms_p95": float(np.percentile(times, 95)), "fps": 1000 / float(np.mean(times)), "frames": len(times)})
                    print(f"{choice:13s} {imgsz:5d} {rows[-1]['backend']:14s} {detector.device:7s} {clip[:22]:22s} {rows[-1]['ms_per_frame']:8.1f} ms {rows[-1]['fps']:7.1f} FPS", flush=True)
    return rows


def synthetic_windows(count, seed=0):
    """Shot windows [count, 48, 17, 3] shaped like a person, with noise: enough to time the scorers."""
    rng = np.random.default_rng(seed)
    base = np.zeros((48, 17, 3))
    base[..., 0] = np.linspace(-0.5, 0.5, 17)[None]
    base[..., 1] = np.linspace(2.0, -2.0, 17)[None] + np.linspace(0, 0.5, 48)[:, None]
    base[..., 2] = 0.9
    windows = np.repeat(base[None], count, axis=0)
    windows[..., :2] += rng.normal(0, 0.05, windows[..., :2].shape)
    return windows


def scoring_rows(device, backend):
    windows, rows = synthetic_windows(10 + SHOTS), []
    for choice in ("v1-upper", "upper", "deep"):
        started = time.perf_counter()
        if choice == "upper":
            model, calibration = live.final_part("a"), live.load_score_calibration(live.UPPER_CALIBRATION_JSON)
        else:
            model, calibration = engine.frozen_scorer(choice, device, backend)
            if model is None:
                print(f"{choice}: its frozen fit isn't on this machine, so it isn't timed")
                continue
        profile = live.FormScorer(windows[:10], model, legs=live.final_part("lower"), identity=live.final_b2(), calibration=calibration)
        ready = time.perf_counter() - started
        profile.score(windows[10])
        times = []
        for window in windows[11:]:
            started = time.perf_counter()
            profile.score(window)
            times.append((time.perf_counter() - started) * 1000)
        on_onnx = any(isinstance(part.model, deploy.OnnxBlock) for part in deploy.motionbert_parts(model))
        rows.append({"scorer": choice, "backend": "onnx" if on_onnx else "torch", "device": str(device),
                     "ms_per_shot": float(np.median(times)), "profile_ready_s": ready})
        print(f"scorer {choice:9s} {rows[-1]['backend']:6s} {device:7s} {rows[-1]['ms_per_shot']:8.1f} ms per shot", flush=True)
    return rows


def sizes():
    out = {}
    for choice, (weights, model_sizes) in export.MODELS.items():
        for imgsz in model_sizes:
            for backend, int8 in (("torch", False), ("onnx", False), ("openvino", False), ("openvino", True), ("tensorrt", False)):
                path = export.source(weights) if backend == "torch" else deploy.export_path(weights, imgsz, backend, int8)
                if path.exists():
                    out[f"{choice}-{imgsz}-{backend}{'-int8' if int8 else ''}"] = round(export.size_and_hash(path)[0] / 1e6, 1)
    if deploy.MOTIONBERT_ONNX.is_file():
        out["motionbert-block1-onnx"] = round(deploy.MOTIONBERT_ONNX.stat().st_size / 1e6, 1)
    return out


def machine(device):
    import torch
    return {"system": platform.platform(), "cpu": platform.processor(), "python": platform.python_version(), "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if str(device).startswith("cuda") else None, "device": str(device)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="auto", choices=list(deploy.DEVICES))
    parser.add_argument("--clip", nargs="+", default=[str(clip) for clip in CLIPS if clip.is_file()], help="1080p clips to time (default: the two used for the project's table)")
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--json", default=None, help="also save the table here")
    parser.add_argument("--models", nargs="+", default=None, choices=list(export.MODELS), help="time only these pose models, and no scorer")
    args = parser.parse_args()
    device = deploy.resolve_device(args.device)
    clips = {Path(clip).name: frames(clip, args.frames) for clip in args.clip}
    if not clips:
        sys.exit("No clip found: pass one with --clip.")
    print(json.dumps(machine(device)))
    table = {"machine": machine(device), "pose": pose_rows(device, clips, args.frames, args.models),
             "scoring": [] if args.models else scoring_rows(device, "torch") + (scoring_rows("cpu", "onnx") if deploy.MOTIONBERT_ONNX.is_file() else []), "sizes_mb": sizes()}
    if args.json:
        Path(args.json).write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
        print(f"saved {args.json}")


if __name__ == "__main__":
    main()
