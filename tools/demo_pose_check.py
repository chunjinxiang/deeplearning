"""The pose side's check for any demo machine: an NVIDIA laptop (CUDA), a Mac (Apple Silicon, MPS) or a CPU. Every machine runs the same
script and prints the same table, so the tables compare. Run it from the project root after tools/setup_demo_machine.md:

    python tools/demo_pose_check.py                      # --device auto: CUDA, else MPS, else the CPU
    python tools/demo_pose_check.py --device mps cpu     # a Mac: its GPU and its CPU
    python tools/demo_pose_check.py --device cuda --json demo_check_4060.json --clip <court video>

(a) Pose speed: stock Accurate (yolo11m-pose, the scored pose model, PyTorch) at 1280, 960 and 640 px on each device, the model alone on
    1280x720 frames (the live dashboard's frame size). PASS at 20 FPS or more, the live target; otherwise WARN. On an NVIDIA machine the
    app can also use TensorRT, which is faster (tools/benchmark_laptop.py); this table stays on PyTorch so machines compare.
(b) V1 upper scoring time per shot: the median of 20 shots against the committed profile. PASS at 50 ms or less: the app scores a shot
    0.45 s after its release, so this keeps the card within the 0.5 s target; otherwise WARN.
(c) Score parity: the 20 committed shot windows (data/pose/demo_parity_windows.npz: old own footage, keypoints only, no images) scored with
    V1 upper, against the reference scores made on the project PC with CUDA (data/pose/demo_parity_reference.json). PASS if every score is
    within 1 point; otherwise WARN. MotionBERT runs in bf16 only on CUDA, so a CPU or MPS can differ by about 1 point for that reason
    alone; the project PC's own CPU (fp32) result is printed next to it to tell that apart from a real problem.

It reads only; nothing is saved unless --json is given. The frozen V1 upper fit must be copied first (tools/setup_demo_machine.md, step 2).
Speeds on the project PC (RTX 5070 Ti) are in pose_03 section 8; resolution's effect on scores is in data/pose/resolution_check.json.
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
from courtvision.pose import deploy, live  # noqa: E402

SIZES = (1280, 960, 640)
FRAME = (1280, 720)
MIN_FPS, MAX_SCORING_MS, MAX_SCORE_GAP = 20.0, 50.0, 1.0
CLIPS = (ROOT / "outputs/pose/distill/replay_clips/practice_session_02_first_180s_1080p.mp4", ROOT / "videos/practice_session_02_camera_a_first_180s_cfr30.mp4")
PARITY_NPZ, PARITY_JSON = ROOT / "data/pose/demo_parity_windows.npz", ROOT / "data/pose/demo_parity_reference.json"
WARMUP = 5


def devices_of(choices):
    """The devices to check, in order and once each: "auto" is CUDA, else MPS, else the CPU (``deploy.resolve_device``); asking for a
    device this machine doesn't have is an error."""
    out = []
    for choice in choices:
        resolved = deploy.resolve_device(choice)
        if resolved not in out:
            out.append(resolved)
    return out


def machine(devices):
    import torch
    gpu = torch.cuda.get_device_name(0) if any(d.startswith("cuda") for d in devices) else ("Apple GPU (MPS)" if "mps" in devices else None)
    return {"system": platform.platform(), "cpu": platform.processor() or platform.machine(), "gpu": gpu, "python": platform.python_version(),
            "torch": torch.__version__, "devices": devices}


def load_frames(clip, count):
    """``count + WARMUP`` frames at 1280x720 from a clip, or (None, why) if there is none."""
    path = Path(clip) if clip else next((c for c in CLIPS if c.is_file()), None)
    if path is None or not path.is_file():
        return None, "no clip found: pass one with --clip (any 1080p court video)"
    capture, out = cv2.VideoCapture(str(path)), []
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(30 * (capture.get(cv2.CAP_PROP_FPS) or 30)))     # 30 s in, where players are in view
    while len(out) < count + WARMUP:
        ok, image = capture.read()
        if not ok:
            break
        out.append(cv2.resize(image, FRAME, interpolation=cv2.INTER_AREA))
    capture.release()
    return (out, path.name) if len(out) > WARMUP else (None, f"{path.name}: too few frames")


def pose_speed(device, frames, count):
    rows = []
    for size in SIZES:
        try:
            detector = engine.PoseDetector("accurate", device=device, imgsz=size)
            for image in frames[:WARMUP]:
                detector(image)
            times = []
            for image in frames[WARMUP:WARMUP + count]:
                started = time.perf_counter()
                detector(image)
                times.append(time.perf_counter() - started)
            fps = len(times) / sum(times)
            rows.append(("pose speed", device, f"Accurate {size} px", f"{fps:.1f} FPS ({1000 / fps:.0f} ms)", "PASS" if fps >= MIN_FPS else "WARN"))
        except Exception as error:                                   # report and go on: the table is the point
            rows.append(("pose speed", device, f"Accurate {size} px", f"{type(error).__name__}: {str(error)[:60]}", "ERROR"))
    return rows


def scoring(device, data, reference):
    """Rows for the scoring time and the score parity on one device."""
    try:
        model, calibration = engine.frozen_scorer("v1-upper", device, "torch")
        if model is None:
            raise FileNotFoundError("the frozen V1 upper fit isn't on this machine (setup step 2)")
        profile = live.FormScorer(data["references"], model, calibration=calibration)
        profile.score(data["queries"][0])                             # warm-up
        times, scores = [], []
        for window in data["queries"]:
            started = time.perf_counter()
            scores.append(float(profile.score(window)["score"]))
            times.append(time.perf_counter() - started)
    except Exception as error:
        message = f"{type(error).__name__}: {str(error)[:60]}"
        return [("scoring time", device, "V1 upper, per shot", message, "ERROR"), ("score parity", device, "20 shots vs CUDA", message, "ERROR")]
    ms = 1000 * float(np.median(times))
    cuda, cpu = (np.array(reference["scores"][key]["score"]) for key in ("cuda", "cpu"))
    gap, gap_cpu = np.abs(np.array(scores) - cuda), np.abs(np.array(scores) - cpu)
    return [("scoring time", device, "V1 upper, per shot", f"{ms:.0f} ms (median of {len(times)})", "PASS" if ms <= MAX_SCORING_MS else "WARN"),
            ("score parity", device, "20 shots vs CUDA", f"max {gap.max():.2f}, mean {gap.mean():.2f} points (vs PC CPU: max {gap_cpu.max():.2f})",
             "PASS" if gap.max() <= MAX_SCORE_GAP else "WARN")]


def print_table(rows):
    widths = [max(len(str(row[i])) for row in rows + [HEADER]) for i in range(len(HEADER))]
    for row in [HEADER, tuple("-" * w for w in widths)] + rows:
        print("  ".join(str(cell).ljust(width) for cell, width in zip(row, widths)))


HEADER = ("check", "device", "setting", "result", "status")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", nargs="+", default=["auto"], choices=list(deploy.DEVICES),
                        help="auto (default): CUDA, else MPS, else the CPU; or one or more of cuda, mps, cpu")
    parser.add_argument("--clip", default=None, help="a court video for the pose speed (default: the replay clip if copied)")
    parser.add_argument("--frames", type=int, default=60, help="timed frames per setting on a GPU (CUDA or MPS)")
    parser.add_argument("--cpu-frames", type=int, default=15, help="timed frames per setting on the CPU (Accurate is slow there)")
    parser.add_argument("--json", default=None, help="also save the table here, to send back")
    args = parser.parse_args()
    try:
        devices = devices_of(args.device)
    except ValueError as error:
        sys.exit(str(error))
    about = machine(devices)
    print(" | ".join(f"{key} {value}" for key, value in about.items() if value))
    data, reference = np.load(PARITY_NPZ), json.loads(PARITY_JSON.read_text(encoding="utf-8"))
    frames, source = load_frames(args.clip, max(args.frames, args.cpu_frames))
    print(f"pose speed frames: {source}" if frames else f"pose speed skipped: {source}")
    rows = []
    for device in devices:
        if frames:
            rows += pose_speed(device, frames, args.cpu_frames if device == "cpu" else args.frames)
        rows += scoring(device, data, reference)
    print()
    print_table(rows)
    counts = {status: sum(row[-1] == status for row in rows) for status in ("PASS", "WARN", "ERROR")}
    print(f"\n{counts['PASS']} PASS, {counts['WARN']} WARN, {counts['ERROR']} ERROR. A WARN on the CPU's speed is expected; see tools/setup_demo_machine.md.")
    if args.json:
        Path(args.json).write_text(json.dumps({**about, "frames": source, "rows": [dict(zip(HEADER, row)) for row in rows]}, indent=1) + "\n",
                                   encoding="utf-8")
    sys.exit(1 if counts["ERROR"] else 0)


if __name__ == "__main__":
    main()
