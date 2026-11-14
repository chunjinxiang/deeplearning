"""Export the app's pose models and the default scorer's MotionBERT backbone. Exports are copies of the frozen models, in .cache/models/exports/
(not committed); data/pose/deploy_exports.json records their sizes and hashes.

- pose: lite-general (stock yolo11n-pose) and lite-court (task 12 Lite) at 960 and 640 px, and accurate (stock yolo11m-pose) at 1280 px, to
  ONNX and OpenVINO, plus OpenVINO INT8 of both Lites. INT8 is calibrated on 300 of task 12's own training frames (IMG_3110 and IMG_3111
  training blocks): never the replay clip, the reserved clips, the 6 Nov session or the online videos.
- tensorrt: FP16 engines of the same models, built on this machine (tools/build_tensorrt.py), as an engine only runs where it was built.
  Also max (yolo11x-pose at 1920 px, video files only, post-freeze task A), which is TensorRT only: on a CPU it would be far too slow.
- motionbert: block 1 of the pretrained MotionBERT, which v1-upper and deep use, to ONNX with a dynamic batch.

Usage: python -m courtvision.pose.export pose | tensorrt | motionbert | manifest | all
"""
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np

from courtvision.pose import deploy, distill, extract, trackid
from courtvision.pose.shot_index import ROOT, digest

MODELS = {"lite-general": ("yolo11n-pose", (960, 640)), "lite-court": ("distill-own-trackid-960", (960, 640)), "accurate": ("yolo11m-pose", (1280,)),
          "max": ("yolo11x-pose", (1920,))}
INT8 = ("lite-general", "lite-court")
TENSORRT_ONLY = ("max",)
CALIBRATION_FRAMES = 300
MANIFEST_JSON = ROOT / "data/pose/deploy_exports.json"
CALIBRATION = ROOT / "outputs/pose/deploy"
STUDENT_SHA256 = "2aff9b54a2db6395d6a26c51e9265cd0cb29f23d5b773e0ba7f07237044df856"


def log(message):
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def source(weights):
    """The PyTorch weights an export starts from, checked for the task 12 Lite."""
    if weights in extract.MODELS:
        extract.load_model(weights)                                     # downloads the stock weights if needed
    path = ROOT / ".cache/models" / f"{weights}.pt"
    if weights == "distill-own-trackid-960" and digest(path) != STUDENT_SHA256:
        raise ValueError(f"{path.name} isn't the task 12 Lite")
    return path


def staged(weights, imgsz):
    """A copy of the weights named for one input size, so each export sits apart: Ultralytics writes exports beside the weights."""
    path = deploy.EXPORTS / f"{weights}-{imgsz}.pt"
    if not path.is_file():
        deploy.EXPORTS.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source(weights), path)
    return path


def calibration_yaml():
    """300 evenly spaced own training frames of task 12, with their teacher labels."""
    frames = sorted((distill.OUT / "images/own_train").glob("*.jpg"))
    chosen = [frames[i] for i in np.linspace(0, len(frames) - 1, CALIBRATION_FRAMES).round().astype(int)]
    if any(token in frame.name for frame in chosen for token in ("session_20261106", "online")):
        raise ValueError("calibration must use old own footage only")
    CALIBRATION.mkdir(parents=True, exist_ok=True)
    listing = CALIBRATION / "calibration.txt"
    listing.write_text("\n".join(str(frame) for frame in chosen) + "\n", encoding="utf-8")
    path = CALIBRATION / "calibration.yaml"
    path.write_text(f"path: {CALIBRATION.as_posix()}\ntrain: {listing.as_posix()}\nval: {listing.as_posix()}\nkpt_shape: [17, 3]\nflip_idx: {trackid.COCO_FLIP}\nnames:\n  0: person\n",
                    encoding="utf-8")
    return path


def export_one(weights, imgsz, backend, int8=False):
    """One export, skipped if it exists. Returns its path."""
    target = deploy.export_path(weights, imgsz, backend, int8)
    if target.exists():
        return target
    from ultralytics import YOLO
    started, model = time.perf_counter(), YOLO(str(staged(weights, imgsz)))
    options = {"onnx": {"format": "onnx", "simplify": True, "device": "cpu"}, "openvino": {"format": "openvino", "device": "cpu"},
               "tensorrt": {"format": "engine", "half": True, "device": 0, "workspace": 4}}[backend]
    if int8:
        options.update(int8=True, data=str(calibration_yaml()), fraction=1.0)
    made = Path(model.export(imgsz=imgsz, batch=1, dynamic=False, **options))
    if made.resolve() != target.resolve():
        if target.exists():
            shutil.rmtree(target) if target.is_dir() else target.unlink()
        made.rename(target)
    log(f"{target.name}: {time.perf_counter() - started:.0f} s")
    return target


def export_pose():
    for choice, (weights, sizes) in MODELS.items():
        if choice in TENSORRT_ONLY:
            continue
        for imgsz in sizes:
            for backend in ("onnx", "openvino"):
                export_one(weights, imgsz, backend)
    for choice in INT8:
        weights, sizes = MODELS[choice]
        for imgsz in sizes:
            export_one(weights, imgsz, "openvino", int8=True)


def export_tensorrt():
    for choice, (weights, sizes) in MODELS.items():
        for imgsz in sizes:
            export_one(weights, imgsz, "tensorrt")
            if choice in TENSORRT_ONLY:                                       # the ONNX file the build goes through isn't an option
                deploy.export_path(weights, imgsz, "onnx").unlink(missing_ok=True)


def export_motionbert(windows=64):
    """Block 1 of the pretrained MotionBERT to ONNX, and the largest token difference from PyTorch on old own windows."""
    import torch
    from courtvision.pose import motionbert, score_diagnosis
    backbone = motionbert.pretrained("cpu", decoder=False)

    class Block1(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            return self.inner.layer_tokens(x, 1)

    module = Block1(backbone).eval()
    sequences, _ = score_diagnosis.own_shots()
    inputs = motionbert.adapt(sequences[:windows], "fixed")
    example = torch.tensor(inputs[:2])
    deploy.EXPORTS.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(module, (example,), str(deploy.MOTIONBERT_ONNX), input_names=["keypoints"], output_names=["tokens"],
                      dynamic_axes={"keypoints": {0: "batch"}, "tokens": {0: "batch"}}, opset_version=17, dynamo=False)
    with torch.no_grad():
        expected = module(torch.tensor(inputs)).numpy()
    got = deploy.OnnxBlock(deploy.MOTIONBERT_ONNX).layer_tokens(torch.tensor(inputs), 1).numpy()
    difference = {"windows": int(len(inputs)), "max_abs": float(np.abs(got - expected).max()), "mean_abs": float(np.abs(got - expected).mean()),
                  "max_abs_relative_to_range": float(np.abs(got - expected).max() / (expected.max() - expected.min()))}
    log(f"MotionBERT block 1 to ONNX: {difference}")
    return difference


def size_and_hash(path):
    """(bytes, sha256) of a file, or of an OpenVINO folder's files in name order."""
    files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    h = hashlib.sha256()
    for file in files:
        h.update(bytes.fromhex(digest(file)))
    return sum(file.stat().st_size for file in files), h.hexdigest()


def write_manifest(motionbert_check=None):
    previous = json.loads(MANIFEST_JSON.read_text(encoding="utf-8")) if MANIFEST_JSON.is_file() else {}
    rows = {}
    for choice, (weights, sizes) in MODELS.items():
        for imgsz in sizes:
            rows[f"{choice}-{imgsz}-torch"] = dict(zip(("bytes", "sha256"), size_and_hash(source(weights))))
            for backend, int8 in (("onnx", False), ("openvino", False), ("openvino", True), ("tensorrt", False)):
                path = deploy.export_path(weights, imgsz, backend, int8)
                if path.exists():
                    rows[f"{choice}-{imgsz}-{backend}{'-int8' if int8 else ''}"] = dict(zip(("bytes", "sha256"), size_and_hash(path)))
    if deploy.MOTIONBERT_ONNX.is_file():
        rows["motionbert-block1-onnx"] = dict(zip(("bytes", "sha256"), size_and_hash(deploy.MOTIONBERT_ONNX)))
    manifest = {"note": "Exports aren't committed. TensorRT engines are built per machine, so their hashes are this PC's.", "calibration_frames": CALIBRATION_FRAMES,
                "exports": rows, "motionbert_check": motionbert_check or previous.get("motionbert_check")}
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")
    log(f"{len(rows)} files in the manifest")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["pose", "tensorrt", "motionbert", "manifest", "all"])
    args = parser.parse_args()
    check = None
    if args.command in ("pose", "all"):
        export_pose()
    if args.command in ("tensorrt", "all"):
        export_tensorrt()
    if args.command in ("motionbert", "all"):
        check = export_motionbert()
    write_manifest(check)


if __name__ == "__main__":
    main()
