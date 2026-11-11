"""Build the TensorRT FP16 engines of the app's pose models on this machine, then check each against PyTorch on 20 frames.

A TensorRT engine only runs on the kind of GPU and TensorRT version it was built with, so every NVIDIA machine builds its own: about 5-15
minutes the first time. Needs an NVIDIA GPU, a CUDA build of torch and the `tensorrt` package (see tools/setup_demo_machine.md).

Usage, from the project root: python tools/build_tensorrt.py [--clip path/to/video.mp4]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from courtvision.pose import deploy, deploy_eval, export, extract  # noqa: E402


def frames(clip, count=20):
    capture, out = cv2.VideoCapture(str(clip)), []
    while len(out) < count:
        ok, image = capture.read()
        if not ok:
            break
        out.append(image)
    capture.release()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clip", default=str(ROOT / "outputs/pose/distill/replay_clips/practice_session_02_first_180s_1080p.mp4"),
                        help="any video with people in it, for the check")
    args = parser.parse_args()
    import torch
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU: TensorRT needs an NVIDIA GPU and a CUDA build of torch.")
    export.export_tensorrt()
    images = frames(args.clip)
    if not images:
        sys.exit(f"Built the engines, but couldn't read {args.clip} for the check.")
    print(f"{'engine':38s} {'difference (box heights)':>26s} {'people matched':>15s}")
    for _, (weights, sizes) in export.MODELS.items():
        for imgsz in sizes:
            engine = deploy.export_path(weights, imgsz, "tensorrt")
            reference = deploy_eval.predict(extract.load_weights(export.source(weights)), images, imgsz, "cuda:0")
            check = deploy_eval.keypoint_difference(reference, deploy_eval.predict(extract.load_weights(engine), images, imgsz, "cuda:0"))
            difference = check["mean_difference_box_heights"]
            print(f"{engine.name:38s} {('-' if difference is None else f'{difference:.4f}'):>26s} {check['matched_share']:>15.2f}")
    print("Done. Run the app with --backend tensorrt.")


if __name__ == "__main__":
    main()
