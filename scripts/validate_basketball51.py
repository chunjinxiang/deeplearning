"""CPU-only integrity audit: decode first/middle/last frame of each clip.

This is not full-frame validation and does not run a model or review test outcomes.
The training feature loader will separately check every sampled training frame.
"""
import csv
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]


def inspect(row):
    cap = cv2.VideoCapture(str(ROOT / row["path"]))
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width, height = int(cap.get(3)), int(cap.get(4))
        if count < 32 or fps <= 0:
            raise ValueError("Invalid frame count or FPS")
        for index in (0, count // 2, count - 1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok or frame is None:
                raise ValueError(f"Cannot decode frame {index}")
        return dict(clip_id=row["clip_id"], frames=count, fps=fps, width=width, height=height, error="")
    except Exception as e:
        return dict(clip_id=row["clip_id"], error=str(e))
    finally:
        cap.release()


if __name__ == "__main__":
    rows = list(csv.DictReader((ROOT / "data/basketball51/manifest.csv").open(encoding="utf-8")))
    out = ROOT / "outputs/basketball51_preparation"
    out.mkdir(parents=True, exist_ok=True)
    checked = []
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, result in enumerate(pool.map(inspect, rows)):
            checked.append(result)
            if (i+1) % 500 == 0:
                print(f"Checked {i+1}/{len(rows)} clips", flush=True)
    errors = [r for r in checked if r["error"]]
    report = dict(clips=len(rows), passed=len(rows)-len(errors), failures=errors,
                  method="CPU decode of first, middle and last frames; not full-frame validation",
                  model_inference=False, training=False, files=checked)
    (out / "decode_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Passed {report['passed']}/{len(rows)}; failures {len(errors)}", flush=True)
    if errors:
        raise SystemExit("Resolve decode failures before training")
