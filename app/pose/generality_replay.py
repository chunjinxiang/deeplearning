"""Task 12b: the 1080p replay test of the fine-tuned models, through the live engine, with task 12's Lite re-run beside L2 so that machine load affects
both. The clip is IMG_3110 0-180 s, a validation block, so no student trained on it. Results go to data/pose/live_replay_12b.json, after every run, and a
re-run skips finished runs. Task 12's file stays as it is.

Usage: python -m app.pose.generality_replay
"""
import json

from app.pose import distill_eval, replay as replay_test
from courtvision.pose import distill, generality_eval
from courtvision.pose.shot_index import ROOT

CACHE = ROOT / ".cache/models"
RULE_REPEATS = 3


def planned_runs():
    """(key, label, detector, weights, input size, mode, repeat). The rule uses click at 960 px for Lite and L2, 3 times each."""
    lite, l2, m2 = CACHE / "distill-own-trackid-960.pt", CACHE / "generality-l2-960.pt", CACHE / "generality-m2-960.pt"
    runs = []
    for label, weights in (("own+trackid-960", lite), ("l2-960", l2)):
        if weights.is_file():
            runs += [(f"{label}-click-{n}", label, "lite", weights, 960, "click", n) for n in range(RULE_REPEATS)]
            runs.append((f"{label}-auto-0", label, "lite", weights, 960, "auto", 0))
    if l2.is_file():
        runs += [(f"l2-640-{mode}-0", "l2-640", "lite", l2, 640, mode, 0) for mode in ("click", "auto")]
    if m2.is_file():
        runs += [(f"m2-1280-{mode}-0", "m2-1280", "accurate", m2, 1280, mode, 0) for mode in ("click", "auto")]
    return runs


def run():
    path = generality_eval.REPLAY_JSON
    results = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    for key, label, detector, weights, size, mode, repeat in planned_runs():
        if key in results:
            continue
        result, _ = replay_test.replay(key, detector, size, mode, distill_eval.CLIP, log=lambda message: distill.log(message[:170]), weights=weights, video_file=distill_eval.CLIP_1080)
        results[key] = {**result, "label": label, "clip_size": "1080p", "repeat": repeat}
        path.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8", newline="\n")
        distill.log(f"{key}: {result['matched']} of {result['labelled_shots']}, {result['processed_fps']:.1f} FPS")


if __name__ == "__main__":
    run()
