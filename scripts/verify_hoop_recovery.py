"""Verify legacy and optional recovery against saved development experiments.

Requires the existing project videos, weights and experiment caches in outputs.
No detector may be created during this check. Practice-camera filters are kept
the same as the experiment; they are not general settings for unseen cameras.
"""
from pathlib import Path
import copy
import json
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from courtvision import pipeline
from courtvision.core import BallTracker, Detection
from courtvision.practice_candidate import make_tracker, evaluate_tracking_experiment


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def decode(records):
    return {
        (row["video_id"], row["frame"]): [
            Detection(d["label"], d["confidence"], tuple(d["xyxy"]))
            for d in row["balls"]
        ] for row in records
    }


def verify(root, output_root=None):
    root = Path(root)
    output_root = Path(output_root) if output_root else root / "outputs/hoop_recovery_integration_v1"
    crop_root = root / "outputs/hoop_crop_retry_experiment_v1"
    track_root = root / "outputs/track_aware_retry_experiment_v1"
    jobs = [
        ("practice_44", "practice_session_01_camera_a_first_330s", True,
         root / "outputs/adapted_selective_retry_v1"),
        ("original_37", "my_basketball_video", False,
         root / "outputs/adapted_original37_comparison_v1/adapted_first_run/my_basketball_video"),
        ("original_37", "3pthrows_indoors_ground_1", False,
         root / "outputs/adapted_original37_comparison_v1/adapted_first_run/3pthrows_indoors_ground_1"),
    ]
    collected = {d: {m: [] for m in ["legacy", "hoop_crop"]} for d in ["practice_44", "original_37"]}
    for dataset, stem, practice, source in jobs:
        meta = read(source / "metadata.json")
        payload = read(crop_root / stem / "persistent_caches.json")
        fingerprint_source = track_root / stem / "track_aware"
        assert payload["inputs"]["policy"] == "track_aware_then_hoop_crop_v1"
        assert payload["inputs"]["crop_widths"] == 4.0
        assert payload["inputs"]["crop_image_size"] == 640
        assert payload["inputs"]["source_metadata"] == pipeline.sha256(fingerprint_source / "metadata.json")
        assert payload["inputs"]["base_cache"] == pipeline.sha256(source / f"{stem}_detections.csv")
        fingerprint_meta = read(fingerprint_source / "metadata.json")
        assert fingerprint_meta["hashes"] == meta["hashes"]
        parent = make_tracker(meta["image_size"][0], .8, .2) if practice else BallTracker
        for mode in ["legacy", "hoop_crop"]:
            config = copy.deepcopy(meta["config"])
            config["retry"]["mode"] = mode
            full = (read(source / "retry_detections.json") if mode == "legacy" else payload["full_records"])
            # Keep the camera filters unchanged; test the real retry-mode branch.
            with patch.object(pipeline, "BallTracker", parent), \
                 patch("courtvision.pipeline.YOLODetector", side_effect=AssertionError("No inference allowed")), \
                 patch("courtvision.retry.YOLODetector", side_effect=AssertionError("No inference allowed")), \
                 patch("courtvision.hoop_recovery.YOLODetector", side_effect=AssertionError("No inference allowed")):
                events, observations, result = pipeline.analyze_video(
                    video=meta["video"], model=meta["model"], config=config,
                    output_dir=output_root / stem / mode,
                    session_id=meta["session_id"], video_id=meta["video_id"], camera_id=meta["camera_id"],
                    split="development", cache=source / f"{stem}_detections.csv",
                    retry_cache=decode(full), cached_only=True,
                    crop_retry_cache=decode(payload["crop_records"]) if mode == "hoop_crop" else None,
                )
            expected = source if mode == "legacy" else crop_root / stem / "hoop_crop"
            assert events == read(expected / "shots.json"), f"Event mismatch: {stem}, {mode}"
            assert observations == read(expected / "observations.json"), f"Track mismatch: {stem}, {mode}"
            assert result["retry_new_inference_frames"] == 0
            assert result.get("crop_retry_new_inference_frames", 0) == 0
            collected[dataset][mode].extend(events)
            print(f"Verified {stem}: {mode}")

    summaries = []
    for dataset, modes in collected.items():
        labels = ("data/independent_test/shot_ground_truth_v2.csv" if dataset == "practice_44" else "data/fixed_camera/shot_ground_truth.csv")
        truth = pd.read_csv(root / labels)
        comparisons = {}
        for mode, events in modes.items():
            summary, comparison = evaluate_tracking_experiment(events, truth, mode)
            summaries.append(dict(dataset=dataset, **summary))
            comparisons[mode] = comparison.set_index("shot_id")
            comparison.to_csv(output_root / f"{dataset}_{mode}_comparison.csv", index=False)
        lost = comparisons["legacy"]["correct"] & ~comparisons["hoop_crop"]["correct"]
        assert not lost.any(), f"Correct outcomes lost: {dataset}"
    summary = pd.DataFrame(summaries)
    assert summary["correct"].tolist() == [29, 31, 33, 34]
    summary.to_csv(output_root / "summary.csv", index=False)
    print(summary.to_string(index=False))
    print("Passed: exact events and tracks reproduced; zero new inference.")
    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    verify(args.root)
