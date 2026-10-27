"""Reproduce the tested practice candidate from existing caches."""
from pathlib import Path
from unittest.mock import patch
import copy
import json
import pandas as pd
from . import pipeline
from .core import BallTracker, Detection
from .retry import BallRetry

def make_tracker(image_width, RIGHT_BOUNDARY_FRACTION, HEAD_HEIGHT_FRACTION):
    class ActiveAreaBallTracker(BallTracker):
        def update(self, frame, detections):
            filtered = [
                detection for detection in detections
                if detection.label != "ball"
                or 0 <= detection.center[0] <= (
                    RIGHT_BOUNDARY_FRACTION * image_width
                )
            ]
            return super().update(frame, filtered)

    class HeadAwareBallTracker(ActiveAreaBallTracker):
        def update(self, frame, detections):
            players = [
                detection for detection in detections
                if detection.label == "player"
            ]

            filtered = []

            for detection in detections:
                if detection.label == "ball":
                    ball_x, ball_y = detection.center

                    inside_head_region = any(
                        player.xyxy[0] <= ball_x <= player.xyxy[2]
                        and player.xyxy[1] <= ball_y <= (
                            player.xyxy[1]
                            + HEAD_HEIGHT_FRACTION
                            * (player.xyxy[3] - player.xyxy[1])
                        )
                        for player in players
                    )

                    if inside_head_region:
                        continue

                filtered.append(detection)

            # The parent class still applies the left-80% active-area filter.
            return super().update(frame, filtered)
    return HeadAwareBallTracker

class FixedScheduleCachedRetry(BallRetry):
    def apply(
        self, frame, detections, hoop, last, max_gap, image, capture
    ):
        assert self.cached_only, "This experiment must use cached results."
        key = (self.video_id, frame)

        # Only use the previously selected frames.
        if key not in self.cache:
            return detections

        candidates = self.cache[key]
        recovered = []

        # Keep retry candidates near the current hoop.
        # The tracker subsequently applies the active-area and head filters.
        if hoop is not None:
            x1, y1, x2, y2 = hoop
            width = x2 - x1

            recovered = [
                detection for detection in candidates
                if x1 - width <= detection.center[0] <= x2 + width
                and y1 - width <= detection.center[1] <= y2 + width
            ]

        self.log.append({
            "frame": frame,
            "reused": True,
            "ball_candidates": len(candidates),
            "admitted_candidates": len(recovered),
        })
        return detections + recovered

def evaluate_tracking_experiment(events, truth, name):
    actual_records = truth.to_dict("records")
    candidates = []

    for gi, actual in enumerate(actual_records):
        for pi, predicted in enumerate(events):
            if actual["video_id"] != predicted["video_id"]:
                continue

            overlap = (
                min(actual["end_frame"], predicted["end_frame"])
                - max(actual["start_frame"], predicted["start_frame"])
                + 1
            )
            if overlap > 0:
                candidates.append((overlap, gi, pi))

    pairs, used = {}, set()
    for overlap, gi, pi in sorted(candidates, reverse=True):
        if gi not in pairs and pi not in used:
            pairs[gi] = pi
            used.add(pi)

    rows = []
    for gi, actual in enumerate(actual_records):
        predicted = events[pairs[gi]] if gi in pairs else {}
        outcome = predicted.get("outcome", "not_detected")
        outcome = "missed" if outcome == "miss" else outcome

        rows.append({
            "shot_id": actual["shot_id"],
            "actual": actual["outcome"],
            "predicted": outcome,
            "prediction_id": predicted.get("shot_id", ""),
            "reason": predicted.get("reason", ""),
            "correct": outcome == actual["outcome"],
        })

    table = pd.DataFrame(rows)
    correct = int(table["correct"].sum())
    resolved = int(table["predicted"].isin(["made", "missed"]).sum())

    summary = {
        "experiment": name,
        "predictions": len(events),
        "matched": len(pairs),
        "correct": correct,
        "incorrect": resolved - correct,
        "unknown": int(table["predicted"].eq("unknown").sum()),
        "not_detected": len(truth) - len(pairs),
        "extra": len(events) - len(used),
        "correct_pct": round(100 * correct / len(truth), 2),
    }
    return summary, table


def run_practice_candidate(root, settings_file="configs/practice_candidate_v2.json",
                           output_dir=None):
    """Replay without inference and verify agreement with saved events."""
    root = Path(root)
    settings = json.loads((root / settings_file).read_text(encoding="utf-8"))

    for name, expected_hash in settings["input_hashes"].items():
        assert pipeline.sha256(root / name) == expected_hash, (
            f"Input changed: {name}"
        )

    source = root / settings["source_run"]
    metadata = json.loads(
        (source / "metadata.json").read_text(encoding="utf-8")
    )
    payload = json.loads(
        (root / settings["retry_cache"]).read_text(encoding="utf-8")
    )

    cache = {
        (row["video_id"], int(row["frame"])): [
            Detection(d["label"], d["confidence"], tuple(d["xyxy"]))
            for d in row["balls"]
        ]
        for row in payload["records"]
    }

    assert len(cache) == len(payload["records"]) == (
        settings["scheduled_retry_frames"]
    )
    assert payload["inputs"]["video_sha256"] == metadata["hashes"]["video"]
    assert payload["inputs"]["model_sha256"] == metadata["hashes"]["model"]

    config = copy.deepcopy(metadata["config"])
    config["shot"]["below_padding"] = settings["below_padding"]
    config["retry"] = {
        "enabled": True,
        "image_size": settings["retry_image_size"],
    }

    assert payload["inputs"]["image_size"] == config["retry"]["image_size"]
    assert payload["inputs"]["confidence"] == config["inference"]["confidence"]

    tracker = make_tracker(
        metadata["image_size"][0],
        settings["right_boundary_fraction"],
        settings["head_height_fraction"],
    )
    destination = (
        Path(output_dir) if output_dir is not None
        else root / settings["output_dir"]
    )

    with (
        patch.object(pipeline, "BallTracker", tracker),
        patch.object(pipeline, "BallRetry", FixedScheduleCachedRetry),
        patch.object(
            pipeline, "YOLODetector",
            side_effect=RuntimeError("Inference forbidden."),
        ),
    ):
        events, observations, result_metadata = pipeline.analyze_video(
            video=Path(metadata["video"]),
            model=Path(metadata["model"]),
            config=config,
            output_dir=destination,
            session_id=metadata["session_id"],
            video_id=metadata["video_id"],
            camera_id=metadata["camera_id"],
            split="development",
            cache=source / f"{Path(metadata['video']).stem}_detections.csv",
            retry_cache=cache,
            cached_only=True,
        )

    del observations

    assert result_metadata["frames"] == metadata["frames"]
    assert result_metadata["retry_new_inference_frames"] == 0
    assert result_metadata["retry_frames"] == settings["scheduled_retry_frames"]

    expected = json.loads(
        (root / settings["reference_events"]).read_text(encoding="utf-8")
    )
    assert events == expected, (
        "Candidate differs from the tested scoring experiment."
    )

    truth = pd.read_csv(root / settings["labels"])
    summary, comparison = evaluate_tracking_experiment(
        events, truth, settings["candidate_id"]
    )

    assert (
        len(truth),
        summary["predictions"],
        summary["matched"],
        summary["correct"],
        summary["incorrect"],
        summary["unknown"],
        summary["not_detected"],
        summary["extra"],
    ) == (44, 38, 38, 26, 4, 8, 6, 0), (
        "Evaluation differs from the verified result."
    )

    pipeline.save_json(destination / "candidate_settings.json", settings)
    pipeline.save_json(destination / "evaluation_summary.json", summary)
    comparison.to_csv(
        destination / "evaluation_comparison.csv", index=False
    )

    return pd.DataFrame([summary]), comparison
