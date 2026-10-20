"""Phase 6.20 baseline audit using saved detections; no YOLO inference."""
import csv
import json
from pathlib import Path

from .core import BallTracker, CachedDetector, HoopTracker, ShotConfig
from .pipeline import AttemptConfig, AttemptDetector, save_csv, save_json


def audit_saved_baseline(project_root):
    """Reproduce the original pipeline ordering, including delayed interpolation.

    This is a baseline check, not a new classifier or a general evaluation tool.
    It deliberately stops if the current code no longer reproduces the baseline.
    """
    root = Path(project_root)
    source = root / "outputs" / "custom_yolo_full_video"
    destination = root / "outputs" / "phase_6_20_audit"
    with (root / "data/fixed_camera/shot_ground_truth.csv").open(
        newline="", encoding="utf-8-sig"
    ) as handle:
        truth = list(csv.DictReader(handle))
    if not truth or len({r["shot_id"] for r in truth}) != len(truth):
        raise ValueError("Ground truth must contain unique shot IDs.")

    all_events, trace_by_video = [], {}
    total_frames = 0
    for video in sorted({r["video_id"] for r in truth}):
        folder = source / Path(video).stem
        metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        config = metadata["config"]  # Preserve the settings used for this run.
        detector = CachedDetector(folder / f"{Path(video).stem}_detections.csv")
        tracker = BallTracker(**config["tracker"])
        hoops = HoopTracker(**config["hoop"])
        attempts = AttemptDetector(
            ShotConfig(**config["shot"]), AttemptConfig(**config["attempt"])
        )
        if tracker.max_gap != attempts.geometry.config.max_gap:
            raise ValueError("Tracker and scoring gap settings differ.")
        contexts, trace = {}, []
        for frame in range(metadata["frames"]):
            detections = detector.predict(None)
            hoop = hoops.update(frame, detections)
            contexts[frame] = dict(
                ball_x=None, ball_y=None, interpolated=False,
                hoop=list(hoop) if hoop else None,
            )
            for point in tracker.update(frame, detections):
                contexts[point.frame].update(
                    ball_x=point.x, ball_y=point.y,
                    interpolated=point.interpolated,
                )
                before = dict(attempts.geometry.active or {})
                event = attempts.update(point, contexts[point.frame]["hoop"])
                active = attempts.geometry.active or before
                frozen = active.get("hoop")
                crossing = event["crossing_frame"] if event else active.get("cross_frame")
                trace.append(dict(
                    frame=point.frame, processed_at_frame=frame,
                    ball_x=point.x, ball_y=point.y,
                    interpolated=point.interpolated,
                    hoop_x1=frozen[0] if frozen else None,
                    hoop_x2=frozen[2] if frozen else None,
                    rim_y=(frozen[1]+frozen[3])/2 if frozen else None,
                    crossing_frame=crossing,
                    outcome=event["outcome"] if event else "",
                    reason=event["reason"] if event else "",
                ))
            # Tick on every source frame, including frames without a detected ball.
            event = attempts.tick(frame, hoop is not None)
            if event:
                trace.append(dict(frame=frame, processed_at_frame=frame,
                                  outcome=event["outcome"], reason=event["reason"]))
        attempts.flush(metadata["frames"]-1)

        saved = json.loads((folder / "shots.json").read_text(encoding="utf-8"))
        if len(saved) != len(attempts.events):
            raise ValueError(f"{video}: event count differs from baseline.")
        for actual, expected in zip(attempts.events, saved):
            for key, value in actual.items():
                if key == "shot_id":
                    value = f"{metadata['video_id']}_{value}"
                if value != expected[key]:
                    raise ValueError(f"{video}: baseline differs at {key}.")
        observations = json.loads((folder / "observations.json").read_text(encoding="utf-8"))
        if len(observations) != metadata["frames"]:
            raise ValueError(f"{video}: saved frame count differs.")
        for row in observations:
            if any(contexts[row["frame"]][key] != row[key] for key in contexts[row["frame"]]):
                raise ValueError(f"{video}: observations differ at frame {row['frame']}.")
        all_events.extend(saved)
        trace_by_video[video] = trace
        total_frames += metadata["frames"]
        print(f"{video}: exact replay of {len(saved)} events and {metadata['frames']} observations")

    # Reuse Phase 6.19's one-to-one maximum-overlap greedy matching convention.
    candidates = []
    for gi, actual in enumerate(truth):
        for pi, predicted in enumerate(all_events):
            if actual["video_id"] != predicted["video_id"]:
                continue
            overlap = min(int(actual["end_frame"]), predicted["end_frame"]) - max(
                int(actual["start_frame"]), predicted["start_frame"]
            ) + 1
            if overlap > 0:
                candidates.append((overlap, gi, pi))
    pairs, used_predictions = {}, set()
    for overlap, gi, pi in sorted(candidates, reverse=True):
        if gi not in pairs and pi not in used_predictions:
            pairs[gi] = pi
            used_predictions.add(pi)

    rows = []
    normalize = lambda value: "missed" if value == "miss" else value
    for gi, actual in enumerate(truth):
        predicted = all_events[pairs[gi]] if gi in pairs else None
        outcome = normalize(predicted["outcome"]) if predicted else "not_detected"
        rows.append(dict(
            shot_id=actual["shot_id"], video_id=actual["video_id"],
            ground_truth=normalize(actual["outcome"]), predicted_outcome=outcome,
            prediction_id=predicted["shot_id"] if predicted else "",
            prediction_end=predicted["end_frame"] if predicted else None,
            reason=predicted["reason"] if predicted else "",
            correct=outcome == normalize(actual["outcome"]),
        ))
    correct = sum(row["correct"] for row in rows)
    summary = dict(
        scope="development recordings; unchanged classifier",
        frames=total_frames, ground_truth_shots=len(truth),
        predictions=len(all_events), matched=len(pairs), correct=correct,
        unknown=sum(row["predicted_outcome"] == "unknown" for row in rows),
        unmatched_ground_truth=len(truth)-len(pairs),
        extra_predictions=len(all_events)-len(used_predictions),
        correct_outcome_rate=correct/len(truth),
    )
    save_json(destination / "baseline_audit.json", summary)
    save_csv(destination / "comparison.csv", rows, list(rows[0]))
    for actual, row in zip(truth, rows):
        if row["correct"] or not row["prediction_id"]:
            continue
        predicted = next(e for e in all_events if e["shot_id"] == row["prediction_id"])
        start = min(int(actual["start_frame"]), predicted["start_frame"])
        end = max(int(actual["end_frame"]), predicted["end_frame"])
        selected = [t for t in trace_by_video[row["video_id"]] if start <= t["frame"] <= end]
        fields = list(dict.fromkeys(key for t in selected for key in t))
        save_csv(destination / f"shot_{int(row['shot_id']):03d}_trace.csv", selected, fields)
    print(f"Matched {len(pairs)}/{len(truth)} | Correct {correct}/{len(truth)} ({correct/len(truth):.2%})")
    print("Audit saved to:", destination)
    return summary, rows
