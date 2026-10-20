"""Evaluate shot events in memory using Phase 6.19's greedy temporal matching."""

from decimal import Decimal, InvalidOperation
from numbers import Number

import pandas as pd


REQUIRED_COLUMNS = ["shot_id", "video_id", "start_frame", "end_frame", "outcome"]
COMPARISON_COLUMNS = [
    "shot_id", "video_id", "ground_truth", "ground_truth_start",
    "ground_truth_end", "prediction_id", "prediction_start", "prediction_end",
    "predicted_outcome", "prediction_reason", "overlap_frames", "evaluation",
]


def _validate_identifier(value, location):
    """Accept nonmissing scalar IDs, preserving their supplied values and types."""
    if not pd.api.types.is_scalar(value) or pd.isna(value):
        raise ValueError(f"{location} must be a nonempty, nonmissing scalar identifier.")
    if isinstance(value, str) and not value.strip():
        raise ValueError(f"{location} must be a nonempty identifier.")
    try:
        hash(value)
    except TypeError:
        raise ValueError(f"{location} must be a hashable scalar identifier.") from None


def _frame_number(value, location):
    """Accept integer-valued numbers/strings without truncating or float rounding."""
    message = f"{location} must be a finite, nonnegative integer frame number."
    if isinstance(value, bool) or not isinstance(value, (str, Number, Decimal)):
        raise ValueError(message)
    try:
        number = Decimal(str(value).strip())
    except (InvalidOperation, ValueError):
        raise ValueError(message) from None
    if not number.is_finite() or number < 0 or number != number.to_integral_value():
        raise ValueError(message)
    return int(number)


def _validated_records(table, name, allowed_outcomes):
    """Copy just the evaluation fields; never edit the caller's DataFrame."""
    if not isinstance(table, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame.")
    if not table.columns.is_unique:
        raise ValueError(f"{name} has duplicate column names.")
    missing = [column for column in REQUIRED_COLUMNS if column not in table.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {', '.join(missing)}.")

    records, seen_ids = [], set()
    # Positional order is intentional: index labels may be duplicated or unordered.
    for position, row in enumerate(table.to_dict("records")):
        location = f"{name} row {position}"
        for column in ["shot_id", "video_id"]:
            _validate_identifier(row[column], f"{location} {column}")
        if row["shot_id"] in seen_ids:
            raise ValueError(f"{location} has duplicate shot_id {row['shot_id']!r}.")
        seen_ids.add(row["shot_id"])

        value = row["outcome"]
        outcome = value.strip().lower() if isinstance(value, str) else None
        if outcome == "miss":
            outcome = "missed"
        if outcome not in allowed_outcomes:
            raise ValueError(
                f"{location} has invalid outcome {value!r}; "
                f"expected one of {sorted(allowed_outcomes)} ('miss' also accepted)."
            )
        start = _frame_number(row["start_frame"], f"{location} start_frame")
        end = _frame_number(row["end_frame"], f"{location} end_frame")
        if start > end:
            raise ValueError(f"{location} requires start_frame <= end_frame.")
        records.append({
            "shot_id": row["shot_id"], "video_id": row["video_id"],
            "start_frame": start, "end_frame": end, "outcome": outcome,
            "reason": row.get("reason", ""),
        })
    return records


def evaluate_events(ground_truth, predictions):
    """Return (summary: dict, comparison: DataFrame) without I/O or input mutation.

    Both tables require shot_id, video_id, start_frame, end_frame and outcome.
    Ground truth allows made/missed; predictions also allow unknown. Outcomes
    ignore case/outer whitespace and accept miss as an alias for missed.
    IDs are preserved; video IDs must compare equal, including filename suffixes.

    Positive inclusive overlaps are greedily assigned in descending
    (overlap_frames, ground_truth_position, prediction_position) order.
    Ties therefore prefer later rows. This is the notebook compatibility rule,
    not an optimal assignment or an IoU/minimum-overlap threshold.

    Output order is every ground-truth row, then unused predictions. Missing
    fields are None; rates with a zero denominator are None. Object dtype keeps
    numeric/string IDs and large integer frame values intact beside missing data.
    """
    truth = _validated_records(ground_truth, "ground_truth", {"made", "missed"})
    predicted = _validated_records(predictions, "predictions", {"made", "missed", "unknown"})

    candidates = []
    for gi, actual in enumerate(truth):
        for pi, prediction in enumerate(predicted):
            if actual["video_id"] != prediction["video_id"]:
                continue
            overlap = max(
                0, min(actual["end_frame"], prediction["end_frame"])
                - max(actual["start_frame"], prediction["start_frame"]) + 1,
            )
            if overlap > 0:
                candidates.append((overlap, gi, pi))

    pairs, used_predictions = {}, set()
    for overlap, gi, pi in sorted(candidates, reverse=True):
        if gi not in pairs and pi not in used_predictions:
            pairs[gi] = (pi, overlap)
            used_predictions.add(pi)

    rows = []
    for gi, actual in enumerate(truth):
        entry = {
            "shot_id": actual["shot_id"], "video_id": actual["video_id"],
            "ground_truth": actual["outcome"],
            "ground_truth_start": actual["start_frame"], "ground_truth_end": actual["end_frame"],
            "prediction_id": None, "prediction_start": None, "prediction_end": None,
            "predicted_outcome": "not_detected", "prediction_reason": None,
            "overlap_frames": 0, "evaluation": "not_detected",
        }
        if gi in pairs:
            pi, overlap = pairs[gi]
            prediction = predicted[pi]
            outcome = prediction["outcome"]
            evaluation = (
                "unknown" if outcome == "unknown"
                else "correct" if outcome == actual["outcome"] else "incorrect"
            )
            entry.update({
                "prediction_id": prediction["shot_id"],
                "prediction_start": prediction["start_frame"],
                "prediction_end": prediction["end_frame"],
                "predicted_outcome": outcome, "prediction_reason": prediction["reason"],
                "overlap_frames": overlap, "evaluation": evaluation,
            })
        rows.append(entry)

    for pi, prediction in enumerate(predicted):
        if pi not in used_predictions:
            rows.append({
                "shot_id": None, "video_id": prediction["video_id"], "ground_truth": None,
                "ground_truth_start": None, "ground_truth_end": None,
                "prediction_id": prediction["shot_id"],
                "prediction_start": prediction["start_frame"],
                "prediction_end": prediction["end_frame"],
                "predicted_outcome": prediction["outcome"], "prediction_reason": prediction["reason"],
                "overlap_frames": 0, "evaluation": "false_positive",
            })

    correct = sum(row["evaluation"] == "correct" for row in rows)
    incorrect = sum(row["evaluation"] == "incorrect" for row in rows)
    unknown = sum(row["evaluation"] == "unknown" for row in rows)
    n_gt, n_pred, matched = len(truth), len(predicted), len(pairs)
    resolved = correct + incorrect
    summary = {
        "ground_truth_shots": n_gt, "predictions": n_pred, "matched": matched,
        "correct": correct, "incorrect": incorrect, "unknown": unknown,
        "not_detected": n_gt - matched, "extra_predictions": n_pred - matched,
        "correct_outcome_rate": correct / n_gt if n_gt else None,
        "resolved_accuracy": correct / resolved if resolved else None,
        "shot_detection_precision": matched / n_pred if n_pred else None,
        "shot_detection_recall": matched / n_gt if n_gt else None,
    }
    comparison = pd.DataFrame(rows, columns=COMPARISON_COLUMNS, dtype=object)
    return summary, comparison
