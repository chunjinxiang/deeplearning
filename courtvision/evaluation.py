"""Evaluate manually aligned shot IDs; never infer labels from predictions."""
import csv


def _read_rows(path, label_column, allowed):
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not {"shot_id", label_column}.issubset(reader.fieldnames or []):
            raise ValueError(f"{path} needs shot_id,{label_column} columns.")
        rows = {}
        for row in reader:
            sid, label = row["shot_id"].strip(), row[label_column].strip().lower()
            if not sid or sid in rows or label not in allowed:
                raise ValueError(f"Invalid/duplicate shot ID or label in {path}: {row}")
            rows[sid] = label
        return rows


def evaluate_shots(predictions, ground_truth):
    truth = _read_rows(ground_truth, "ground_truth", {"made", "miss"})
    pred = _read_rows(predictions, "outcome", {"made", "miss", "unknown"})
    if not truth:
        raise ValueError("Ground truth is empty. Annotate real shots before evaluating.")
    labels = ["made", "miss"]
    columns = ["made", "miss", "unknown", "missing"]
    matrix = [[0]*4 for _ in labels]
    for sid, label in truth.items():
        matrix[labels.index(label)][columns.index(pred.get(sid, "missing"))] += 1
    correct = sum(truth[k] == pred.get(k) for k in truth)
    resolved = [k for k in truth if pred.get(k) in labels]
    per_class = {}
    for label in labels:
        tp = sum(truth[k] == label and pred.get(k) == label for k in truth)
        predicted = sum(value == label for value in pred.values())
        actual = sum(value == label for value in truth.values())
        per_class[label] = {"precision": tp/predicted if predicted else None,
                            "recall": tp/actual if actual else None, "support": actual}
        per_class[label]["f1"] = 2*tp/(predicted+actual) if predicted+actual else None
    return {"alignment": "manually verified shot_id; auto-generated order is not event matching",
            "number_of_ground_truth_shots": len(truth), "number_of_predictions": len(pred),
            "accuracy": correct/len(truth),
            "resolved_matched_accuracy": correct/len(resolved) if resolved else None,
            "resolved_coverage": len(resolved)/len(truth),
            "missing_ids": sorted(truth.keys()-pred.keys()),
            "extra_prediction_ids": sorted(pred.keys()-truth.keys()),
            "unknown_predictions": sum(v == "unknown" for v in pred.values()),
            "per_class": per_class, "confusion_matrix": matrix,
            "macro_f1": sum(v["f1"] or 0 for v in per_class.values())/len(labels),
            "confusion_rows": labels, "confusion_columns": columns}
