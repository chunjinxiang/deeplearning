"""Synthetic cases test software; optional supplied CSVs test baseline compatibility."""

import hashlib
import io
from pathlib import Path
import subprocess
import sys
import unittest
import zipfile

import pandas as pd
from pandas.testing import assert_frame_equal

from courtvision.event_evaluation import evaluate_events


ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ["shot_id", "video_id", "start_frame", "end_frame", "outcome"]
COMPARISON = [
    "shot_id", "video_id", "ground_truth", "ground_truth_start", "ground_truth_end",
    "prediction_id", "prediction_start", "prediction_end", "predicted_outcome",
    "prediction_reason", "overlap_frames", "evaluation",
]
SUMMARY = [
    "ground_truth_shots", "predictions", "matched", "correct", "incorrect", "unknown",
    "not_detected", "extra_predictions", "correct_outcome_rate", "resolved_accuracy",
    "shot_detection_precision", "shot_detection_recall",
]


def events(*rows):
    return pd.DataFrame(rows, columns=REQUIRED)


class EventEvaluationTests(unittest.TestCase):
    def test_correct_makes_and_misses(self):
        gt = events(("g1", "v", 0, 10, "made"), ("g2", "v", 20, 30, "missed"))
        pred = events(("p1", "v", 2, 11, "made"), ("p2", "v", 19, 25, "miss"))
        summary, comparison = evaluate_events(gt, pred)
        self.assertEqual(list(summary), SUMMARY)
        self.assertEqual(list(comparison), COMPARISON)
        self.assertEqual(summary, dict(
            ground_truth_shots=2, predictions=2, matched=2, correct=2, incorrect=0,
            unknown=0, not_detected=0, extra_predictions=0, correct_outcome_rate=1.,
            resolved_accuracy=1., shot_detection_precision=1., shot_detection_recall=1.,
        ))
        self.assertEqual(comparison["overlap_frames"].tolist(), [9, 6])
        self.assertEqual(comparison["prediction_reason"].tolist(), ["", ""])

    def test_all_categories_and_distinct_denominators(self):
        gt = events(("a", "v", 0, 3, "made"), ("b", "v", 10, 13, "miss"),
                    ("c", "v", 20, 23, "made"), ("d", "v", 30, 33, "missed"))
        pred = events(("p1", "v", 0, 3, "made"), ("p2", "v", 10, 13, "made"),
                      ("p3", "v", 20, 23, "unknown"), ("p4", "v", 40, 43, "unknown"),
                      ("p5", "v", 50, 53, "missed"))
        summary, comparison = evaluate_events(gt, pred)
        self.assertEqual(summary, dict(
            ground_truth_shots=4, predictions=5, matched=3, correct=1, incorrect=1,
            unknown=1, not_detected=1, extra_predictions=2, correct_outcome_rate=.25,
            resolved_accuracy=.5, shot_detection_precision=.6, shot_detection_recall=.75,
        ))
        self.assertEqual(comparison["evaluation"].tolist(),
                         ["correct", "incorrect", "unknown", "not_detected", "false_positive", "false_positive"])
        self.assertEqual(comparison.loc[3, "predicted_outcome"], "not_detected")
        self.assertTrue(comparison.loc[3, ["prediction_id", "prediction_start",
                                          "prediction_end", "prediction_reason"]].isna().all())
        self.assertTrue(comparison.loc[4, ["shot_id", "ground_truth",
                                          "ground_truth_start", "ground_truth_end"]].isna().all())
        self.assertEqual(comparison.loc[4, "video_id"], "v")
        self.assertEqual(comparison["overlap_frames"].tolist(), [4, 4, 4, 0, 0, 0])

    def test_duplicate_events_compete_without_reusing_truth(self):
        gt = events(("g", "v", 0, 10, "made"))
        pred = events(("short", "v", 5, 10, "miss"), ("long", "v", 0, 10, "made"))
        summary, comparison = evaluate_events(gt, pred)
        self.assertEqual(comparison["prediction_id"].tolist(), ["long", "short"])
        self.assertEqual(summary["correct"], 1)
        self.assertEqual(summary["extra_predictions"], 1)

    def test_one_prediction_overlapping_multiple_attempts(self):
        gt = events(("g1", "v", 0, 2, "made"), ("g2", "v", 3, 9, "miss"))
        pred = events(("p", "v", 0, 9, "miss"))
        summary, comparison = evaluate_events(gt, pred)
        self.assertEqual(summary["matched"], 1)
        self.assertEqual(comparison["evaluation"].tolist(), ["not_detected", "correct"])
        self.assertEqual(comparison.loc[1, "overlap_frames"], 7)

    def test_greedy_matching_is_not_replaced_with_optimal_assignment(self):
        gt = events(("g1", "v", 0, 9, "made"), ("g2", "v", 10, 14, "made"))
        pred = events(("wide", "v", 0, 14, "made"), ("narrow", "v", 0, 8, "made"))
        summary, comparison = evaluate_events(gt, pred)
        # Greedy consumes g1/wide (10 frames); a maximum-cardinality algorithm
        # would instead choose g1/narrow and g2/wide, changing notebook behavior.
        self.assertEqual(summary["matched"], 1)
        self.assertEqual(comparison.loc[0, "prediction_id"], "wide")
        self.assertEqual(comparison["evaluation"].tolist(), ["correct", "not_detected", "false_positive"])

    def test_identical_ranges_in_different_videos_do_not_match(self):
        gt = events(("same-id", "a.mp4", 0, 10, "made"))
        pred = events(("same-id", "b.mp4", 0, 10, "made"))
        summary, _ = evaluate_events(gt, pred)
        self.assertEqual(summary["matched"], 0)
        self.assertEqual(summary["not_detected"], 1)
        self.assertEqual(summary["extra_predictions"], 1)

    def test_ids_do_not_control_matching(self):
        gt = events(("A", "v", 0, 10, "made"), ("B", "v", 20, 30, "miss"))
        pred = events(("B", "v", 0, 10, "made"), ("A", "v", 20, 30, "miss"))
        _, comparison = evaluate_events(gt, pred)
        self.assertEqual(comparison["prediction_id"].tolist(), ["B", "A"])
        self.assertEqual(comparison["evaluation"].tolist(), ["correct", "correct"])

    def test_inclusive_one_frame_overlap_and_adjacent_nonoverlap(self):
        gt = events(("g", "v", 0, 10, "made"))
        pred = events(("touch", "v", 10, 20, "made"), ("next", "v", 11, 20, "made"))
        summary, comparison = evaluate_events(gt, pred)
        self.assertEqual(summary["matched"], 1)
        self.assertEqual(comparison.loc[0, "overlap_frames"], 1)
        self.assertEqual(comparison.loc[0, "prediction_id"], "touch")
        single = events(("p", "v", 0, 0, "made"))
        self.assertEqual(evaluate_events(events(("g", "v", 0, 0, "made")), single)[0]["correct"], 1)

    def test_ties_use_descending_positions_not_indices_or_outcomes(self):
        gt = events(("g1", "v", 0, 9, "made"), ("g2", "v", 0, 9, "miss"))
        pred = events(("p1", "v", 0, 9, "miss"), ("p2", "v", 0, 9, "made"))
        gt.index = [900, -100]
        pred.index = ["z", "a"]
        summary, comparison = evaluate_events(gt, pred)
        self.assertEqual(comparison["prediction_id"].tolist(), ["p1", "p2"])
        self.assertEqual(summary["incorrect"], 2)  # Never optimize for correct labels.
        _, with_one_prediction = evaluate_events(gt, pred.iloc[:1])
        self.assertEqual(with_one_prediction["evaluation"].tolist(), ["not_detected", "correct"])
        _, with_one_truth = evaluate_events(gt.iloc[:1], pred)
        self.assertEqual(with_one_truth["prediction_id"].tolist(), ["p2", "p1"])

    def test_duplicate_dataframe_index_labels_are_supported(self):
        gt = events(("g1", "v", 0, 1, "made"), ("g2", "v", 5, 6, "miss"))
        pred = events(("p2", "v", 5, 6, "miss"), ("p1", "v", 0, 1, "made"))
        gt.index = [1, 1]
        pred.index = ["same", "same"]
        summary, comparison = evaluate_events(gt, pred)
        self.assertEqual(summary["correct"], 2)
        self.assertEqual(comparison["shot_id"].tolist(), ["g1", "g2"])
        self.assertEqual(comparison["prediction_id"].tolist(), ["p1", "p2"])

    def test_extra_predictions_retain_original_order(self):
        gt = events(("g", "v", 10, 20, "made"))
        pred = events(("late", "v", 30, 40, "made"), ("match", "v", 10, 20, "made"),
                      ("early", "v", 0, 9, "unknown"))
        _, comparison = evaluate_events(gt, pred)
        self.assertEqual(comparison["prediction_id"].tolist(), ["match", "late", "early"])

    def test_normalization_and_optional_reason(self):
        gt = events(("g", "v", 0, 3, "  MISSED\t"))
        pred = events(("p", "v", 0, 3, "\nMiSs "))
        pred["reason"] = "original reason"
        _, comparison = evaluate_events(gt, pred)
        self.assertEqual(comparison.loc[0, "ground_truth"], "missed")
        self.assertEqual(comparison.loc[0, "predicted_outcome"], "missed")
        self.assertEqual(comparison.loc[0, "prediction_reason"], "original reason")

    def test_identifiers_preserved_without_float_coercion(self):
        large_id = 2**60 + 1
        gt = events((large_id, " v.mp4 ", 0, 1, "made"), ("001", "v", 5, 6, "miss"))
        pred = events((" p ", " v.mp4 ", 0, 1, "made"), (7, "other", 0, 1, "made"))
        _, comparison = evaluate_events(gt, pred)
        self.assertEqual(comparison.loc[0, "shot_id"], large_id)
        self.assertEqual(comparison.loc[1, "shot_id"], "001")
        self.assertEqual(comparison.loc[0, "prediction_id"], " p ")
        self.assertEqual(comparison.loc[0, "video_id"], " v.mp4 ")
        self.assertEqual(comparison.loc[2, "prediction_id"], 7)

    def test_integer_valued_frames_and_large_integers(self):
        gt = events(("g", "v", "10", "12.0", "made"))
        pred = events(("p", "v", 10.0, "1.2e1", "made"))
        self.assertEqual(evaluate_events(gt, pred)[1].loc[0, "overlap_frames"], 3)
        large = 2**60 + 1
        gt = events(("g", "v", large, large+2, "made"))
        pred = events(("p", "v", large+1, large+3, "made"))
        _, comparison = evaluate_events(gt, pred)
        self.assertEqual(comparison.loc[0, "overlap_frames"], 2)
        self.assertEqual(comparison.loc[0, "ground_truth_start"], large)

    def test_inputs_remain_unchanged_with_extra_columns(self):
        gt = events(("g", "v", "0", 1., " MADE "))
        pred = events(("p", "v", 0, "1", " Made "))
        gt.index = [55]
        pred.index = ["unusual"]
        gt["notes"] = [{"review": "keep"}]
        pred["reason"] = None
        pred["confidence"] = .8
        gt_before, pred_before = gt.copy(deep=True), pred.copy(deep=True)
        evaluate_events(gt, pred)
        assert_frame_equal(gt, gt_before)
        assert_frame_equal(pred, pred_before)

    def test_invalid_columns_and_non_dataframe_inputs(self):
        valid = events(("g", "v", 0, 1, "made"))
        for side in [0, 1]:
            for column in REQUIRED:
                with self.subTest(side=side, column=column):
                    inputs = [valid, valid]
                    inputs[side] = valid.drop(columns=column)
                    with self.assertRaisesRegex(ValueError, "missing required columns"):
                        evaluate_events(*inputs)
            inputs = [valid, valid]
            inputs[side] = pd.concat([valid, valid[["shot_id"]]], axis=1)
            with self.assertRaisesRegex(ValueError, "duplicate column"):
                evaluate_events(*inputs)
            inputs[side] = []
            with self.assertRaisesRegex(TypeError, "pandas DataFrame"):
                evaluate_events(*inputs)

    def test_invalid_and_duplicate_identifiers(self):
        valid = events(("g", "v", 0, 1, "made"))
        for side in [0, 1]:
            for column in ["shot_id", "video_id"]:
                for value in ["", " \t", None, pd.NA, float("nan"), ["not", "scalar"]]:
                    with self.subTest(side=side, column=column, value=value):
                        bad = valid.copy()
                        bad[column] = pd.Series([value], dtype=object)
                        inputs = [valid, valid]
                        inputs[side] = bad
                        with self.assertRaisesRegex(ValueError, "identifier"):
                            evaluate_events(*inputs)
            inputs = [valid, valid]
            inputs[side] = events(("duplicate", "a", 0, 1, "made"), ("duplicate", "b", 0, 1, "made"))
            with self.assertRaisesRegex(ValueError, "duplicate shot_id"):
                evaluate_events(*inputs)

    def test_invalid_labels_are_not_silently_guessed(self):
        valid = events(("g", "v", 0, 1, "made"))
        for side in [0, 1]:
            values = ["", " \t", None, pd.NA, 1, "misses", "not_detected", "false_positive"]
            if side == 0:
                values.append("unknown")
            for value in values:
                with self.subTest(side=side, value=value):
                    bad = valid.copy()
                    bad["outcome"] = pd.Series([value], dtype=object)
                    inputs = [valid, valid]
                    inputs[side] = bad
                    with self.assertRaisesRegex(ValueError, "invalid outcome"):
                        evaluate_events(*inputs)

    def test_invalid_frames_rejected_without_mutation(self):
        valid = events(("g", "v", 0, 10, "made"))
        bad_values = [-1, 1.5, "1.1", "", "abc", None, pd.NA, float("nan"),
                      float("inf"), float("-inf"), True, False, complex(1, 0)]
        for side in [0, 1]:
            for column in ["start_frame", "end_frame"]:
                for value in bad_values:
                    with self.subTest(side=side, column=column, value=value):
                        bad = valid.copy()
                        bad[column] = pd.Series([value], dtype=object)
                        original = bad.copy(deep=True)
                        inputs = [valid, valid]
                        inputs[side] = bad
                        with self.assertRaisesRegex(ValueError, "frame"):
                            evaluate_events(*inputs)
                        assert_frame_equal(bad, original)
            inputs = [valid, valid]
            inputs[side] = events(("g", "v", 20, 10, "made"))
            with self.assertRaisesRegex(ValueError, "start_frame <= end_frame"):
                evaluate_events(*inputs)

    def test_both_inputs_empty(self):
        summary, comparison = evaluate_events(events(), events())
        self.assertEqual(list(comparison), COMPARISON)
        self.assertTrue(comparison.empty)
        self.assertTrue(all(summary[key] == 0 for key in SUMMARY[:8]))
        self.assertTrue(all(summary[key] is None for key in SUMMARY[8:]))

    def test_empty_predictions(self):
        gt = events(("g", "v", 0, 1, "made"))
        summary, comparison = evaluate_events(gt, events())
        self.assertEqual(summary["not_detected"], 1)
        self.assertEqual(summary["correct_outcome_rate"], 0.)
        self.assertEqual(summary["shot_detection_recall"], 0.)
        self.assertIsNone(summary["resolved_accuracy"])
        self.assertIsNone(summary["shot_detection_precision"])
        self.assertEqual(comparison.loc[0, "evaluation"], "not_detected")

    def test_empty_ground_truth(self):
        pred = events(("p", "v", 0, 1, "unknown"))
        summary, comparison = evaluate_events(events(), pred)
        self.assertEqual(summary["extra_predictions"], 1)
        self.assertEqual(summary["unknown"], 0)  # Only matched unknowns count.
        self.assertEqual(summary["shot_detection_precision"], 0.)
        self.assertIsNone(summary["correct_outcome_rate"])
        self.assertIsNone(summary["resolved_accuracy"])
        self.assertIsNone(summary["shot_detection_recall"])
        self.assertEqual(comparison.loc[0, "evaluation"], "false_positive")

    def test_all_matched_predictions_unknown(self):
        summary, _ = evaluate_events(events(("g", "v", 0, 1, "made")),
                                     events(("p", "v", 0, 1, " UNKNOWN ")))
        self.assertEqual(summary["unknown"], 1)
        self.assertEqual(summary["correct_outcome_rate"], 0.)
        self.assertEqual(summary["shot_detection_recall"], 1.)
        self.assertIsNone(summary["resolved_accuracy"])

    def test_import_does_not_load_scoring_or_ml_dependencies(self):
        script = """
import sys
from courtvision.event_evaluation import evaluate_events
for name in ['torch', 'cv2', 'ultralytics', 'courtvision.core', 'courtvision.pipeline']:
    assert name not in sys.modules, name
"""
        result = subprocess.run([sys.executable, "-B", "-c", script], cwd=ROOT,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


class BaselineIntegrationTests(unittest.TestCase):
    """Use supplied baseline CSVs, including the supplied ZIP, without extraction."""

    def load_baseline(self):
        gt_path = ROOT / "data/fixed_camera/shot_ground_truth.csv"
        names = ["my_basketball_video", "3pthrows_indoors_ground_1"]
        paths = [ROOT / "outputs/custom_yolo_full_video" / name / "shots.csv" for name in names]
        archive_path = ROOT / "outputs/custom_yolo_full_video.zip"
        if not gt_path.is_file():
            self.skipTest(f"Baseline ground truth unavailable: {gt_path}")
        read_options = {"dtype": {"shot_id": str, "video_id": str}}
        truth = pd.read_csv(gt_path, **read_options)
        if all(path.is_file() for path in paths):
            tables = [pd.read_csv(path, **read_options) for path in paths]
            source = "extracted baseline CSVs"
        elif archive_path.is_file():
            # Read both predictions from one source, never mix experiments with ZIP rows.
            with zipfile.ZipFile(archive_path) as archive:
                members = [f"custom_yolo_full_video/{name}/shots.csv" for name in names]
                missing = [member for member in members if member not in archive.namelist()]
                if missing:
                    self.skipTest(f"Baseline ZIP missing CSV members: {missing}")
                tables = [pd.read_csv(io.BytesIO(archive.read(member)), **read_options) for member in members]
            source = "supplied outputs/custom_yolo_full_video.zip (read in memory)"
        else:
            missing = [str(path.relative_to(ROOT)) for path in paths if not path.is_file()]
            self.skipTest(f"Baseline predictions unavailable: {missing}; supplied ZIP also absent.")
        predictions = pd.concat(tables, ignore_index=True)
        return truth, predictions, source

    def test_supplied_baseline_counts_rates_and_confusion(self):
        truth, predictions, source = self.load_baseline()
        before_gt, before_predictions = truth.copy(deep=True), predictions.copy(deep=True)
        summary, comparison = evaluate_events(truth, predictions)
        self.assertEqual(summary, dict(
            ground_truth_shots=37, predictions=37, matched=37, correct=32, incorrect=4,
            unknown=1, not_detected=0, extra_predictions=0, correct_outcome_rate=32/37,
            resolved_accuracy=32/36, shot_detection_precision=1., shot_detection_recall=1.,
        ))
        matrix = pd.crosstab(comparison["ground_truth"], comparison["predicted_outcome"]).reindex(
            index=["made", "missed"], columns=["made", "missed", "unknown"], fill_value=0)
        self.assertEqual(matrix.values.tolist(), [[27, 3, 0], [1, 5, 1]])
        self.assertEqual(comparison["ground_truth"].value_counts().to_dict(), {"made": 30, "missed": 7})
        assert_frame_equal(truth, before_gt)
        assert_frame_equal(predictions, before_predictions)
        print(f"\nBaseline verified from {source}: 37 matched, 32 correct, 4 incorrect, 1 unknown.")

    def test_original_comparison_prediction_ids_if_available(self):
        path = ROOT / "outputs/shot_evaluation/shot_by_shot_comparison.csv"
        if not path.is_file():
            self.skipTest("Original shot_by_shot_comparison.csv not supplied; ID alignment cross-check skipped.")
        truth, predictions, _ = self.load_baseline()
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        original = pd.read_csv(path, dtype={"shot_id": str, "prediction_id": str, "video_id": str})
        _, comparison = evaluate_events(truth, predictions)
        columns = ["shot_id", "video_id", "prediction_id"]
        assert_frame_equal(comparison[columns].reset_index(drop=True),
                           original[columns].reset_index(drop=True), check_dtype=False)
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), before)


if __name__ == "__main__":
    unittest.main()
