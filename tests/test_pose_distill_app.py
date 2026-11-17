"""Tests for task 12 in the app: the decision rule and the planned replay runs."""
import unittest

from app.pose import distill_eval
from app.pose import replay as replay_test


def trackid_row(pck, low, high):
    return {"mean_of_subsets": {"pck_0.1": pck, "pck_0.1_difference": (low + high) / 2, "pck_0.1_difference_ci": [low, high],
                                "pck_0.1_difference_ci_blocks": [low - 0.05, high + 0.05]}}


def runs(matched, fps=30.0):
    return [{"matched": m, "processed_fps": fps, "labelled_shots": 21} for m in matched]


class RuleTests(unittest.TestCase):
    def test_all_three_checks_pass(self):
        self.assertTrue(distill_eval.rule(trackid_row(0.4, 0.2, 0.3), runs([9, 10, 11]), runs([5, 5, 6]))["qualifies"])

    def test_ci_touching_zero_fails(self):
        row = distill_eval.rule(trackid_row(0.4, 0.0, 0.3), runs([9, 10, 11]), runs([5, 5, 6]))
        self.assertFalse(row["pck_passes"])
        self.assertFalse(row["qualifies"])

    def test_equal_recall_fails(self):
        row = distill_eval.rule(trackid_row(0.4, 0.2, 0.3), runs([5, 5, 6]), runs([5, 5, 6]))
        self.assertFalse(row["recall_passes"])
        self.assertFalse(row["qualifies"])

    def test_recall_uses_the_median_of_the_repeats(self):
        row = distill_eval.rule(trackid_row(0.4, 0.2, 0.3), runs([5, 5, 21]), runs([5, 5, 5]))
        self.assertFalse(row["recall_passes"])

    def test_slow_student_fails(self):
        row = distill_eval.rule(trackid_row(0.4, 0.2, 0.3), runs([9, 10, 11], fps=24.9), runs([5, 5, 6]))
        self.assertFalse(row["fps_passes"])
        self.assertFalse(row["qualifies"])

    def test_exactly_25_fps_passes(self):
        self.assertTrue(distill_eval.rule(trackid_row(0.4, 0.2, 0.3), runs([9, 10, 11], fps=25.0), runs([5, 5, 6]))["fps_passes"])

    def test_block_interval_does_not_decide(self):
        row = distill_eval.rule(trackid_row(0.4, 0.01, 0.3), runs([9, 10, 11]), runs([5, 5, 6]))
        self.assertLess(row["pck_ci_blocks"][0], 0)
        self.assertTrue(row["qualifies"])

    def test_higher_pck_wins_when_both_qualify(self):
        checks = {"own": {"qualifies": True, "pck": 0.4}, "own+trackid": {"qualifies": True, "pck": 0.5}}
        self.assertEqual(distill_eval.choose(checks), "own+trackid")

    def test_only_qualifying_students_are_chosen(self):
        checks = {"own": {"qualifies": True, "pck": 0.4}, "own+trackid": {"qualifies": False, "pck": 0.5}}
        self.assertEqual(distill_eval.choose(checks), "own")

    def test_nothing_chosen_when_none_qualifies(self):
        self.assertIsNone(distill_eval.choose({"own": {"qualifies": False, "pck": 0.4}}))


class PairedShotTests(unittest.TestCase):
    def test_counts_only_shots_that_differ(self):
        row = distill_eval.paired_shots({"missed_shots": ["a", "b"]}, {"missed_shots": ["a", "c", "d", "e", "f", "g", "h"]})
        self.assertEqual(row["only_mine"], ["c", "d", "e", "f", "g", "h"])
        self.assertEqual(row["only_other"], ["b"])
        self.assertAlmostEqual(row["exact_p"], 0.125)

    def test_identical_runs(self):
        self.assertEqual(distill_eval.paired_shots({"missed_shots": ["a"]}, {"missed_shots": ["a"]})["exact_p"], 1.0)


class PlannedRunTests(unittest.TestCase):
    def setUp(self):
        self.runs = distill_eval.planned_runs()

    def test_keys_are_unique(self):
        keys = [run[0] for run in self.runs]
        self.assertEqual(len(keys), len(set(keys)))

    def test_rule_runs_are_repeated_for_every_lite_model(self):
        for label in ("stock", "own", "own+trackid"):
            repeats = [r for r in self.runs if r[1] == label and r[3] == 960 and r[4] == "click" and r[5] == "1080p"]
            self.assertEqual(len(repeats), distill_eval.RULE_REPEATS)

    def test_stock_rows_stay_stock_now_that_lite_is_the_student(self):
        self.assertEqual({r[2] for r in self.runs if r[1] == "stock"}, {"lite-stock"})
        self.assertIsNone(distill_eval.weights_of("stock"))
        self.assertTrue(all(replay_test.RUNS[key][0] == "lite-stock" for key in replay_test.RUNS if key.startswith("lite")))

    def test_every_run_is_at_1080p(self):
        self.assertEqual({r[5] for r in self.runs}, {"1080p"})

    def test_stock_lite_is_rerun_at_both_input_sizes(self):
        self.assertEqual({r[3] for r in self.runs if r[1] == "stock"}, {640, 960})


if __name__ == "__main__":
    unittest.main()
