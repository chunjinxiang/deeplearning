"""Score diagnosis and own-footage evaluation helpers (no footage needed)."""
import json
import unittest

import numpy as np
import pandas as pd

from app.pose import score_eval
from courtvision.pose import live, score_diagnosis


class FakeB2:
    """Distance = the mean absolute x of a window minus the references' mean of the same."""

    @staticmethod
    def score(queries, references):
        return np.abs(np.asarray(queries)[..., 0].mean(axis=(1, 2)) - np.asarray(references)[..., 0].mean()) + 1.0


def windows(values):
    out = np.zeros((len(values), 48, 17, 3))
    out[..., 0] = np.asarray(values, float)[:, None, None]
    return out


class SplitTests(unittest.TestCase):
    def test_the_reserved_test_clips_are_not_in_the_adaptation_shots(self):
        splits = json.loads(score_diagnosis.SPLITS_OWN.read_text(encoding="utf-8"))
        chosen = set(splits["adaptation"]["labelled"]) | set(splits["adaptation"]["mined"])
        self.assertFalse(chosen & set(splits["test"]["shots"]))


class MeasureTests(unittest.TestCase):
    def test_relative_distance_divides_by_the_median_leave_one_out_distance(self):
        references, query = windows([0, 1, 2, 3]), windows([5])
        typical = np.median(live.leave_one_out_distances(FakeB2, references))
        self.assertAlmostEqual(score_diagnosis.relative(FakeB2, references, query)[0], FakeB2.score(query, references)[0] / typical)

    def test_smoothing_lowers_jitter_and_keeps_the_shape(self):
        rng = np.random.default_rng(0)
        x = windows([0.0] * 4)
        x[..., :2] = rng.normal(0, 0.05, x[..., :2].shape)
        smoothed = score_diagnosis.smooth(x)
        self.assertEqual(smoothed.shape, x.shape)
        self.assertLess(score_diagnosis.jitter(smoothed), 0.5 * score_diagnosis.jitter(x))

    def test_bins_count_every_shot_and_report_the_median(self):
        rows = pd.DataFrame({"box_height": [400, 700, 900], "confidence": [0.9, 0.95, 0.99],
                             "spot_distance": [0.01, 0.15, 0.5], "r": [1.0, 2.0, 3.0]})
        bins = score_diagnosis.binned(rows)
        self.assertEqual(sum(b["shots"] for b in bins["box_height"]), 3)
        self.assertEqual(bins["spot_distance"][0]["median_r"], 1.0)

    def test_players_keeps_only_those_with_later_shots_to_score(self):
        table = pd.DataFrame({"recording": ["01"] * 12 + ["02"] * 4, "player": ["red"] * 12 + ["navy"] * 4,
                              "source": ["labelled"] * 16, "seconds": range(16)})
        self.assertEqual(list(score_diagnosis.players(table)), [("01", "red")])


class EvaluationTests(unittest.TestCase):
    calibration = {"norms": {"median": {"slope": 4.0, "midpoint": 0.2, "spread_c": 0},
                             "spread": {"slope": 3.0, "midpoint": 0.1, "spread_c": 1}},
                   "absolute_reference": [{"typical_distance": 2.0}, {"typical_distance": 4.0}]}

    def test_summary(self):
        result = score_eval.summary([0, 50, 100])
        self.assertEqual((result["shots"], result["median"], result["p25"], result["p75"]), (3, 50, 25, 75))

    def test_the_three_normalisations_use_their_own_divisors(self):
        references = windows([0, 1, 2, 3, 4])
        score, stats = score_eval.scorers(FakeB2, references, self.calibration)
        self.assertEqual(set(score), {"spread", "median", "absolute"})
        self.assertAlmostEqual(float(score["median"](10.0)), live.calibrated(10.0 / stats["median"], (4.0, 0.2)))
        self.assertAlmostEqual(float(score["spread"](10.0)), live.calibrated(10.0 / live.denominator(stats, 1), (3.0, 0.1)))
        self.assertAlmostEqual(float(score["absolute"](10.0)), live.calibrated(10.0 / 3.0, (4.0, 0.2)))

    def test_the_scripted_reviewer_drops_a_planted_outlier(self):
        kept = score_eval.enrol(FakeB2, windows([0, 0.1, 0.2, 0.1, 0.2, 0.1, 50]))
        self.assertNotIn(6, kept)
        self.assertEqual(len(kept), 6)


if __name__ == "__main__":
    unittest.main()
