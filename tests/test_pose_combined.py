"""Tests for task 10e: fusion arithmetic and the paired comparison."""
import unittest

import numpy as np

from courtvision.pose import combined, evaluate, fusion


class PairedTests(unittest.TestCase):
    def fold(self, rng, gap):
        clean = rng.normal(size=60)
        faulted = rng.normal(loc=gap, size=60)
        return evaluate.FoldScores("p", np.stack([clean, faulted], axis=1), [("f", 1.0)], np.zeros(60, bool), np.array([], bool))

    def test_one_player_carrying_the_gain_shows_up(self):
        rng = np.random.default_rng(0)
        players = ["a", "b", "c", "d", "e"]
        baseline = {(p, "x"): self.fold(rng, 1.0) for p in players}
        model = {(p, "x"): evaluate.FoldScores("p", baseline[(p, "x")].matrix.copy(), [("f", 1.0)], np.zeros(60, bool), np.array([], bool))
                 for p in players}
        model[("c", "x")].matrix[:, 1] += 3.0
        out = combined.paired_summary(model, baseline, n_bootstrap=50)
        self.assertEqual(out["largest_gain_player"], "c")
        self.assertAlmostEqual(out["difference_without_it"], 0.0)
        self.assertGreater(out["difference"], 0.02)
        self.assertLessEqual(out["ci_shots_and_players"][0], 0.0 + 1e-9)        # resampling players can leave "c" out


class FusionTests(unittest.TestCase):
    def test_z_scores_use_the_mean_and_sd_of_the_leave_one_out_distances(self):
        loo = np.array([1.0, 2.0, 3.0])
        self.assertAlmostEqual(float(fusion.z_scores(4.0, loo)), 2.0)

    def test_the_sd_is_floored_so_a_tight_enrolment_cannot_blow_up(self):
        self.assertAlmostEqual(float(fusion.z_scores(3.0, np.array([2.0, 2.0, 2.0]))), 50.0)

    def test_fused_weights_b2_first(self):
        self.assertEqual(float(fusion.fused(2.0, 4.0, 1.0)), 2.0)
        self.assertEqual(float(fusion.fused(2.0, 4.0, 0.0)), 4.0)
        self.assertEqual(float(fusion.fused(2.0, 4.0, 0.5)), 3.0)

    def test_the_weight_is_the_best_on_validation_and_ties_go_near_equal(self):
        self.assertEqual(fusion.choose_weight(lambda w: -abs(w - 0.3))[0], 0.3)
        self.assertEqual(fusion.choose_weight(lambda w: 1.0)[0], 0.5)


if __name__ == "__main__":
    unittest.main()
