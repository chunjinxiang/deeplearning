"""Tests for task 10g: the upper-body features, the fixed weights and the decision rule."""
import unittest

import numpy as np
import pandas as pd

from app.pose import live_demo
from courtvision.pose import baselines, fusion, live, upper, upper_eval


def windows(count=6, seed=0):
    """Random windows [count, 48, 17, 3] with every joint visible."""
    values = np.random.default_rng(seed).normal(size=(count, 48, 17, 3))
    values[..., 2] = 1.0
    return values


class FeatureTests(unittest.TestCase):
    def test_all_joints_with_no_recentring_is_exactly_b2(self):
        x = windows()
        part = upper.BodyPart("test", list(range(17)))
        np.testing.assert_array_equal(part.features(x), baselines.PCAMahalanobis().features(x))

    def test_upper_body_has_672_features(self):
        self.assertEqual(upper.upper_part().features(windows()).shape, (6, 672))

    def test_lower_body_keeps_the_window_centre(self):
        x = windows()
        np.testing.assert_array_equal(upper.lower_part().features(x)[0, :2], x[0, 0, 11, :2])

    def test_centring_every_frame_removes_a_jump(self):
        x = windows()
        jumped = x.copy()
        jumped[..., 1] += np.sin(np.linspace(0, 3, 48))[None, :, None]
        np.testing.assert_allclose(upper.upper_part().features(jumped), upper.upper_part().features(x))

    def test_centring_once_keeps_a_jump(self):
        x = windows()
        jumped = x.copy()
        jumped[..., 1] += np.sin(np.linspace(0, 3, 48))[None, :, None]
        self.assertGreater(np.abs(upper.upper_release_part().features(jumped) - upper.upper_release_part().features(x)).max(), 0.5)

    def test_a_step_of_the_whole_body_is_removed_too(self):
        x = windows()
        stepped = x.copy()
        stepped[..., 0] += np.linspace(0, 2, 48)[None, :, None]
        np.testing.assert_allclose(upper.upper_part().features(stepped), upper.upper_part().features(x))

    def test_an_arm_fault_survives_centring(self):
        x = windows()
        faulted = x.copy()
        faulted[:, 30:, 8, 0] += 0.5
        self.assertGreater(np.abs(upper.upper_part().features(faulted) - upper.upper_part().features(x)).max(), 0.4)

    def test_a_missing_shoulder_uses_the_other_one(self):
        x = windows(1)
        x[:, 5, 5, 2] = 0.0
        centres = upper.shoulder_centres(x)
        np.testing.assert_allclose(centres[0, 5], x[0, 5, 6, :2])

    def test_a_frame_with_no_shoulders_uses_the_shots_median(self):
        x = windows(1)
        x[:, 5, [5, 6], 2] = 0.0
        self.assertTrue(np.isfinite(upper.shoulder_centres(x)).all())

    def test_invisible_joints_stay_at_zero(self):
        x = windows(1)
        x[0, 3, 7, 2] = 0.0
        self.assertTrue((upper.part_coordinates(x, upper.UPPER_JOINTS, "frame")[0, 3, 3] == 0).all())

    def test_nan_stays_out_of_the_features(self):
        x = windows()
        x[0, 4, 9, :2] = np.nan
        self.assertTrue(np.isfinite(upper.upper_part().features(x)).all())

    def test_the_tokens_are_the_upper_h36m_joints(self):
        from courtvision.pose import motionbert
        names = [motionbert.H36M_NAMES[token] for token in upper.UPPER_TOKENS]
        self.assertEqual(names, ["neck", "nose", "head", "left shoulder", "left elbow", "left wrist", "right shoulder", "right elbow", "right wrist"])
        self.assertTrue(all(motionbert.COCO_FROM_H36M[joint] in upper.UPPER_TOKENS for joint in upper.UPPER_JOINTS))


class Fake:
    """A scorer with fixed distances."""
    parameters = 1

    def __init__(self, distances, loo):
        self.distances, self.loo = np.array(distances, float), loo

    def fit(self, *_, **__):
        return self

    def score(self, queries, references):
        return self.distances if len(queries) > 1 else np.array([self.loo.pop(0)])


class WeightTests(unittest.TestCase):
    def pair(self):
        return upper.Parts("test", Fake([1, 2, 3], [0.0, 1.0, 2.0]), Fake([3, 2, 1], [1.0, 2.0, 3.0]))

    def test_the_weights_are_applied_to_z_scores(self):
        scorer = upper.FixedWeight(self.pair(), 0.8)
        scorer.fit(np.zeros((1, 1)), pd.DataFrame({"participant": ["P1"]}))
        first, second = fusion.z_scores([1, 2, 3], [0, 1, 2]), fusion.z_scores([3, 2, 1], [1, 2, 3])
        np.testing.assert_allclose(scorer.score(np.zeros((3, 1)), np.zeros((3, 1))), 0.8 * first + 0.2 * second)

    def test_a_fit_needs_no_validation_player(self):
        pair = self.pair()
        pair.fit(np.zeros((1, 1)), pd.DataFrame({"participant": ["P1"]}))
        self.assertEqual(pair.key, (("P1",), ()))

    def test_the_weight_is_not_searched(self):
        scorer = upper.FixedWeight(self.pair(), 0.6)
        scorer.fit(np.zeros((1, 1)), pd.DataFrame({"participant": ["P1"]}))
        self.assertEqual(scorer.weight, 0.6)

    def test_names_differ_by_weight(self):
        self.assertEqual(upper.FixedWeight(self.pair(), 0.8).name, "test-0.8")

    def test_full_weight_on_upper_keeps_the_order_of_shots(self):
        distances = np.array([1.0, 5.0, 3.0])
        scorer = fusion.fused(fusion.z_scores(distances, [1.0, 2.0, 3.0]), np.zeros(3), 1.0)
        self.assertEqual(list(np.argsort(scorer)), list(np.argsort(distances)))

    def test_each_variant_has_a_maker(self):
        for key in ("a", "a-release", "lower"):
            self.assertEqual(upper.maker(key, {})().name, upper_eval.NAMES[key])


class NoiseTests(unittest.TestCase):
    def test_noise_touches_coordinates_only(self):
        protocol = upper_eval.evaluate.Protocol("P", "fixed", windows(3), windows(4, 1), None)
        changed = upper_eval.noisy(protocol, 0.01)
        np.testing.assert_array_equal(changed.queries[..., 2], protocol.queries[..., 2])
        self.assertGreater(np.abs(changed.queries[..., :2] - protocol.queries[..., :2]).max(), 0)
        self.assertLess(np.abs(changed.references - protocol.references).max(), 0.1)

    def test_no_noise_returns_the_same_protocol(self):
        protocol = upper_eval.evaluate.Protocol("P", "fixed", windows(3), windows(4, 1), None)
        self.assertIs(upper_eval.noisy(protocol, 0.0), protocol)

    def test_noisy_variants_cannot_qualify(self):
        self.assertNotIn("a-noise", upper_eval.ELIGIBLE)
        self.assertNotIn("b-noise", upper_eval.ELIGIBLE)

    def test_the_noise_variant_has_its_own_name(self):
        self.assertEqual(upper.maker("a-noise", {})().name, upper_eval.NAMES["a-noise"])
        self.assertEqual(upper.maker("b-noise", {})().name, upper_eval.NAMES["b-noise"])


class LiveScorerTests(unittest.TestCase):
    def setUp(self):
        base = windows(1, 3)
        self.references = base + np.random.default_rng(6).normal(0, 0.05, (10, 48, 17, 3)) * np.array([1.0, 1.0, 0.0])
        self.base = base[0]
        self.score_model = upper.upper_part(5).fit(windows(40, 1), None)
        self.other = baselines.PCAMahalanobis(5).fit(windows(40, 2), None)
        self.legs = upper.lower_part(5).fit(windows(40, 4), None)

    def scorer(self, **options):
        return live.FormScorer(self.references, self.score_model, calibration=None, **options)

    def test_without_legs_the_card_has_no_legs_bar(self):
        self.assertNotIn("legs", self.scorer().score(windows(1, 5)[0]))

    def test_the_legs_bar_is_0_to_100(self):
        self.assertTrue(0 <= self.scorer(legs=self.legs).score(windows(1, 5)[0])["legs"] <= 100)

    def test_identity_stays_on_its_own_model(self):
        query = windows(1, 5)[0]
        scorer = self.scorer(identity=self.other)
        expected = self.other.score(query[None], self.references)[0] / np.median(live.leave_one_out_distances(self.other, self.references))
        self.assertAlmostEqual(scorer.relative_distance(query), expected)

    def test_with_one_model_identity_is_that_model(self):
        query = windows(1, 5)[0]
        scorer = self.scorer()
        self.assertAlmostEqual(scorer.relative_distance(query), scorer.score(query)["relative_distance"])

    def test_a_larger_leg_deviation_gives_way_to_a_clear_arm_one(self):
        z = np.zeros((4, 17))
        z[2, 13], z[2, 8] = 3.0, 2.0
        self.assertEqual(live.top_cell(z), (2, 13))
        self.assertEqual(live.top_cell(z, upper_focus=True), (2, 8))

    def test_a_leg_deviation_twice_as_large_is_still_named(self):
        z = np.zeros((4, 17))
        z[1, 15], z[2, 8] = 4.2, 2.0
        self.assertEqual(live.top_cell(z, upper_focus=True), (1, 15))


class LegsBarTests(unittest.TestCase):
    CARD = {"phases": {"load": 50.0}, "legs": 0.0}

    def test_the_legs_bar_is_hidden_by_default(self):
        self.assertEqual(list(live_demo.bars_of(self.CARD)), ["load"])

    def test_the_flag_shows_it(self):
        self.assertEqual(list(live_demo.bars_of(self.CARD, show_legs=True)), ["load", "legs"])

    def test_the_flag_is_safe_with_b2(self):
        self.assertEqual(list(live_demo.bars_of({"phases": {"load": 50.0}}, show_legs=True)), ["load"])


class RuleTests(unittest.TestCase):
    B2_NON_KNEE = 0.7792

    @staticmethod
    def own(auc, low, gain=None):
        return {"auc": auc, "difference": gain if gain is not None else auc - 0.537, "ci": [low, low + 0.1]}

    def test_passing_both_parts_qualifies(self):
        self.assertTrue(upper_eval.check(self.own(0.60, 0.01), 0.77, self.B2_NON_KNEE)["qualifies"])

    def test_a_gain_below_005_fails(self):
        row = upper_eval.check(self.own(0.58, 0.01), 0.77, self.B2_NON_KNEE)
        self.assertFalse(row["own_passes"])

    def test_a_ci_touching_zero_fails(self):
        self.assertFalse(upper_eval.check(self.own(0.60, 0.0), 0.77, self.B2_NON_KNEE)["own_passes"])

    def test_a_gain_of_exactly_005_passes(self):
        self.assertTrue(upper_eval.check(self.own(0.60, 0.01, gain=0.05), 0.77, self.B2_NON_KNEE)["own_passes"])

    def test_losing_more_than_002_on_spl_fails(self):
        row = upper_eval.check(self.own(0.60, 0.01), 0.75, self.B2_NON_KNEE)
        self.assertFalse(row["spl_passes"])
        self.assertFalse(row["qualifies"])

    def test_the_knee_fault_is_left_out(self):
        row = {"random": {"elbow_flare": 0.8, "guide_hand_push": 0.8, "reduced_knee_bend": 0.1, "short_follow_through": 0.8, "timing_shift": 0.8}}
        self.assertAlmostEqual(upper_eval.non_knee(row), 0.8)

    def test_the_highest_own_auc_wins(self):
        checks = {"a": {"qualifies": True, "own_auc": 0.60}, "b": {"qualifies": True, "own_auc": 0.62}, "c": {"qualifies": False, "own_auc": 0.7}}
        self.assertEqual(upper_eval.choose(checks), "b")

    def test_nothing_is_chosen_when_none_qualifies(self):
        self.assertIsNone(upper_eval.choose({"a": {"qualifies": False, "own_auc": 0.6}}))

    def test_sensitivity_rows_are_not_eligible(self):
        self.assertEqual(upper_eval.ELIGIBLE, ("a", "b", "c", "d"))


if __name__ == "__main__":
    unittest.main()
