"""Tests of task 10h's frozen scorers. No video or footage is read; the backbone has random weights."""
import unittest

import numpy as np

from courtvision.pose import deep_eval, deep_last, motionbert, upper


def windows(n=3, seed=0):
    x = np.random.default_rng(seed).normal(0, 1, (n, 48, 17, 3))
    x[..., 2] = 1.0
    return x


class LegsMaskedTests(unittest.TestCase):
    def test_the_legs_are_gone(self):
        out = deep_last.legs_masked(windows())
        self.assertTrue((out[:, :, upper.LOWER_JOINTS] == 0).all())

    def test_the_shoulders_are_centred_in_every_frame(self):
        out = deep_last.legs_masked(windows())
        self.assertLess(np.abs(out[:, :, upper.SHOULDERS, :2].mean(axis=2)).max(), 1e-9)

    def test_the_input_is_not_changed(self):
        x = windows()
        before = x.copy()
        deep_last.legs_masked(x)
        np.testing.assert_array_equal(x, before)

    def test_hip_joints_and_what_is_built_from_them_are_invisible_to_the_model(self):
        adapted = motionbert.adapt(deep_last.legs_masked(windows()), "fixed")
        hidden = [motionbert.H36M_NAMES.index(name) for name in ("root", "right hip", "right knee", "right ankle", "left hip", "left knee", "left ankle", "belly")]
        self.assertTrue((adapted[:, :, hidden] == 0).all())
        self.assertTrue((adapted[:, :, upper.UPPER_TOKENS, 2] > 0).all())

    def test_no_leg_movement_reaches_the_model(self):
        x, y = windows(), windows()
        y[:, :, :11] = x[:, :, :11]
        np.testing.assert_array_almost_equal(motionbert.adapt(deep_last.legs_masked(x), "fixed"), motionbert.adapt(deep_last.legs_masked(y), "fixed"))

    def test_the_fixed_scale_does_not_change_with_the_arms(self):
        x = windows()
        y = x.copy()
        y[:, :, 10, :2] *= 3
        a, b = motionbert.adapt(deep_last.legs_masked(x), "fixed"), motionbert.adapt(deep_last.legs_masked(y), "fixed")
        np.testing.assert_array_almost_equal(a[:, :, 14], b[:, :, 14])


class BodyFrameTests(unittest.TestCase):
    @staticmethod
    def person(turn=0.0):
        """A body with its shoulders along +x, turned about the vertical by ``turn`` radians, [1, 48, 17, 3]."""
        points = np.random.default_rng(0).normal(0, 0.1, (1, 48, 17, 3))
        points[:, :, motionbert.LEFT_SHOULDER] = [-1.0, 0.0, 0.0]
        points[:, :, motionbert.RIGHT_SHOULDER] = [1.0, 0.0, 0.0]
        points[:, :, motionbert.ROOT_JOINT] = [0.0, 2.0, 0.0]
        points[:, :, motionbert.NECK] = [0.0, 0.0, 0.0]
        x, z = points[..., 0].copy(), points[..., 2].copy()
        points[..., 0], points[..., 2] = x * np.cos(turn) - z * np.sin(turn), x * np.sin(turn) + z * np.cos(turn)
        return points

    def test_a_turn_about_the_vertical_is_taken_out(self):
        np.testing.assert_array_almost_equal(deep_last.body_frame(self.person()), deep_last.body_frame(self.person(1.1)), decimal=5)

    def test_it_uses_the_release_frame_only(self):
        points = self.person()
        turned = self.person(0.7)
        points[:, 40:] = turned[:, 40:]
        out = deep_last.body_frame(points)
        self.assertLess(abs(out[0, upper.RELEASE_INDEX, 1, 2]), 1e-6)
        self.assertGreater(abs(out[0, 45, 1, 2]), 0.1)

    def test_seven_joints_centred_on_the_shoulders(self):
        out = deep_last.body_frame(self.person())
        self.assertEqual(out.shape, (1, 48, 7, 3))
        self.assertLess(np.abs(out[:, :, 1:3].mean(axis=2)).max(), 1e-6)

    def test_the_scale_is_torso_length(self):
        double = self.person() * 2
        np.testing.assert_array_almost_equal(deep_last.body_frame(self.person()), deep_last.body_frame(double), decimal=5)


class ScorerTests(unittest.TestCase):
    def test_v1_uses_the_masked_tokens_and_the_fixed_scale(self):
        scorer = deep_last.scorer("v1")
        self.assertIsInstance(scorer.tokens.features, deep_last.LegsMaskedTokens)
        self.assertEqual(scorer.tokens.features.variant.normalisation, "fixed")
        self.assertEqual(scorer.tokens.features.variant.block, 1)

    def test_crop_is_a_sensitivity_row(self):
        self.assertEqual(deep_last.scorer("v1-upper-crop").tokens.features.variant.normalisation, "crop")
        self.assertTrue(all("crop" not in key for key in deep_last.ELIGIBLE))

    def test_upper_tokens_only(self):
        scorer = deep_last.scorer("v1-upper")
        scorer.tokens.project = lambda sequences: np.zeros((2, 48, 17, 16))
        self.assertEqual(scorer.features(None).shape, (2, 48 * 9 * 16))

    def test_the_names_match_the_results(self):
        for key in deep_last.KEYS:
            self.assertEqual(deep_last.scorer(key).name, deep_eval.NAMES[key])


class RuleTests(unittest.TestCase):
    A_NOISY = 0.7622

    @staticmethod
    def own(gain, low):
        return {"auc": 0.6117 + gain, "difference": gain, "ci": [low, low + 0.05]}

    def test_a_clear_gain_on_both_becomes_the_default(self):
        self.assertTrue(deep_eval.check(self.own(0.04, 0.01), 0.75, self.A_NOISY)["default"])

    def test_a_gain_under_0_03_does_not(self):
        self.assertFalse(deep_eval.check(self.own(0.02, 0.01), 0.75, self.A_NOISY)["default"])

    def test_a_ci_touching_0_does_not(self):
        self.assertFalse(deep_eval.check(self.own(0.04, -0.001), 0.75, self.A_NOISY)["default"])

    def test_too_far_below_a_at_noise_does_not(self):
        self.assertFalse(deep_eval.check(self.own(0.04, 0.01), 0.74, self.A_NOISY)["default"])

    def test_within_0_03_of_a_is_a_candidate_even_if_spl_fails(self):
        row = deep_eval.check(self.own(-0.029, -0.06), 0.60, self.A_NOISY)
        self.assertTrue(row["candidate"])
        self.assertFalse(row["default"])

    def test_further_below_a_is_not(self):
        self.assertFalse(deep_eval.check(self.own(-0.031, -0.06), 0.80, self.A_NOISY)["candidate"])


if __name__ == "__main__":
    unittest.main()
