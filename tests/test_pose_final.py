"""The final tests' own code: the knee check, the split, the bootstrap and the rules. No footage and no model is needed."""
import unittest

import numpy as np

from courtvision.pose import faults, final_tests, frozen


def standing(frames=48):
    """A window [48, 17, 3] with bent knees: hips above, knees forward, ankles on the ground."""
    window = np.zeros((frames, 17, 3))
    window[..., 2] = 1.0
    for hip, knee, ankle, x in ((faults.L_HIP, faults.L_KNEE, faults.L_ANKLE, -0.2), (faults.R_HIP, faults.R_KNEE, faults.R_ANKLE, 0.2)):
        window[:, hip, :2] = [x, 0.0]
        window[:, knee, :2] = [x + 0.3, -0.8]
        window[:, ankle, :2] = [x, -1.6]
    for joint in range(11):
        window[:, joint, :2] = [0.0, 0.5 + 0.1 * joint]
    return window


class KneeCheckTests(unittest.TestCase):
    def setUp(self):
        self.window = standing()
        self.out = final_tests.reduced_knee_bend_2d(self.window, 0.6)
        self.loaded = np.flatnonzero(faults.ramp(final_tests.preprocess.GRID48, *faults.PHASES["reduced_knee_bend"]) > 0.99)

    def test_joints_above_the_hips_and_the_feet_stay_put(self):
        unmoved = [*range(11), faults.L_ANKLE, faults.R_ANKLE]
        np.testing.assert_allclose(self.out[:, unmoved], self.window[:, unmoved])

    def test_the_knee_moves_towards_the_hip_ankle_line(self):
        frame = self.loaded[0]
        before = abs(self.window[frame, faults.L_KNEE, 0] - self.window[frame, faults.L_ANKLE, 0])
        after = abs(self.out[frame, faults.L_KNEE, 0] - self.window[frame, faults.L_ANKLE, 0])
        self.assertAlmostEqual(after, before * 0.4, places=6)

    def test_the_hip_moves_towards_a_straight_leg(self):
        frame = self.loaded[0]
        thigh, shank = np.hypot(0.3, 0.8), np.hypot(0.3, 0.8)
        expected = -1.6 + 1.6 + 0.6 * (thigh + shank - 1.6)
        self.assertAlmostEqual(self.out[frame, faults.L_HIP, 1], expected, places=6)

    def test_no_change_outside_the_load_phase_or_at_size_0(self):
        outside = np.flatnonzero(faults.ramp(final_tests.preprocess.GRID48, *faults.PHASES["reduced_knee_bend"]) == 0)
        np.testing.assert_allclose(self.out[outside], self.window[outside])
        np.testing.assert_allclose(final_tests.reduced_knee_bend_2d(self.window, 0.0), self.window)

    def test_upper_body_variant_a_cannot_see_it(self):
        upper = [0, 5, 6, 7, 8, 9, 10]
        np.testing.assert_allclose(self.out[:, upper], self.window[:, upper])

    def test_all_six_fault_cells(self):
        cells = final_tests.faulted(np.array([self.window, self.window]))
        self.assertEqual(set(cells), {("elbow_flare", 15), ("elbow_flare", 20), ("short_follow_through", 0.6), ("short_follow_through", 0.8), ("knee", 0.45), ("knee", 0.6)})
        self.assertEqual(set(final_tests.faulted(np.array([self.window]), knee=False)), {key for key in cells if key[0] != "knee"})


class SplitTests(unittest.TestCase):
    def shots(self, usable):
        return [{"shot_id": str(n), "A": np.full((48, 17, 3), n, float) if ok else None, "why": None if ok else "no track"} for n, ok in enumerate(usable)]

    def test_the_first_ten_usable_shots_enrol(self):
        references, later = final_tests.split(self.shots([True, False] + [True] * 14))
        self.assertEqual([int(window[0, 0, 0]) for window in references], [0, *range(2, 11)])
        self.assertEqual([shot["shot_id"] for shot in later], [str(n) for n in range(11, 16)])

    def test_too_few_usable_shots(self):
        self.assertIsNone(final_tests.split(self.shots([True] * 9))[0])


def group(clean, faulty):
    clean, faulty = np.asarray(clean, float), np.asarray(faulty, float)
    return {"clean": clean, "r": clean, ("elbow_flare", 15): faulty, ("short_follow_through", 0.6): faulty}


class StatisticTests(unittest.TestCase):
    def test_a_perfect_scorer_has_auc_1(self):
        self.assertEqual(final_tests.shooter_auc(group([1, 2, 3], [4, 5, 6]), final_tests.ARM), 1.0)

    def test_the_knee_is_kept_apart(self):
        values = {**group([1, 2], [3, 4]), ("knee", 0.6): np.array([0.0, 0.0])}
        self.assertEqual(final_tests.shooter_auc(values, final_tests.ARM), 1.0)
        self.assertEqual(final_tests.shooter_auc(values, ("knee",)), 0.0)

    def test_the_bootstrap_is_paired(self):
        rng = np.random.default_rng(0)
        shooters = {f"s{n}": group(rng.normal(size=30), rng.normal(size=30) + 1) for n in range(3)}
        ci = final_tests.bootstrap({"A": shooters, "same": shooters}, final_tests.mean_auc(final_tests.ARM), "A", ["same"], resamples=50)
        self.assertEqual(ci["same"], [0.0, 0.0])

    def test_a_clearly_better_scorer_has_a_ci_above_0(self):
        rng = np.random.default_rng(1)
        clean = {f"s{n}": rng.normal(size=40) for n in range(3)}
        weak = {name: group(values, values + rng.normal(size=40) * 3) for name, values in clean.items()}
        strong = {name: group(values, values + 2) for name, values in clean.items()}
        low, high = final_tests.bootstrap({"A": weak, "B": strong}, final_tests.mean_auc(final_tests.ARM), "A", ["B"], resamples=200)["B"]
        self.assertGreater(low, 0)


def online_row(auc, low, score):
    return {"arm_auc": auc, "arm_ci_vs_a": None if low is None else [low, low + 0.1], "median_score": score}


class RuleTests(unittest.TestCase):
    def table(self, **rows):
        table = {"A": online_row(0.6, None, 80.0)}
        table.update({name: online_row(0.6, -0.05, 80.0) for name in final_tests.RULE_CANDIDATES})
        table.update(rows)
        return table

    def test_nothing_passes_and_a_stays(self):
        rule = final_tests.one_rule(self.table())
        self.assertEqual((rule["default"], rule["classical"], rule["compared"], rule["changes_default"]), ("A", "A", 5, False))

    def test_the_best_passing_candidate_becomes_the_default(self):
        rule = final_tests.one_rule(self.table(**{"V1 upper": online_row(0.70, 0.02, 79.0), "V3-early": online_row(0.72, 0.01, 78.0)}))
        self.assertEqual(rule["default"], "V3-early")
        self.assertEqual(rule["classical"], "A")

    def test_a_score_more_than_5_points_lower_fails(self):
        rule = final_tests.one_rule(self.table(**{"V1 upper": online_row(0.70, 0.02, 74.9)}))
        self.assertFalse(rule["checks"]["V1 upper"]["passes"])
        self.assertEqual(rule["default"], "A")

    def test_a_real_replaces_a_only_if_it_wins(self):
        rule = final_tests.one_rule(self.table(**{"A-real": online_row(0.75, 0.03, 80.0)}))
        self.assertEqual((rule["default"], rule["classical"]), ("A-real", "A-real"))

    def test_deep_option_needs_both_phones(self):
        phones = {phone: {"A": {"arm_auc": 0.6}, **{name: {"arm_auc": 0.6, "arm_ci_vs_a": [-0.1, 0.05]} for name in final_tests.DEEP_CANDIDATES}} for phone in ("A", "B")}
        phones["B"]["block 1"]["arm_ci_vs_a"] = [-0.2, -0.01]
        rule = final_tests.deep_rule(phones)
        self.assertEqual(set(rule["passing"]), {"V1 upper", "V1 upper + A"})
        self.assertIn(rule["deep_option"], rule["passing"])


class FrozenListTests(unittest.TestCase):
    def test_the_final_list(self):
        self.assertEqual(set(frozen.SETTINGS), {"A", "B2", "block 1", "B2 + block 1", "V1 upper", "V1 upper + A", "V3-early", "V3-aug", "A-real"})
        self.assertEqual(set(frozen.SESSION), {"B2", "A", "block 1", "B2 + block 1", "V1 upper", "V1 upper + A"})

    def test_every_candidate_of_the_rule_has_a_mapping(self):
        for name in (*final_tests.RULE_CANDIDATES, "A", "B2"):
            self.assertIn(name, frozen.MAPPINGS)


if __name__ == "__main__":
    unittest.main()
