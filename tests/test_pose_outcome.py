"""The outcome-from-pose experiment's pieces (courtvision/pose/outcome.py): kinematics, the post-release mask, and splits by person."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from courtvision.pose import outcome  # noqa: E402


def standing_window():
    """A window [48, 17, 3]: right shoulder (0, 1), elbow (1, 1), wrist (1, 2) -> a 90 degree elbow; straight legs; confident joints."""
    w = np.zeros((48, 17, 3))
    w[..., 2] = 1.0
    w[:, outcome.R_SHOULDER, :2] = (0.0, 1.0)
    w[:, outcome.R_ELBOW, :2] = (1.0, 1.0)
    w[:, outcome.R_WRIST, :2] = (1.0, 2.0)
    for hip, knee, ankle in outcome.KNEES:
        w[:, hip, :2], w[:, knee, :2], w[:, ankle, :2] = (0.0, 0.0), (0.0, -1.0), (0.0, -2.0)
    return w


class KinematicsTests(unittest.TestCase):
    def test_angles_height_and_speed_on_a_known_pose(self):
        elbow, height, knee, speed = outcome.kinematics(standing_window())
        self.assertAlmostEqual(elbow, 90.0, places=6)
        self.assertAlmostEqual(height, 1.0, places=6)
        self.assertAlmostEqual(knee, 180.0, places=4)
        self.assertAlmostEqual(speed, 0.0, places=6)

    def test_frames_after_release_never_count(self):
        w = standing_window()
        w[outcome.RELEASE_ROW + 1:, outcome.R_WRIST, :2] = (50.0, 50.0)       # a wild wrist after release
        self.assertEqual(outcome.kinematics(w), outcome.kinematics(standing_window()))

    def test_wrist_speed_up_to_release(self):
        w = standing_window()
        rows = np.arange(48)
        w[:, outcome.R_WRIST, 1] = 2.0 + outcome.GRID * 3.0                     # rising at 3 torso lengths per second
        self.assertAlmostEqual(outcome.kinematics(w)[3], 3.0, places=6)
        self.assertEqual(len(rows), len(outcome.GRID))

    def test_low_confidence_joints_are_missing(self):
        w = standing_window()
        w[:, outcome.R_ELBOW, 2] = 0.1
        self.assertTrue(np.isnan(outcome.kinematics(w)[0]))


class MaskTests(unittest.TestCase):
    def test_after_release_is_zeroed_and_before_is_untouched(self):
        windows = np.random.default_rng(0).normal(size=(3, 48, 17, 3))
        out = outcome.masked(windows)
        self.assertTrue((out[:, outcome.RELEASE_ROW + 1:] == 0).all())
        np.testing.assert_array_equal(out[:, :outcome.RELEASE_ROW + 1], windows[:, :outcome.RELEASE_ROW + 1])
        self.assertLessEqual(outcome.GRID[outcome.RELEASE_ROW], 0.0)
        self.assertGreater(outcome.GRID[outcome.RELEASE_ROW + 1], 0.0)


class SplitTests(unittest.TestCase):
    def test_old_players_are_the_session_people(self):
        self.assertEqual(outcome.OLD_PEOPLE, {"navy": "p1", "red": "p2"})

    def test_no_person_is_on_both_sides_and_every_shot_is_predicted_once(self):
        rng = np.random.default_rng(1)
        person = np.repeat(np.array(["p1", "p2", "p3", "p4"]), 20)
        y = np.tile(np.r_[np.ones(6, bool), np.zeros(14, bool)], 4)
        X = rng.normal(size=(80, 6))
        seen = []

        class Spy:
            def __init__(self, *args):
                pass

            def fit(self, X_train, y_train):
                seen.append(X_train)
                return self

            def predict_proba(self, X_test):
                return np.column_stack([np.zeros(len(X_test)), np.full(len(X_test), 0.5)])

        original = outcome.model
        outcome.model = lambda *args: Spy()
        try:
            p, _ = outcome.leave_one_person_out(X, y, person, "logistic", [0, 1, 2, 3, 4, 5], [])
        finally:
            outcome.model = original
        self.assertEqual(len(seen), 4)
        for held, train in zip(np.unique(person), seen):
            held_rows = X[person == held]
            self.assertFalse(any((train == row).all(axis=1).any() for row in held_rows))
        self.assertTrue((p == 0.5).all())

    def test_bootstrap_ci_brackets_a_perfect_auc(self):
        y = np.r_[np.ones(10, bool), np.zeros(10, bool)]
        p = np.r_[np.ones(10), np.zeros(10)]
        person = np.tile(np.array(["p1", "p2"]), 10)
        self.assertEqual(outcome.bootstrap_ci(y, p, person, resamples=50), [1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
