"""Fault injection checks on a synthetic shooting motion with fixed bone lengths."""
import unittest

import numpy as np

from courtvision.pose import faults, kinematics
from courtvision.pose.preprocess import GRID48

THIGH = SHANK = 0.9
UPPER_ARM, FOREARM = 0.6, 0.55


def shot(times=GRID48):
    """[48, 17, 3] right-handed shot in the facing frame (torso lengths): knees bend then extend,
    the shooting arm rises and straightens around t = 0, the guide arm is raised beside the ball."""
    n = len(times)
    p = np.zeros((n, 17, 3))
    knee = np.radians(180 - 60 * np.exp(-((times + 0.35) / 0.18) ** 2))       # deepest bend at -0.35 s
    hip_height = np.sqrt(THIGH ** 2 + SHANK ** 2 - 2 * THIGH * SHANK * np.cos(knee))
    for side, x in ((0, -0.2), (1, 0.2)):
        ankle = np.array([x, 0.0, -1.8])
        hip = np.stack([np.full(n, x), np.zeros(n), ankle[2] + hip_height], axis=1)
        # Knee in front of the hip-ankle line, solved with the fixed segment lengths.
        along = (SHANK ** 2 - THIGH ** 2 + hip_height ** 2) / (2 * hip_height)
        across = np.sqrt(np.clip(SHANK ** 2 - along ** 2, 0, None))
        p[:, 15 + side] = ankle
        p[:, 11 + side] = hip
        p[:, 13 + side] = ankle + np.stack([np.zeros(n), across, along], axis=1)
        p[:, 5 + side] = hip + [x * 0.75, 0.0, 1.0]                           # shoulders
    lift = 1 / (1 + np.exp(-(times + 0.15) / 0.06))                          # 0 -> 1 around release
    elevation = np.radians(30 + 140 * lift)                                   # upper arm: 30 deg -> 170 deg from down
    for side, elbow_deg in ((1, 70 + 105 * lift), (0, np.full(n, 100.0))):    # shooting arm extends, guide arm bent
        lean = np.radians(10) * (-1 if side else 1)                           # arms tilted towards the middle
        # Upper arm in a plane tilted by ``lean`` from the sagittal plane; forearm bends forward/up from it.
        upper = np.stack([np.sin(lean) * np.sin(elevation), np.cos(lean) * np.sin(elevation), -np.cos(elevation)], axis=1)
        forearm_elevation = elevation + np.radians(180 - elbow_deg)
        forearm = np.stack([np.sin(lean) * np.sin(forearm_elevation), np.cos(lean) * np.sin(forearm_elevation),
                            -np.cos(forearm_elevation)], axis=1)
        p[:, 7 + side] = p[:, 5 + side] + UPPER_ARM * upper
        p[:, 9 + side] = p[:, 7 + side] + FOREARM * forearm
    middle = (p[:, 5] + p[:, 6]) / 2
    for j, offset in enumerate([(0, 0.1, 0.35), (-0.05, 0.08, 0.4), (0.05, 0.08, 0.4), (-0.1, 0, 0.38), (0.1, 0, 0.38)]):
        p[:, j] = middle + offset
    return p


def bones(sequence):
    return faults.bone_lengths(sequence)


class FaultTests(unittest.TestCase):
    def setUp(self):
        self.seq = shot()
        self.torso_cm = 55.0

    def test_synthetic_bones_are_constant(self):
        lengths = bones(self.seq)
        np.testing.assert_allclose(lengths, np.broadcast_to(lengths[0], lengths.shape), rtol=1e-9)

    def test_zero_magnitude_returns_the_input_unchanged(self):
        for kind in faults.FAULTS:
            out, label = faults.inject(self.seq, kind, 0, torso_cm=self.torso_cm)
            np.testing.assert_array_equal(out, self.seq)
            self.assertIsNot(out, self.seq)
            self.assertEqual(label["frames"], [])

    def test_bone_lengths_stay_within_two_percent_for_every_fault_and_magnitude(self):
        for kind, magnitudes in faults.MAGNITUDES.items():
            for magnitude in magnitudes + [max(magnitudes, key=abs) * 1.5]:
                out, _ = faults.inject(self.seq, kind, magnitude, torso_cm=self.torso_cm)
                self.assertLessEqual(faults.max_bone_change(self.seq, out), 0.02, f"{kind} {magnitude}")

    def test_labels_and_untouched_frames(self):
        for kind, magnitudes in faults.MAGNITUDES.items():
            out, label = faults.inject(self.seq, kind, magnitudes[-1], torso_cm=self.torso_cm)
            self.assertEqual(set(label), {"type", "magnitude", "unit", "joints", "frames"})
            self.assertEqual(label["type"], kind)
            self.assertTrue(label["frames"] and label["joints"])
            outside = np.setdiff1d(np.arange(len(self.seq)), label["frames"])
            np.testing.assert_array_equal(out[outside], self.seq[outside])
            changed = np.flatnonzero(np.any(out != self.seq, axis=(1, 2)))
            self.assertTrue(set(changed) <= set(label["frames"]))
            phase = faults.PHASES[kind]
            times = GRID48[label["frames"]]
            self.assertTrue(times.min() >= phase[0] - 1e-9 and times.max() <= phase[1] + 1e-9)

    def test_affected_matches_the_labels(self):
        from courtvision.pose.spl import COCO17
        for kind, magnitudes in faults.MAGNITUDES.items():
            for magnitude in magnitudes:
                _, label = faults.inject(self.seq, kind, magnitude, torso_cm=self.torso_cm)
                joints, frames = faults.affected(kind, magnitude)
                self.assertEqual([COCO17[j] for j in joints], label["joints"], f"{kind} {magnitude}")
                self.assertEqual(list(frames), label["frames"], f"{kind} {magnitude}")

    def test_each_fault_does_what_it_claims(self):
        def change(kind, magnitude):
            out, _ = faults.inject(self.seq, kind, magnitude, torso_cm=self.torso_cm)
            return faults.measured_change(kind, self.seq, out, torso_cm=self.torso_cm)

        self.assertAlmostEqual(change("elbow_flare", 10), 10, delta=0.5)
        self.assertAlmostEqual(change("reduced_knee_bend", 0.3), 0.3, delta=0.08)
        self.assertAlmostEqual(change("guide_hand_push", 6), 6, delta=0.6)
        self.assertAlmostEqual(change("timing_shift", 83), 83, delta=1)      # three 27.7 ms grid steps, exact
        self.assertAlmostEqual(change("timing_shift", -83), -83, delta=1)
        follow = [change("short_follow_through", f) for f in (0.2, 0.4, 0.8)]
        self.assertTrue(0 < follow[0] < follow[1] < follow[2])

    def test_timing_shift_keeps_shoulder_width_when_the_body_turns(self):
        # The whole body turns 40 degrees during the window; shifted shoulders must not drift apart.
        turned = self.seq.copy()
        for t, angle in enumerate(np.radians(np.linspace(0, 40, len(GRID48)))):
            rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
            turned[t] = turned[t] @ rotation.T
        for ms in (-120, 60, 120):
            out, _ = faults.timing_shift(turned, ms)
            self.assertLess(faults.max_bone_change(turned, out), 1e-3, ms)

    def test_ramp(self):
        weight = faults.ramp(GRID48, -0.4, 0.05)
        self.assertEqual(weight[(GRID48 < -0.4) | (GRID48 > 0.05)].max(), 0)
        self.assertAlmostEqual(weight.max(), 1)
        self.assertTrue(np.all(faults.ramp(GRID48, -1.0, 0.3) == 1))


class Faults2DTests(unittest.TestCase):
    def window(self):
        """A right-handed 2D window seen from behind: the arm rises and straightens to the release."""
        sequence = np.zeros((48, 17, 3))
        sequence[..., 2] = 1.0
        sequence[:, 5, :2], sequence[:, 6, :2] = [-0.3, 1.0], [0.3, 1.0]
        rise = np.clip((GRID48 + 0.6) / 0.6, 0, 1)
        sequence[:, 8, 0], sequence[:, 8, 1] = 0.35, 1.0 + 0.5 * rise
        sequence[:, 10, 0], sequence[:, 10, 1] = 0.4 - 0.05 * rise, 1.1 + 0.9 * rise
        return sequence

    def test_zero_magnitude_changes_nothing(self):
        sequence = self.window()
        np.testing.assert_array_equal(faults.elbow_flare_2d(sequence, 0)[0], sequence)
        np.testing.assert_array_equal(faults.short_follow_through_2d(sequence, 0)[0], sequence)

    def test_elbow_flare_moves_the_arm_outwards_and_keeps_its_bones(self):
        sequence = self.window()
        out, labels = faults.elbow_flare_2d(sequence, 15)
        moved = labels["frames"]
        self.assertTrue(moved)
        self.assertGreater(out[moved, 8, 0].mean(), sequence[moved, 8, 0].mean())
        self.assertGreater(out[moved, 10, 0].mean(), sequence[moved, 10, 0].mean())
        for a, b in ((6, 8), (8, 10)):
            np.testing.assert_allclose(np.linalg.norm(out[:, a, :2] - out[:, b, :2], axis=1),
                                       np.linalg.norm(sequence[:, a, :2] - sequence[:, b, :2], axis=1), atol=1e-9)
        np.testing.assert_array_equal(np.delete(out, [8, 10], axis=1), np.delete(sequence, [8, 10], axis=1))

    def test_short_follow_through_bends_the_elbow_after_release_only(self):
        sequence = self.window()
        out, labels = faults.short_follow_through_2d(sequence, 0.6)
        after = GRID48 > 0.1
        def angle(s):
            return kinematics.joint_angle(s[:, 6, :2], s[:, 8, :2], s[:, 10, :2])
        self.assertTrue((angle(out)[after] < angle(sequence)[after]).all())
        np.testing.assert_array_equal(out[GRID48 < 0], sequence[GRID48 < 0])
        np.testing.assert_allclose(np.linalg.norm(out[:, 8, :2] - out[:, 10, :2], axis=1),
                                   np.linalg.norm(sequence[:, 8, :2] - sequence[:, 10, :2], axis=1), atol=1e-9)


if __name__ == "__main__":
    unittest.main()
