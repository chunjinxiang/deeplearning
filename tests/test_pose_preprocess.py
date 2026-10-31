"""Windowing, mirroring and normalisation on synthetic skeletons."""
import unittest

import numpy as np

from courtvision.pose import preprocess as pp
from courtvision.pose.kinematics import JOINTS


def standing(n=48, facing_deg=0.0, offset=(3.0, -2.0), torso=2.0):
    """Synthetic 3D window (feet): shooter facing ``facing_deg`` from +y, hips 3 ft high, right wrist moving."""
    p = np.zeros((n, 17, 3))
    local = {"shoulder": (0.7, torso + 3.0), "elbow": (0.8, torso + 2.0), "wrist": (0.8, torso + 1.0),
             "hip": (0.4, 3.0), "knee": (0.4, 1.6), "ankle": (0.4, 0.3)}
    for name, (x, z) in local.items():
        left, right = JOINTS[name]
        p[:, left] = [-x, 0, z]
        p[:, right] = [x, 0, z]
    p[:, 0] = [0, 0.3, torso + 3.8]                                 # nose, slightly forward
    p[:, JOINTS["wrist"][1], 2] += np.linspace(0, 2, n)             # right wrist rises
    angle = np.radians(facing_deg)                                  # rotate the body about z
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    return p @ rotation.T + [offset[0], offset[1], 0]


class WindowTests(unittest.TestCase):
    def test_window_uses_real_time_and_keeps_gaps(self):
        times = np.arange(0, 3, 1 / 30)
        values = times.copy()
        values[45:47] = np.nan                                      # a two-frame gap at 1.5 s
        out = pp.window(times, values, release_time=2.0)
        self.assertEqual(out.shape, (48,))
        np.testing.assert_allclose(out[np.isfinite(out)], (2.0 + pp.GRID48)[np.isfinite(out)])
        gap = (2.0 + pp.GRID48 > times[44]) & (2.0 + pp.GRID48 < times[47])
        self.assertTrue(np.isnan(out[gap]).all() and gap.any())
        early = pp.window(times, values, release_time=0.5)          # starts before the recording
        self.assertTrue(np.isnan(early[pp.GRID48 < -0.5]).all())

    def test_window_keeps_shape_of_joint_arrays(self):
        times = np.arange(0, 2, 1 / 60)
        out = pp.window(times, np.ones((len(times), 17, 3)), release_time=1.2)
        self.assertEqual(out.shape, (48, 17, 3))


class NormaliseTests(unittest.TestCase):
    def test_mirror_flips_x_and_swaps_sides(self):
        p = standing()
        m = pp.mirror(p)
        np.testing.assert_allclose(m[:, JOINTS["wrist"][0], 0], -p[:, JOINTS["wrist"][1], 0])
        np.testing.assert_allclose(m[:, JOINTS["wrist"][0], 2], p[:, JOINTS["wrist"][1], 2])
        np.testing.assert_allclose(pp.mirror(m), p)

    def test_normalise_3d_faces_forward_is_centred_and_scaled(self):
        reference, torso = pp.normalise_3d(standing())
        self.assertAlmostEqual(torso, 2.0)
        for facing in (35.0, -120.0):
            out, _ = pp.normalise_3d(standing(facing_deg=facing, offset=(-5.0, 8.0)))
            np.testing.assert_allclose(out, reference, atol=1e-9)    # same result whatever the facing/position
        np.testing.assert_allclose(pp.at_release(pp.mid_hip(reference)), 0, atol=1e-12)
        self.assertGreater(reference[0, JOINTS["shoulder"][1], 0], 0)     # right shoulder on +x
        self.assertGreater(reference[0, 0, 1], 0)                          # nose points forward (+y)

    def test_left_handed_shooter_is_mirrored(self):
        right, _ = pp.normalise_3d(standing())
        left, _ = pp.normalise_3d(standing(), hand="left")
        np.testing.assert_allclose(left, pp.mirror(right))

    def test_normalise_2d(self):
        p = standing()
        image = np.stack([100 * p[..., 0] + 500, 900 - 100 * p[..., 2], np.ones(p.shape[:2])], axis=-1)
        out, torso = pp.normalise_2d(image)
        self.assertAlmostEqual(torso, 200.0)
        np.testing.assert_allclose(pp.at_release(pp.mid_hip(out[..., :2])), 0, atol=1e-12)
        self.assertGreater(out[0, JOINTS["shoulder"][0], 1], 0)           # shoulders above hips (y up)
        np.testing.assert_allclose(out[..., 2], 1.0)
        # The same person filmed mirrored (image flipped left-right) and declared left-handed gives
        # the same normalised sequence: mirroring twice is the identity.
        flipped = image[..., pp.FLIP, :].copy()
        flipped[..., 0] = 1000 - flipped[..., 0]
        mirrored, _ = pp.normalise_2d(flipped, hand="left")
        np.testing.assert_allclose(mirrored, out, atol=1e-9)
        unreliable = image.copy()
        unreliable[:, JOINTS["hip"][0], 2] = 0.1                           # unreliable hip: not used for centre
        result, _ = pp.normalise_2d(unreliable)
        self.assertFalse(np.isfinite(pp.at_release(pp.mid_hip(result[..., :2]))).all())


if __name__ == "__main__":
    unittest.main()
