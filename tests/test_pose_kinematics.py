"""Joint-angle and height checks on hand-built 3D and 2D skeletons."""
import unittest

import numpy as np

from courtvision.pose import kinematics as k


def skeleton_3d():
    """One standing frame in feet, z up: arms down, legs straight."""
    p = np.zeros((1, 17, 3))
    for side, x in (("left", -0.6), ("right", 0.6)):
        i = k.SIDES.index(side)
        p[0, k.JOINTS["shoulder"][i]] = [x, 0, 5.0]
        p[0, k.JOINTS["elbow"][i]] = [x, 0, 4.0]
        p[0, k.JOINTS["wrist"][i]] = [x, 0, 3.0]
        p[0, k.JOINTS["hip"][i]] = [x * 0.5, 0, 3.0]
        p[0, k.JOINTS["knee"][i]] = [x * 0.5, 0, 1.5]
        p[0, k.JOINTS["ankle"][i]] = [x * 0.5, 0, 0.0]
    return p


class KinematicsTests(unittest.TestCase):
    def test_joint_angle(self):
        self.assertAlmostEqual(float(k.joint_angle([1, 0], [0, 0], [0, 1])), 90)
        self.assertAlmostEqual(float(k.joint_angle([1, 0, 0], [0, 0, 0], [-1, 0, 0])), 180)
        self.assertTrue(np.isnan(k.joint_angle([0, 0], [0, 0], [1, 0])))      # coincident points
        self.assertTrue(np.isnan(k.joint_angle([np.nan, 0], [0, 0], [1, 0])))

    def test_angles_on_a_3d_skeleton(self):
        p = skeleton_3d()
        np.testing.assert_allclose(k.elbow_angle(p, "right"), [180])
        np.testing.assert_allclose(k.knee_angle(p, "left"), [180])
        self.assertLess(float(k.shoulder_elevation(p, "right")[0]), 15)       # arm along the trunk
        p[0, k.JOINTS["wrist"][1]] = [0.6, 1.0, 4.0]                           # forearm forward
        np.testing.assert_allclose(k.elbow_angle(p, "right"), [90])
        p[0, k.JOINTS["elbow"][1]] = [0.6, 0, 6.0]                             # arm straight up
        self.assertGreater(float(k.shoulder_elevation(p, "right")[0]), 170)

    def test_wrist_height_3d_and_image(self):
        p = skeleton_3d()
        self.assertAlmostEqual(float(k.wrist_height(p, "right")[0]), 0.0)     # wrist level with hips
        self.assertAlmostEqual(float(k.wrist_height(p, "right", relative_to="shoulder")[0]), -2.0)
        self.assertAlmostEqual(k.torso_length(p), 2.0)
        self.assertAlmostEqual(float(k.wrist_height(p, "right", relative_to="shoulder", normalise=True)[0]), -1.0)
        image = np.stack([p[..., 0] * 100, 600 - p[..., 2] * 100], axis=-1)    # pixels, y down
        self.assertAlmostEqual(float(k.wrist_height(image, "right", k.UP_IMAGE, "shoulder")[0]), -200.0)
        with self.assertRaises(ValueError):
            k.wrist_height(p, "right", relative_to="knee")

    def test_low_confidence_joints_become_nan(self):
        keypoints = np.ones((2, 17, 3))
        keypoints[1, 9, 2] = 0.1
        xy = k.image_points(keypoints)
        self.assertEqual(xy.shape, (2, 17, 2))
        self.assertTrue(np.isnan(xy[1, 9]).all() and np.isfinite(xy[0]).all())
        self.assertTrue(np.isnan(k.elbow_angle(xy, "left")[1]))


if __name__ == "__main__":
    unittest.main()
