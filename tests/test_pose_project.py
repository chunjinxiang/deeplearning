"""Virtual-camera projection checks."""
import unittest

import numpy as np

from courtvision.pose import preprocess as pp
from courtvision.pose import project
from tests.test_pose_preprocess import standing


class ProjectionTests(unittest.TestCase):
    def test_known_point_projects_analytically(self):
        camera = project.Camera(yaw=0, pitch=0, distance=5.0, height=1.5)
        point_m = np.array([0.5, 1.0, 2.1])                        # metres; 6 m in front of the camera
        image = project.project(point_m / project.FEET_TO_METRES, camera)
        np.testing.assert_allclose(image, [0.5 / 6.0, -(2.1 - 1.5) / 6.0, 1.0])
        side = project.Camera(yaw=90, pitch=0, distance=5.0, height=1.5)   # camera on the shooter's right
        image = project.project(np.array([0.0, 1.0, 1.5]) / project.FEET_TO_METRES, side)
        np.testing.assert_allclose(image[:2], [1.0 / 5.0, 0.0], atol=1e-12)  # forward appears to the right
        down = project.Camera(yaw=0, pitch=90 - 1e-9, distance=5.0, height=1.5)
        self.assertTrue(np.allclose(down.axes()[3], [0, 0, -1], atol=1e-6))

    def test_mirror_symmetry_at_yaw_zero(self):
        body = pp.face_forward(standing(facing_deg=20))
        rng = np.random.default_rng(1)
        for _ in range(5):
            camera = project.Camera(0.0, rng.uniform(-5, 25), rng.uniform(4, 15), rng.uniform(0.8, 2.2))
            raw = project.project(body, camera)
            np.testing.assert_allclose(project.project(pp.mirror(body), camera), pp.mirror(raw), atol=1e-12)

    def test_normalised_view_barely_depends_on_distance(self):
        body = pp.face_forward(standing())
        near = project.virtual_view(body, project.Camera(30, 10, 10.0, 1.5))
        far = project.virtual_view(body, project.Camera(30, 10, 15.0, 1.5))
        self.assertLess(np.nanmax(np.abs(near - far)), 0.05)       # torso lengths
        close = project.virtual_view(body, project.Camera(30, 10, 4.0, 1.5))
        self.assertGreater(np.nanmax(np.abs(close - far)), np.nanmax(np.abs(near - far)))

    def test_random_cameras_stay_in_range_and_augmentation(self):
        rng = np.random.default_rng(0)
        for _ in range(100):
            camera = project.random_camera(rng)
            for name, (low, high) in project.RANGES.items():
                self.assertTrue(low <= getattr(camera, name) <= high)
        view = project.virtual_view(pp.face_forward(standing()), camera)
        self.assertEqual(view.shape, (48, 17, 3))
        noisy = project.augment(view, np.random.default_rng(2), noise=0.01, dropout=0.2)
        dropped = noisy[..., 2] == 0
        self.assertTrue(0.1 < dropped.mean() < 0.3)
        self.assertTrue(np.isnan(noisy[dropped][:, :2]).all())
        self.assertLess(np.nanmax(np.abs(noisy[~dropped][:, :2] - view[~dropped][:, :2])), 0.1)
        with self.assertRaises(ValueError):
            project.project(np.array([[0.0, -40.0, 1.0]]), project.Camera(0, 0, 4.0, 1.5))


if __name__ == "__main__":
    unittest.main()
