"""Geometry and persistence checks; synthetic points are not video calibration."""
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from courtvision.court_utils import (
    draw_basket_details,
    draw_court_base,
    draw_paint_area,
    draw_three_point_line,
    get_court_settings,
    image_to_court,
    load_calibration,
    save_calibration,
    style_court,
    validate_calibration,
)


class CourtGeometryTests(unittest.TestCase):
    def test_court_dimensions_and_styling(self):
        court = get_court_settings()
        fig, ax = plt.subplots()
        try:
            draw_court_base(ax, court)
            draw_paint_area(ax, court)
            draw_three_point_line(ax, court)
            draw_basket_details(ax, court)
            style_court(ax, court)
            self.assertEqual((ax.patches[0].get_width(), ax.patches[0].get_height()), (15, 14))
            self.assertEqual((ax.patches[1].get_x(), ax.patches[1].get_width(), ax.patches[1].get_height()), (5.05, 4.9, 5.8))
            np.testing.assert_allclose(ax.collections[0].get_offsets(), [[7.5, 1.575]])
            self.assertEqual(ax.get_xlim(), (-0.4, 15.4))
            self.assertEqual(ax.get_ylim(), (-0.4, 14.4))
            self.assertEqual(ax.get_aspect(), 1)
            self.assertIsNone(ax.get_legend())
            fig.canvas.draw()
        finally:
            plt.close(fig)

    def test_perspective_division_and_explicit_matrix(self):
        H = np.array([[2, 0, 10], [0, 3, 20], [0.1, 0, 1]], dtype=float)
        np.testing.assert_allclose(image_to_court(10, 5, H), [15, 17.5])
        np.testing.assert_allclose(image_to_court(10, 5, np.eye(3)), [10, 5])
        # Outside-court coordinates must not be clipped.
        np.testing.assert_allclose(image_to_court(-20, 30, np.eye(3)), [-20, 30])

    def test_invalid_matrix_coordinates_and_horizon(self):
        for H in (np.zeros((3, 3)), np.eye(2), np.full((3, 3), np.nan)):
            with self.subTest(H=H), self.assertRaises(ValueError):
                image_to_court(1, 2, H)
        with self.assertRaisesRegex(ValueError, "finite"):
            image_to_court(np.nan, 0, np.eye(3))
        with self.assertRaisesRegex(ValueError, "infinity"):
            image_to_court(-1, 0, [[1, 0, 0], [0, 1, 0], [1, 0, 1]])


class CalibrationPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "calibration.npy"
        # Synthetic rectangle with known mapping x -> x / 100, y -> y / 100.
        self.H = np.diag([0.01, 0.01, 1.0])
        self.metadata = {
            "point_order": ["A", "B", "C", "D"],
            "image_resolution": {"width": 800, "height": 800},
            "source_points": [[100, 100], [100, 500], [400, 500], [400, 100]],
            "destination_points": [[1, 1], [1, 5], [4, 5], [4, 1]],
        }

    def test_save_load_preserves_matrix_metadata_and_mapping(self):
        save_calibration(self.path, self.H, self.metadata)
        loaded, metadata = load_calibration(self.path)
        np.testing.assert_array_equal(loaded, self.H)
        self.assertEqual(metadata, self.metadata)
        np.testing.assert_allclose(image_to_court(250, 300, loaded), [2.5, 3])

    def test_missing_matrix_or_metadata_gives_calibration_instructions(self):
        with self.assertRaisesRegex(FileNotFoundError, "Complete manual calibration"):
            load_calibration(self.path)
        np.save(self.path, self.H)
        with self.assertRaisesRegex(FileNotFoundError, "Save calibration for reuse"):
            load_calibration(self.path)

    def test_wrong_correspondence_order_is_rejected_before_saving(self):
        self.metadata["source_points"][1:3] = self.metadata["source_points"][2:0:-1]
        with self.assertRaisesRegex(ValueError, "correspondences"):
            save_calibration(self.path, self.H, self.metadata)
        self.assertFalse(self.path.exists())

    def test_singular_saved_matrix_is_rejected(self):
        save_calibration(self.path, self.H, self.metadata)
        np.save(self.path, np.zeros((3, 3)))
        with self.assertRaisesRegex(ValueError, "singular"):
            load_calibration(self.path)

    def test_mismatched_saved_metadata_is_rejected(self):
        save_calibration(self.path, self.H, self.metadata)
        self.metadata["destination_points"][0] = [10, 10]
        self.path.with_suffix(".json").write_text(json.dumps(self.metadata), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "correspondences"):
            load_calibration(self.path)

    def test_wrong_point_labels_and_resolution_are_rejected(self):
        self.metadata["point_order"] = ["A", "C", "B", "D"]
        with self.assertRaisesRegex(ValueError, "point_order"):
            save_calibration(self.path, self.H, self.metadata)
        self.metadata["point_order"] = ["A", "B", "C", "D"]
        self.metadata["image_resolution"]["width"] = 50
        with self.assertRaisesRegex(ValueError, "outside"):
            save_calibration(self.path, self.H, self.metadata)

    def test_recorded_calibration_matches_original_opencv_method(self):
        root = Path(__file__).resolve().parents[1]
        path = root / "data/court_mapping/H_court_IMG3110.npy"
        if not path.is_file():
            self.skipTest("Complete local calibration first; synthetic persistence checks still run.")
        H, metadata = load_calibration(path)
        self.assertEqual(metadata["timestamp_seconds"], 324)
        self.assertEqual(metadata["image_resolution"], {"width": 3840, "height": 2160})
        source = np.float32(metadata["source_points"])
        destination = np.float32(metadata["destination_points"])
        np.testing.assert_allclose(destination, [[5.05, 0], [5.05, 5.8], [9.95, 5.8], [9.95, 0]], atol=1e-6)
        original_H = cv2.getPerspectiveTransform(source, destination)
        np.testing.assert_allclose(H, original_H, rtol=0, atol=1e-12)
        self.assertLess(float(validate_calibration(H, source, destination).max()), 1e-4)
        # Compare arbitrary pixels too, rather than just the four fitted landmarks.
        for x, y in ((0, 0), (1943, 1538), (2300.25, 1800.75), (3839, 2159)):
            original_result = cv2.perspectiveTransform(np.float32([[[x, y]]]), original_H)[0, 0]
            np.testing.assert_array_equal(image_to_court(x, y, H), original_result)


if __name__ == "__main__":
    unittest.main()
