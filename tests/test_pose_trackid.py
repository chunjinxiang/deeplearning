"""Tests for task 12 data: the TrackID3x3 keypoint mapping, boxes and video split."""
import json
import unittest
from pathlib import Path

import numpy as np

from courtvision.pose import trackid

ROOT = Path(__file__).resolve().parents[1]


class MappingTests(unittest.TestCase):
    def test_shared_joints_map_to_coco(self):
        points = np.arange(20, dtype=float).reshape(10, 2)
        coco = trackid.to_coco(points)
        self.assertEqual(coco.shape, (17, 3))
        np.testing.assert_array_equal(coco[5, :2], points[1])     # left shoulder
        np.testing.assert_array_equal(coco[6, :2], points[2])     # right shoulder
        np.testing.assert_array_equal(coco[10, :2], points[6])    # right wrist
        np.testing.assert_array_equal(coco[15, :2], points[8])    # left ankle
        np.testing.assert_array_equal(coco[16, :2], points[9])    # right ankle

    def test_only_shared_joints_are_visible(self):
        coco = trackid.to_coco(np.ones((10, 2)))
        np.testing.assert_array_equal(np.flatnonzero(coco[:, 2]), trackid.SHARED_COCO)
        self.assertEqual(len(trackid.SHARED_COCO), 8)
        np.testing.assert_array_equal(coco[[0, 11, 12, 13, 14], 2], 0)       # face, hips, knees

    def test_head_and_hip_midpoint_are_not_mapped(self):
        self.assertNotIn(trackid.HEAD, trackid.TO_COCO)
        self.assertNotIn(trackid.HIP, trackid.TO_COCO)

    def test_flip_indices_swap_each_pair_once(self):
        flip = trackid.COCO_FLIP
        self.assertEqual(sorted(flip), list(range(17)))
        self.assertEqual([flip[j] for j in flip], list(range(17)))
        self.assertEqual((flip[5], flip[10], flip[15]), (6, 9, 16))


class BoxTests(unittest.TestCase):
    def test_mot_frames_become_zero_based_corners(self):
        path = ROOT / "tests" / "_mot.txt"
        path.write_text("1,1,10,20,30,40,1,-1,-1\n2,1,0,0,5,5,1,-1,-1\n", encoding="utf-8")
        try:
            boxes = trackid.load_mot(path)
        finally:
            path.unlink()
        np.testing.assert_array_equal(boxes[0], [[10, 20, 40, 60]])
        self.assertIn(1, boxes)

    def test_person_box_is_the_one_holding_the_keypoints(self):
        boxes = np.array([[0, 0, 10, 10], [100, 100, 120, 160]], float)
        points = np.array([[105, 110], [110, 120], [115, 150]], float)
        np.testing.assert_array_equal(trackid.person_box(points, boxes), boxes[1])

    def test_no_box_for_points_outside_every_box(self):
        self.assertIsNone(trackid.person_box(np.array([[500.0, 500.0]] * 3), np.array([[0, 0, 10, 10]], float)))


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.saved = json.loads(trackid.SPLIT_JSON.read_text(encoding="utf-8"))

    def test_saved_split_is_the_fixed_one(self):
        self.assertEqual(self.saved, trackid.split_table())

    def test_no_video_on_both_sides(self):
        for subset in ("indoor", "outdoor"):
            self.assertFalse(set(self.saved["train"][subset]) & set(self.saved["test"][subset]))

    def test_all_labelled_indoor_clips_are_placed(self):
        self.assertEqual(len(self.saved["train"]["indoor"]) + len(self.saved["test"]["indoor"]), 13)

    def test_sessions_stay_apart(self):
        session = lambda clip: clip.split("_")[1][:2]
        train = {session(c) for c in self.saved["train"]["indoor"]}
        test = {session(c) for c in self.saved["test"]["indoor"]}
        self.assertFalse(train & test)

    def test_outdoor_keypoint_video_is_test_only(self):
        self.assertEqual(self.saved["test"]["outdoor"], ["IMG_0104"])
        self.assertEqual(self.saved["train"]["outdoor"], [])


if __name__ == "__main__":
    unittest.main()
