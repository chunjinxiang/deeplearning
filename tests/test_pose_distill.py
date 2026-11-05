"""Tests for task 12 distillation: which frames may be used, the manual flip and the label format."""
import json
import unittest

import numpy as np

from courtvision.pose import distill, trackid

RESERVED = {"IMG_3110.MOV": [(373.0, 557.0)], "IMG_3111.MOV": [(1018.0, 1202.0)]}


class BlockTests(unittest.TestCase):
    def test_reserved_ranges_come_from_the_split_with_margin(self):
        self.assertEqual(distill.reserved_ranges(), RESERVED)

    def test_blocks(self):
        block = lambda video, s: distill.block_of(video, s, RESERVED)
        self.assertEqual(block("IMG_3110.MOV", 100), "validation")
        self.assertEqual(block("IMG_3110.MOV", 181), "gap")
        self.assertEqual(block("IMG_3110.MOV", 183), "train")
        self.assertEqual(block("IMG_3110.MOV", 374), "reserved")
        self.assertEqual(block("IMG_3110.MOV", 556), "reserved")
        self.assertEqual(block("IMG_3111.MOV", 100), "train")
        self.assertEqual(block("IMG_3111.MOV", 358.5), "gap")
        self.assertEqual(block("IMG_3111.MOV", 450), "validation")
        self.assertEqual(block("IMG_3111.MOV", 1100), "reserved")

    def test_replay_clip_is_held_out(self):
        for seconds in (0, 90, 180):
            self.assertEqual(distill.block_of("IMG_3110.MOV", seconds, RESERVED), "validation")

    def test_only_the_two_recordings_are_read(self):
        self.assertEqual(distill.RECORDINGS, ("IMG_3110.MOV", "IMG_3111.MOV"))

    def test_scan_never_touches_reserved_or_gap(self):
        frames, blocks = distill.scan_frames("IMG_3110.MOV", 17916, 30.0, RESERVED, np.array([100.0, 200.0, 400.0]))
        seconds = frames / 30.0
        self.assertFalse(((seconds >= 373) & (seconds <= 557)).any())
        self.assertFalse(((seconds > 180) & (seconds < 182)).any())
        self.assertEqual(set(blocks), {"train", "validation"})

    def test_shot_windows_are_denser(self):
        frames, _ = distill.scan_frames("IMG_3110.MOV", 1800, 30.0, RESERVED, np.array([20.0]))
        inside = ((frames >= 570) & (frames <= 645)).sum()
        outside = ((frames >= 900) & (frames <= 975)).sum()
        self.assertGreater(inside, outside)

    def test_saved_manifest_keeps_out_of_reserved_ranges(self):
        if not distill.MANIFEST_JSON.is_file():
            self.skipTest("no manifest yet")
        manifest = json.loads(distill.MANIFEST_JSON.read_text(encoding="utf-8"))
        for video, row in manifest["recordings"].items():
            train, validation = (np.array(row[key]) / row["fps"] for key in ("train_frames", "validation_frames"))
            for seconds, expected in ((train, "train"), (validation, "validation")):
                self.assertEqual({distill.block_of(video, s, RESERVED) for s in seconds}, {expected})


class SelectionTests(unittest.TestCase):
    def test_keeps_stride_shots_and_small_people(self):
        frames = np.array([10, 15, 25, 35, 45])
        keep = distill.select_frames(frames, frames / 10.0, [0.5, 0.5, 0.1, 0.5, 0.5], np.array([4.5]))
        np.testing.assert_array_equal(keep, [True, False, True, True, True])


class FlipTests(unittest.TestCase):
    def setUp(self):
        self.boxes = np.array([[100.0, 50.0, 200.0, 300.0]])
        keypoints = np.zeros((1, 17, 3))
        keypoints[0, :, 0] = 100 + 5 * np.arange(17)
        keypoints[0, :, 1] = 60 + 10 * np.arange(17)
        keypoints[0, :, 2] = 0.9
        self.keypoints = keypoints

    def mirror(self, width):
        boxes = self.boxes.copy()
        boxes[:, [0, 2]] = width - 1 - self.boxes[:, [2, 0]]
        keypoints = self.keypoints[:, trackid.COCO_FLIP].copy()
        keypoints[..., 0] = width - 1 - keypoints[..., 0]
        return boxes, keypoints

    def test_flip_back_returns_the_original(self):
        boxes, keypoints = distill.flip_back(*self.mirror(640), 640)
        np.testing.assert_allclose(boxes, self.boxes)
        np.testing.assert_allclose(keypoints, self.keypoints)

    def test_merge_averages_matched_detections(self):
        boxes, keypoints = self.mirror(640)
        keypoints[..., 1] += 4
        merged = distill.merge_flip((self.boxes, np.array([0.8]), self.keypoints), (boxes, np.array([0.6]), keypoints), 640)
        self.assertAlmostEqual(merged[1][0], 0.7)
        np.testing.assert_allclose(merged[2][0, :, 1], self.keypoints[0, :, 1] + 2)

    def test_merge_keeps_an_unmatched_detection(self):
        far = (np.array([[400.0, 50.0, 500.0, 300.0]]), np.array([0.6]), self.keypoints.copy())
        merged = distill.merge_flip((self.boxes, np.array([0.8]), self.keypoints), far, 640)
        np.testing.assert_allclose(merged[2], self.keypoints)
        self.assertAlmostEqual(merged[1][0], 0.8)

    def test_merge_with_nothing_detected(self):
        empty = (np.zeros((0, 4)), np.zeros(0), np.zeros((0, 17, 3)))
        self.assertEqual(len(distill.merge_flip(empty, empty, 640)[0]), 0)


class RecipeTests(unittest.TestCase):
    def test_the_two_students_differ_only_in_trackid_frames(self):
        self.assertEqual(distill.RECIPES["own"], ("images/own_train",))
        self.assertEqual(distill.RECIPES["own+trackid"], ("images/own_train", "images/indoor_train"))

    def test_data_file_names_the_shared_validation_split(self):
        for recipe in distill.RECIPES:
            path = distill.write_data_yaml(recipe)
            text = path.read_text(encoding="utf-8")
            self.assertIn("val: images/own_val", text)
            self.assertIn("kpt_shape: [17, 3]", text)
            self.assertIn(f"flip_idx: {trackid.COCO_FLIP}", text)

    def test_run_names(self):
        self.assertEqual(distill.run_name("own+trackid", 960), "distill-own-trackid-960")


class LabelTests(unittest.TestCase):
    def test_line_is_relative_with_zeros_where_invisible(self):
        keypoints = np.zeros((1, 17, 3))
        keypoints[0, 5] = [50, 25, 0.9]
        keypoints[0, 6] = [80, 30, 0.2]
        visibility = np.where(keypoints[:, :, 2] >= distill.JOINT_CONF, 2, 0)
        line = distill.label_lines(np.array([[0.0, 0.0, 100.0, 50.0]]), keypoints, visibility, 100, 50)[0].split()
        self.assertEqual(len(line), 5 + 17 * 3)
        self.assertEqual(line[0], "0")
        np.testing.assert_allclose([float(v) for v in line[1:5]], [0.5, 0.5, 1.0, 1.0])
        joint = lambda j: line[5 + 3 * j:8 + 3 * j]
        np.testing.assert_allclose([float(v) for v in joint(5)], [0.5, 0.5, 2])
        np.testing.assert_allclose([float(v) for v in joint(6)], [0, 0, 0])

    def test_teacher_lines_drop_unsure_people(self):
        boxes = np.array([[0, 0, 10, 10], [0, 0, 20, 20]], float)
        lines = distill.teacher_lines(boxes, np.array([0.9, 0.3]), np.zeros((2, 17, 3)), 100, 100)
        self.assertEqual(len(lines), 1)

    def test_person_lines_use_only_shared_joints(self):
        points = np.column_stack([np.linspace(10, 19, 10), np.linspace(20, 80, 10)])
        lines, boxes = distill.person_lines({"a": points}, np.array([[5, 10, 30, 90]], float), 100, 100)
        values = lines[0].split()
        self.assertEqual(sum(values[7 + 3 * j] != "0" for j in range(17)), 8)
        np.testing.assert_array_equal(boxes, [[5, 10, 30, 90]])

    def test_unlabelled_people_skip_the_players(self):
        found = (np.array([[0, 0, 10, 20], [50, 0, 60, 20], [52, 2, 61, 21]], float),)
        kept = distill.unlabelled_people(found, np.array([[49, 0, 61, 22]], float))
        np.testing.assert_array_equal(kept, [0])


if __name__ == "__main__":
    unittest.main()
