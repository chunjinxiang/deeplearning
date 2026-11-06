"""Tests of the online test videos' intake. No video is read here."""
import ast
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from courtvision.pose import online, session

FPS = 30.0
SCORERS = {"baselines", "fusion", "upper", "upper_eval", "motionbert", "evaluate", "generalisation", "live", "faults"}


class LockedVideoTests(unittest.TestCase):
    def test_the_module_imports_no_scorer(self):
        tree = ast.parse(Path(online.__file__).read_text(encoding="utf-8"))
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names |= {alias.name.split(".")[-1] for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                names |= {alias.name for alias in node.names} | {(node.module or "").split(".")[-1]}
        self.assertEqual(names & SCORERS, set())

    def test_every_source_has_one_prefix(self):
        prefixes = [source["prefix"] for source in online.SOURCES.values()]
        self.assertEqual(len(set(prefixes)), len(online.SOURCES))

    def test_an_excluded_video_leaves_only_a_reason(self):
        for row in online.excluded_rows():
            self.assertEqual(set(row), {"recording", "note"})
            self.assertIn("consent", row["note"])


class JumpTests(unittest.TestCase):
    def test_a_one_frame_change_is_a_jump(self):
        diff = np.full(300, 0.5)
        diff[0], diff[100] = 0.0, 20.0
        self.assertEqual(online.jumps(diff, FPS).tolist(), [100])

    def test_a_small_jump_in_a_still_picture_counts_only_above_the_minimum(self):
        diff = np.full(300, 0.1)
        diff[100], diff[200] = 1.0, 3.0
        self.assertEqual(online.jumps(diff, FPS).tolist(), [200])

    def test_steady_movement_is_no_jump(self):
        self.assertEqual(len(online.jumps(np.full(300, 6.0), FPS)), 0)

    def test_a_new_scene_is_a_cut(self):
        self.assertEqual(online.jump_kind((0.0, 0.0, 1.0), 0.6, True), "cut")
        self.assertEqual(online.jump_kind(None, 0.6, True), "cut")

    def test_a_foot_past_the_lens_is_no_cut(self):
        self.assertEqual(online.jump_kind(None, 0.6, False), "local")

    def test_a_small_shift_of_the_picture_is_a_wobble(self):
        self.assertEqual(online.jump_kind((1.0, 0.5, 1.0), 0.03, False), "wobble")

    def test_a_text_appearing_is_local(self):
        self.assertEqual(online.jump_kind((0.0, 0.0, 1.0), 0.02, False), "local")

    def test_the_camera_shift_is_taken_out_of_the_change(self):
        generator = np.random.default_rng(1)
        image = cv2.GaussianBlur(generator.integers(0, 255, (110, 320)).astype(np.uint8), (5, 5), 0)
        moved = np.roll(image, 3, axis=1)
        self.assertGreater(online.changed_share(image, moved, None), online.changed_share(image, moved, (3.0, 0.0, 1.0)) + 0.05)


class StretchTests(unittest.TestCase):
    def test_an_intro_and_outro_are_left_out(self):
        similar = np.zeros(200, bool)
        similar[20:180] = True
        self.assertEqual(online.similar_stretch(similar, 0.5), (20, 179))

    def test_a_short_run_does_not_start_the_stretch(self):
        similar = np.zeros(200, bool)
        similar[4:8] = True
        similar[30:190] = True
        self.assertEqual(online.similar_stretch(similar, 0.5), (30, 189))

    def test_a_gap_inside_the_stretch_stays_inside(self):
        similar = np.ones(200, bool)
        similar[90:95] = False
        self.assertEqual(online.similar_stretch(similar, 0.5), (0, 199))

    def test_nothing_similar_gives_none(self):
        self.assertIsNone(online.similar_stretch(np.zeros(50, bool), 0.5))

    def test_snap_moves_to_a_near_cut_only(self):
        self.assertEqual(online.snap(10.4, np.array([10.0, 50.0])), 10.0)
        self.assertEqual(online.snap(20.0, np.array([10.0, 50.0])), 20.0)
        self.assertEqual(online.snap(20.0, np.array([])), 20.0)

    def test_an_intro_card_is_far_from_the_typical_frame(self):
        generator = np.random.default_rng(0)
        court = generator.integers(0, 255, (18, 32)).astype(np.uint8)
        samples = np.stack([court] * 100)
        samples[:10] = 255 - court
        gap, limit = online.typical_gap(samples)
        self.assertTrue((gap[:10] > limit).all() and (gap[10:] <= limit).all())


class RepeatTests(unittest.TestCase):
    def test_every_second_frame_repeated_is_about_half(self):
        diff = np.tile([0.0, 2.0], 150)
        self.assertGreater(online.repeat_share(diff, FPS), 0.4)

    def test_normal_movement_has_no_repeats(self):
        self.assertEqual(online.repeat_share(np.full(300, 2.0), FPS), 0.0)


class CameraTests(unittest.TestCase):
    @staticmethod
    def scene():
        generator = np.random.default_rng(1)
        return cv2.GaussianBlur(generator.integers(0, 255, (180, 320)).astype(np.uint8), (5, 5), 0)

    def test_a_still_camera_has_no_shift(self):
        image = self.scene()
        dx, dy, scale = online.camera_shift(image, image.copy())
        self.assertLess(max(abs(dx), abs(dy)), 0.05)
        self.assertAlmostEqual(scale, 1.0, places=2)

    def test_a_pan_is_measured(self):
        image = self.scene()
        moved = np.roll(image, 6, axis=1)
        dx, dy, _ = online.camera_shift(image[:, 20:300], moved[:, 20:300])
        self.assertAlmostEqual(dx, 6.0, delta=0.3)
        self.assertLess(abs(dy), 0.3)

    def test_blank_frames_give_none(self):
        self.assertIsNone(online.camera_shift(np.zeros((180, 320), np.uint8), np.zeros((180, 320), np.uint8)))

    def test_the_words_follow_the_amount(self):
        self.assertTrue(online.describe_camera([1, 2], [(0.1, 0, 1), (0, 0.1, 1)], [(0, 0), (0.5, 0)], 320).startswith("fixed"))
        self.assertTrue(online.describe_camera([1, 2], [(4, 0, 1), (0.1, 0, 1)], [(0, 0), (4, 0)], 320).startswith("shake"))
        self.assertTrue(online.describe_camera(list(range(6)), [(8, 0, 1)] * 6, [(0, 0), (48, 0)], 320).startswith("moves"))
        self.assertTrue(online.describe_camera([], [], [], 320).startswith("unknown"))

    def test_small_steps_that_add_up_are_not_drift(self):
        line = online.describe_camera(list(range(1000)), [(0.06, 0, 1)] * 1000, [(0, 0), (0.1, 0)], 320)
        self.assertTrue(line.startswith("fixed: drift 0.0%"))

    def test_the_path_compares_with_the_first_frame(self):
        image = self.scene()
        samples = np.stack([image, image, image, np.roll(image, 4, axis=1)])
        path = online.camera_path(samples[:, :, 20:300], np.arange(4.0), 0.0, 3.0)
        self.assertLess(abs(path[1][0]), 0.1)


class ManifestTests(unittest.TestCase):
    FOUND = {"start": 3.0, "end": 100.0, "source": "auto", "frames": 3000, "camera": "fixed", "repeats": 0.0}
    INFO = {"duration_s": 100.0, "resolution": "1920x1080", "fps": 30.0}

    def row(self, recording="babic", found=None, info=None):
        with mock.patch.object(online, "video_of", return_value=Path("video.mp4")):
            return online.manifest_row(recording, found or self.FOUND, info or self.INFO, "abc")

    def test_a_licence_is_never_guessed(self):
        self.assertEqual(self.row()["licence"], online.NO_LICENCE)

    def test_a_length_far_from_the_page_is_noted(self):
        self.assertIn("The page gives 943 s", self.row()["note"])

    def test_a_varying_frame_rate_is_noted(self):
        self.assertIn("frame rate may vary", self.row(found={**self.FOUND, "frames": 2500})["note"])

    def test_columns_are_complete(self):
        self.assertEqual(list(self.row()), online.MANIFEST_COLUMNS)


class ProbeTests(unittest.TestCase):
    def test_a_video_without_a_start_time_is_fine(self):
        text = "Duration: 00:01:40.00, start: 0.000000\n"
        capture = mock.Mock()
        capture.get.side_effect = lambda code: {cv2.CAP_PROP_FRAME_WIDTH: 1280, cv2.CAP_PROP_FRAME_HEIGHT: 720, cv2.CAP_PROP_FPS: 25.0, cv2.CAP_PROP_FRAME_COUNT: 2500}[code]
        with mock.patch.object(session.cv2, "VideoCapture", return_value=capture), mock.patch.object(session.subprocess, "run", return_value=mock.Mock(stderr=text)):
            found = session.probe("video.mp4")
        self.assertIsNone(found["recorded_utc"])
        self.assertEqual(found["duration_s"], 100.0)


if __name__ == "__main__":
    unittest.main()
