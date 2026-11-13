"""UI/state/export tests. Generated media only; no stock or held-out decoding."""
from copy import deepcopy
from pathlib import Path
import json
import tempfile
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from courtvision.backend.contracts import BackendError
from courtvision.backend.detection import DetectionBatch
from courtvision.backend.service import CourtVisionService
from courtvision.court_registration_v2.video_tracking import NAMES
from tools import backend_walkthrough as ui


POINTS = {n: dict(x=x, y=y, visibility="visible") for n, (x, y) in
          zip(NAMES, [(80, 65), (240, 65), (80, 170), (240, 170)])}
ORIENTATION = dict(visible_end="end_0", end_anchor="synthetic basket",
                   side_0_anchor="synthetic wall", side_1_anchor="synthetic entrance")


class FixtureDetector:
    def detect(self, frame, index, timestamp):
        return DetectionBatch([dict(xyxy=[140, 130, 180, 190], confidence=.9, player_id=None)],
                              source="synthetic_test_only")


class PickerTests(unittest.TestCase):
    def test_native_scaling_numbered_order_undo_reset_and_toolbar_rejection(self):
        state = ui.PickerState(3840, 2160, 1280, 720)
        self.assertFalse(state.click(10, 740))
        for x, y in [(10, 20), (30, 40), (50, 60), (70, 80)]:
            self.assertTrue(state.click(x, y))
        np.testing.assert_allclose(state.xy[0], [31, 61])
        self.assertFalse(state.click(90, 90))
        self.assertEqual(list(state.named()), NAMES)
        # Perimeter A,B,C,D maps to the unchanged contract order A,D,B,C.
        self.assertEqual(state.named()[NAMES[1]]["x"], 211)
        self.assertEqual(state.named()[NAMES[3]]["x"], 151)
        state.undo()
        with self.assertRaises(ValueError):
            state.named()
        state.reset()
        self.assertEqual(state.xy, [])

    def test_desktop_callback_accepts_only_after_four_clicks(self):
        # Drive real callback/control loop with a mocked window, NOT an OS click test.
        hooks = {}
        calls = iter([ord("u"), ord("r"), 13])
        def callback(title, fn):
            hooks["mouse"] = fn
        def wait(ms):
            key = next(calls)
            for x, y in [(10, 10), (90, 10), (10, 70), (90, 70)]:
                hooks["mouse"](cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
            return key
        with patch.object(cv2, "namedWindow"), patch.object(cv2, "setMouseCallback", side_effect=callback), \
             patch.object(cv2, "imshow"), patch.object(cv2, "waitKeyEx", side_effect=wait), \
             patch.object(cv2, "getWindowProperty", return_value=1), patch.object(cv2, "destroyWindow"):
            points = ui.pick_corners(np.zeros((80, 100, 3), np.uint8))
        self.assertEqual(points[NAMES[0]], dict(x=10., y=10., visibility="visible"))

    def test_cancel_does_not_return_partial_points(self):
        with patch.object(cv2, "namedWindow"), patch.object(cv2, "setMouseCallback"), \
             patch.object(cv2, "imshow"), patch.object(cv2, "waitKeyEx", return_value=27), \
             patch.object(cv2, "destroyWindow"):
            self.assertIsNone(ui.pick_corners(np.zeros((80, 100, 3), np.uint8)))


class StateTests(unittest.TestCase):
    def setUp(self):
        # Test-only source is generated; the production catalog/rights gates are not changed.
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        a = np.random.default_rng(2).integers(40, 210, (240, 320, 3), dtype=np.uint8)
        b = np.zeros_like(a)
        self.video = self.folder / "synthetic_cut.avi"
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"MJPG"), 25., (320, 240))
        assert writer.isOpened()
        for im in [a, b, a, a]:
            writer.write(im)
        writer.release()
        self.run = ui.WalkthroughRun.__new__(ui.WalkthroughRun)
        self.run.service = CourtVisionService(self.folder / "service", detector=FixtureDetector())
        self.run.session = self.run.service.create_session(str(self.video), rights_confirmed=True)
        self.run.sid = self.run.session["session_id"]
        self.run.path, self.run.mode, self.run.output = self.video, "B", self.folder
        self.run.reference_index = None
        self.run.points, self.run.orientation = {}, {}
        self.run.locked_orientation = None
        self.run.preview_result = self.run.preview_signature = self.run.confirmed_signature = None
        self.run.exports, self.run.closed, self.run.attempt = {}, False, None

    def tearDown(self):
        self.run.close()
        self.tmp.cleanup()

    def draft(self, index=0):
        self.run.reference(index)
        self.run.set_draft(POINTS, ORIENTATION)
        return self.run.preview()

    def wait(self):
        for _ in range(100):
            status = self.run.service.get_session(self.run.sid)["processing"]
            if status["status"] not in {"queued", "processing"}:
                # Wait for the backend finally block before another mutation.
                time.sleep(.05)
                return status
            time.sleep(.02)
        self.fail("Synthetic job did not finish")

    def test_manual_mode_starts_empty_and_cannot_use_court_a_fixture(self):
        self.run.reference(0)
        self.assertEqual(self.run.points, {})
        self.assertEqual(self.run.orientation, {})
        with self.assertRaises(ValueError):
            self.run.reference(0, use_fixture=True)

    def test_confirmation_stale_input_and_invalid_geometry(self):
        with self.assertRaises(ValueError):
            self.run.process(3)
        self.draft()
        for reviewer, confirmed in [(None, False), ("tester", False)]:
            with self.assertRaises(BackendError):
                self.run.confirm(reviewer, confirmed)
        self.run.points[NAMES[0]]["x"] += 1
        with self.assertRaisesRegex(ValueError, "stale"):
            self.run.confirm("tester", True)
        self.run.set_draft(POINTS, ORIENTATION)
        self.run.preview()
        self.run.confirm(orientation_confirmed=True)
        self.run.points[NAMES[0]]["x"] += 1
        with self.assertRaises(ValueError):
            self.run.process(3)
        bad = deepcopy(POINTS)
        bad[NAMES[0]]["x"] = -1
        self.run.set_draft(bad, ORIENTATION)
        with self.assertRaises(BackendError):
            self.run.preview()
        with self.assertRaises(ValueError):
            self.run.process(3)

    def test_failure_null_export_and_reinitialization_preserves_old_run(self):
        self.draft()
        self.run.confirm("synthetic tester", True)
        self.run.process(3)
        failed = self.wait()
        self.assertEqual(failed["status"], "reinitialization_required")
        old = self.run.export(csv=True)
        rows = [json.loads(l) for l in (old["directory"] / "frame_results.jsonl").read_text().splitlines()]
        self.assertIsNone(rows[-1]["players"][0]["court_xy"])
        self.assertFalse(rows[-1]["registration"]["valid"])
        self.assertTrue((old["directory"] / "players.csv").is_file())
        old_bytes = (old["directory"] / "frame_results.jsonl").read_bytes()
        self.run.reference(2)
        self.assertEqual(self.run.points, {})
        self.assertEqual(self.run.orientation, ORIENTATION)
        with self.assertRaises(ValueError):
            self.run.process(3)
        with self.assertRaises(ValueError):
            self.run.set_draft(POINTS, dict(ORIENTATION, side_0_anchor="changed"))
        self.run.set_draft(POINTS, ORIENTATION)
        self.run.preview()
        self.run.confirm("synthetic tester", True)
        self.run.process(3)
        good = self.wait()
        self.assertEqual(good["status"], "completed")
        self.assertEqual(good["requested_range"], [2, 3])
        new = self.run.export()
        self.assertNotEqual(old["directory"], new["directory"])
        self.assertEqual((old["directory"] / "frame_results.jsonl").read_bytes(), old_bytes)
        self.assertTrue(new["video"].is_file())

    def test_long_range_requires_acknowledgement_and_end_is_explicit(self):
        self.draft()
        self.run.confirm("synthetic tester", True)
        self.run.session["video"]["total_frames"] = 1000
        with self.assertRaises(ValueError):
            self.run.process(None)
        with self.assertRaisesRegex(ValueError, "601"):
            self.run.process(600)

    def test_export_rejects_changed_source_instead_of_overlaying_stale_positions(self):
        self.draft(2)
        self.run.confirm('synthetic tester', True)
        self.run.process(3)
        self.assertEqual(self.wait()['status'], 'completed')
        with self.video.open('ab') as stream:
            stream.write(b'changed source')
        with self.assertRaisesRegex(BackendError, 'Video changed'):
            self.run.export()

    def test_no_people_export_is_readable_and_not_fabricated(self):
        self.run.service.detector.detect = lambda *args: DetectionBatch([], source="synthetic_test_only")
        self.run.reference(2)
        self.run.set_draft(POINTS, ORIENTATION)
        self.run.preview()
        self.run.confirm("synthetic tester", True)
        self.run.process(3)
        self.assertEqual(self.wait()["status"], "completed")
        bundle = self.run.export(csv=True)
        self.assertEqual(bundle["summary"]["player_observations"], 0)
        self.assertTrue(bundle["players"].empty)
        table = ui.pd.read_csv(bundle["directory"] / "players.csv")
        self.assertEqual(list(table.columns), ui.PLAYER_COLUMNS)
        self.assertTrue(table.empty)
        self.assertEqual(len(bundle["frames"]), 2)
        tracks = ui.pd.read_csv(bundle["directory"] / "tracks.csv")
        self.assertTrue(tracks.empty)
        self.assertEqual(list(tracks.columns), ui.TRACK_COLUMNS)


if __name__ == "__main__":
    unittest.main()
