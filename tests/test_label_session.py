"""Tests for the keyboard labelling tool: the CSV round trip, resuming and the keys. No window, and only a small synthetic video."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("label_session", ROOT / "tools/label_session.py")
label_session = importlib.util.module_from_spec(spec)
spec.loader.exec_module(label_session)

HEADER = "shot_id,recording,release_frame,x1,ball_conf,real shot (Y/N),shooter,made/missed,spot (rough),notes,merged_into,review_order\n"
ROWS = ["individual_1-000100-0,individual_1,100,887.30,0.800,,,,,\"note, with comma\",,3\n",
        "individual_1-000200-0,individual_1,200,12.0,0.000,,,,,,,1\n",
        "individual_2-000300-0,individual_2,300,5.5,0.5,,,,,,,2\n",
        "4ppl_part1-000400-0,4ppl_part1,400,7.1,0.1,,,,,,,4\n"]


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "review.csv"
        self.path.write_bytes((HEADER + "".join(ROWS)).encode("utf-8"))

    def labeller(self, **options):
        review = label_session.ReviewFile(self.path)
        return label_session.Labeller(review, label_session.build_queue(review.rows, **options))

    def saved(self):
        return {row["shot_id"]: row for row in label_session.ReviewFile(self.path).rows}


class RoundTripTests(Base):
    def test_loading_and_saving_changes_no_byte(self):
        before = self.path.read_bytes()
        label_session.ReviewFile(self.path).save()
        self.assertEqual(self.path.read_bytes(), before)

    def test_every_answer_is_on_disk_at_once(self):
        labeller = self.labeller()
        labeller.press("y")
        self.assertEqual(self.saved()["individual_1-000200-0"]["real shot (Y/N)"], "Y")
        labeller.press("2")
        self.assertEqual(self.saved()["individual_1-000200-0"]["shooter"], "p2")

    def test_only_label_columns_change(self):
        labeller = self.labeller()
        for key in ("y", "1", "m", "t"):
            labeller.press(key)
        text = self.path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(text[0] + "\n", HEADER)
        self.assertEqual(text[1] + "\n", ROWS[0])
        self.assertEqual(text[2], "individual_1-000200-0,individual_1,200,12.0,0.000,Y,p1,made,top,,,1")
        self.assertEqual(text[3] + "\n", ROWS[2])

    def test_no_temporary_file_is_left(self):
        self.labeller().press("y")
        self.assertEqual([path.name for path in self.path.parent.iterdir()], ["review.csv"])

    def test_a_locked_file_keeps_the_answer_and_says_so(self):
        labeller = self.labeller()
        with mock.patch.object(label_session.os, "replace", side_effect=PermissionError):
            labeller.press("y")
        self.assertIn("NOT SAVED", labeller.message)
        self.assertEqual(labeller.row["real shot (Y/N)"], "Y")
        labeller.press("1")
        self.assertEqual(labeller.message, "")
        self.assertEqual(self.saved()["individual_1-000200-0"]["real shot (Y/N)"], "Y")


class ResumeTests(Base):
    def test_starts_at_the_first_unlabelled_row_in_sheet_order(self):
        labeller = self.labeller(videos={"individual_1", "individual_2"})
        self.assertEqual(labeller.row["shot_id"], "individual_1-000200-0")
        labeller.press("n")
        self.assertEqual(self.labeller(videos={"individual_1", "individual_2"}).row["shot_id"], "individual_2-000300-0")

    def test_a_half_labelled_row_is_offered_again(self):
        labeller = self.labeller()
        labeller.press("y")
        labeller.press("1")
        self.assertEqual(self.labeller().row["shot_id"], "individual_1-000200-0")

    def test_a_finished_y_row_is_passed(self):
        labeller = self.labeller()
        for key in ("y", "1", "x"):
            labeller.press(key)
        self.assertEqual(self.labeller().row["shot_id"], "individual_2-000300-0")

    def test_all_labelled_stops_on_the_last_row(self):
        labeller = self.labeller()
        for _ in range(4):
            labeller.press("n")
        self.assertEqual(self.labeller().row["shot_id"], "4ppl_part1-000400-0")


class QueueTests(Base):
    def test_videos_and_sheet_order(self):
        review = label_session.ReviewFile(self.path)
        chosen = label_session.build_queue(review.rows, {"individual_1", "individual_2"})
        self.assertEqual([review.rows[i]["shot_id"] for i in chosen], ["individual_1-000200-0", "individual_2-000300-0", "individual_1-000100-0"])

    def test_time_order(self):
        review = label_session.ReviewFile(self.path)
        chosen = label_session.build_queue(review.rows, {"individual_1"}, "time")
        self.assertEqual([review.rows[i]["release_frame"] for i in chosen], ["100", "200"])

    def test_only_unlabelled_leaves_out_finished_rows(self):
        self.labeller().press("n")
        review = label_session.ReviewFile(self.path)
        self.assertEqual(len(label_session.build_queue(review.rows, only_unlabelled=True)), 3)


class KeyTests(Base):
    def test_n_clears_the_row_and_moves_on(self):
        labeller = self.labeller()
        for key in ("y", "1", "m", "c", "n"):
            labeller.press(key)
        row = self.saved()["individual_1-000200-0"]
        self.assertEqual((row["real shot (Y/N)"], row["shooter"], row["made/missed"], row["spot (rough)"]), ("N", "", "", ""))
        self.assertEqual(labeller.row["shot_id"], "individual_2-000300-0")

    def test_y_stays_on_the_row(self):
        labeller = self.labeller()
        labeller.press("y")
        self.assertEqual(labeller.row["shot_id"], "individual_1-000200-0")

    def test_undo_restores_the_answer_and_the_row(self):
        labeller = self.labeller()
        labeller.press("y")
        labeller.press("1")
        labeller.press("undo")
        self.assertEqual(self.saved()["individual_1-000200-0"]["shooter"], "")
        self.assertEqual(self.saved()["individual_1-000200-0"]["real shot (Y/N)"], "Y")

    def test_undo_of_n_goes_back_and_brings_labels_back(self):
        labeller = self.labeller()
        for key in ("y", "3", "n", "undo"):
            labeller.press(key)
        self.assertEqual(labeller.row["shot_id"], "individual_1-000200-0")
        self.assertEqual(self.saved()["individual_1-000200-0"]["shooter"], "p3")

    def test_undo_with_nothing_to_undo_is_safe(self):
        labeller = self.labeller()
        labeller.press("undo")
        self.assertEqual(labeller.position, 0)

    def test_fields_need_a_y_first(self):
        labeller = self.labeller()
        labeller.press("1")
        self.assertEqual(self.saved()["individual_1-000200-0"]["shooter"], "")
        self.assertEqual(labeller.message, "Press Y first.")

    def test_arrows_stop_at_the_ends(self):
        labeller = self.labeller()
        labeller.press("previous")
        self.assertEqual(labeller.position, 0)
        for _ in range(9):
            labeller.press("next")
        self.assertEqual(labeller.position, 3)

    def test_all_spot_and_result_keys(self):
        labeller = self.labeller()
        labeller.press("y")
        for key, value in label_session.SPOT_KEYS.items():
            labeller.press(key)
            self.assertEqual(labeller.row["spot (rough)"], value)
        for key, value in label_session.RESULT_KEYS.items():
            labeller.press(key)
            self.assertEqual(labeller.row["made/missed"], value)

    def test_key_codes(self):
        self.assertEqual(label_session.key_name(ord("Y")), "y")
        self.assertEqual(label_session.key_name(ord("3")), "3")
        self.assertEqual(label_session.key_name(2424832), "previous")
        self.assertEqual(label_session.key_name(2555904), "next")
        self.assertEqual(label_session.key_name(8), "undo")
        self.assertIsNone(label_session.key_name(13))


class OnlineSourceTests(unittest.TestCase):
    ONLINE = label_session.ONLINE

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "review.csv"
        self.path.write_text(HEADER + "babic-000100-0,babic,100,1,0.5,,,,,,,1\nbabic-000200-0,babic,200,1,0.5,,,,,,,2\n", encoding="utf-8")

    def labeller(self):
        review = label_session.ReviewFile(self.path)
        return label_session.Labeller(review, label_session.build_queue(review.rows, source=self.ONLINE), self.ONLINE)

    def test_y_fills_in_the_video_as_the_shooter(self):
        labeller = self.labeller()
        labeller.press("y")
        self.assertEqual(labeller.row[label_session.SHOOTER], "babic")

    def test_a_y_without_a_result_counts_as_labelled(self):
        labeller = self.labeller()
        labeller.press("y")
        self.assertEqual(labeller.done(), 1)

    def test_a_result_can_still_be_given(self):
        labeller = self.labeller()
        labeller.press("y")
        labeller.press("m")
        self.assertEqual(labeller.row[label_session.RESULT], "made")

    def test_the_number_keys_change_nothing(self):
        labeller = self.labeller()
        labeller.press("y")
        labeller.press("2")
        self.assertEqual(labeller.row[label_session.SHOOTER], "babic")
        self.assertIn("one shooter", labeller.message)

    def test_undo_clears_the_shooter_too(self):
        labeller = self.labeller()
        labeller.press("y")
        labeller.press("undo")
        self.assertEqual((labeller.row[label_session.REAL], labeller.row[label_session.SHOOTER]), ("", ""))

    def test_the_session_still_needs_a_result(self):
        row = {label_session.REAL: "Y", label_session.SHOOTER: "p1", label_session.RESULT: ""}
        self.assertFalse(label_session.labelled(row))
        self.assertTrue(label_session.labelled(row, self.ONLINE))


class ClipTests(unittest.TestCase):
    def test_boxes_land_in_the_right_place_on_a_720p_video(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            path = folder / "video.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (1280, 720))
            for _ in range(60):
                writer.write(np.zeros((720, 1280, 3), np.uint8))
            writer.release()
            module = SimpleNamespace(video_of=lambda recording: path)
            shot = {"shot_id": "v-000030-0", "release_frame": "30", "x1": "640", "y1": "360", "x2": "1000", "y2": "600"}
            with mock.patch.object(label_session, "person_boxes", return_value={30: [640.0, 360.0, 1000.0, 600.0]}):
                label_session.write_clips("v", [shot], 30.0, 60, module, folder)
            frames, fps = label_session.read_clip("v-000030-0", folder)
        self.assertAlmostEqual(fps, 30.0, places=1)
        lit = np.argwhere(frames[30].max(axis=2) > 80)
        scale = label_session.CLIP_SIZE[0] / 1280
        self.assertAlmostEqual(lit[:, 1].min(), 640 * scale, delta=3)
        self.assertAlmostEqual(lit[:, 1].max(), 1000 * scale, delta=3)


if __name__ == "__main__":
    unittest.main()
