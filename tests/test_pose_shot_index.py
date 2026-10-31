"""Shot index checks on synthetic label CSVs and a tiny generated video."""
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from courtvision.pose import shot_index

FIELDS = ["shot_id", "session_id", "video_id", "start_frame", "end_frame", "outcome", "label_source"]


def write_csv(path, rows, fields=FIELDS):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def shot(shot_id, start, end, outcome="made", label="assistant_video_review", video="clip.avi"):
    return dict(shot_id=shot_id, session_id="s", video_id=video, start_frame=start, end_frame=end,
                outcome=outcome, label_source=label)


class ShotIndexTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        video = self.root / "videos/clip.avi"
        video.parent.mkdir()
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (32, 32))
        for _ in range(60):
            writer.write(np.zeros((32, 32, 3), np.uint8))
        writer.release()
        self.sha = hashlib.sha256(video.read_bytes()).hexdigest()
        (self.root / "selection.json").write_text(json.dumps({"clip_sha256": self.sha}))

    def tearDown(self):
        self.folder.cleanup()

    def source(self, name="a", recording="rec_1", versions=("a/labels.csv",), footage="own", **extra):
        return dict(name=name, recording_id=recording, footage=footage, versions=list(versions),
                    sha256=("selection.json", "clip_sha256"), **extra)

    def build(self, *sources, verify=True):
        return shot_index.build_shot_index(self.root, list(sources), verify_hashes=verify)

    def test_newest_version_wins_once_and_records_its_file(self):
        write_csv(self.root / "a/labels.csv", [shot(1, 0, 10, "missed"), shot(2, 20, 30)])
        write_csv(self.root / "a/labels_v2.csv", [shot(1, 0, 12, "missed")])
        index, report = self.build(self.source(versions=("a/labels.csv", "a/labels_v2.csv")))
        self.assertEqual(list(index.shot_uid), ["a_001", "a_002"])
        first = index.iloc[0]
        self.assertEqual((first.end_frame, first.source_csv), (12, "a/labels_v2.csv"))
        self.assertEqual(index.iloc[1].source_csv, "a/labels.csv")
        self.assertEqual(list(index.columns), shot_index.COLUMNS)
        self.assertEqual(index.fps.iloc[0], 30)
        self.assertEqual(report.status.tolist(), ["indexed"])

    def test_human_verified_rules(self):
        write_csv(self.root / "a/labels.csv", [
            shot(1, 0, 5, label="manual_video_review"), shot(2, 6, 10, label="live_observation"),
            shot(3, 11, 15, label="assistant_review_user_confirmed"), shot(4, 16, 20),
            shot(5, 21, 25)])
        write_csv(self.root / "a/review.csv",
                  [{"shot_id": 4, "status": "outcome_confirmed_by_user", "outcome": "made"},
                   {"shot_id": 5, "status": "assistant_draft", "outcome": "made"}],
                  fields=["shot_id", "status", "outcome"])
        review = ("a/review.csv", "status", {"outcome_confirmed_by_user"}, "outcome")
        index, _ = self.build(self.source(review=review))
        self.assertEqual(index.human_verified.tolist(), [True, True, True, True, False])
        self.assertEqual(index.outcome_source.iloc[3], "assistant_video_review")

    def test_review_that_disagrees_with_labels_is_an_error(self):
        write_csv(self.root / "a/labels.csv", [shot(1, 0, 5, "made")])
        write_csv(self.root / "a/review.csv", [{"shot_id": 1, "status": "x", "outcome": "missed"}],
                  fields=["shot_id", "status", "outcome"])
        with self.assertRaisesRegex(ValueError, "disagrees"):
            self.build(self.source(review=("a/review.csv", "status", {"x"}, "outcome")))

    def test_missing_excluded_and_changed_videos_are_reported_not_indexed(self):
        write_csv(self.root / "a/labels.csv", [shot(1, 0, 5), shot(2, 0, 5, video="gone.mp4"),
                                               shot(3, 0, 5, video="public.mp4")])
        index, report = self.build(self.source(excluded={"public.mp4": "public clip"}))
        self.assertEqual(index.video_id.tolist(), ["clip.avi"])
        self.assertEqual(dict(zip(report.video_id, report.status)),
                         {"clip.avi": "indexed", "gone.mp4": "blocked", "public.mp4": "excluded"})
        (self.root / "selection.json").write_text(json.dumps({"clip_sha256": "0" * 64}))
        index, report = self.build(self.source(excluded={"public.mp4": "public clip"}))
        self.assertTrue(index.empty)
        self.assertIn("sha256", report.set_index("video_id").note["clip.avi"])

    def test_recordings_group_clips_from_several_sources(self):
        write_csv(self.root / "a/labels.csv", [shot(1, 0, 5)])
        write_csv(self.root / "b/labels.csv", [shot(1, 10, 15)])
        index, _ = self.build(self.source(), self.source("b", versions=("b/labels.csv",)),
                              verify=False)
        self.assertEqual(index.recording_id.tolist(), ["rec_1", "rec_1"])
        self.assertEqual(index.source.tolist(), ["own", "own"])
        self.assertEqual(index.shot_uid.tolist(), ["a_001", "b_001"])

    def test_footage_source_is_recorded_per_recording(self):
        write_csv(self.root / "a/labels.csv", [shot(1, 0, 5)])
        write_csv(self.root / "b/labels.csv", [shot(1, 10, 15)])
        index, _ = self.build(self.source(),
                              self.source("b", "rec_2", ("b/labels.csv",), footage="external_unconfirmed"),
                              verify=False)
        self.assertEqual(dict(zip(index.recording_id, index.source)),
                         {"rec_1": "own", "rec_2": "external_unconfirmed"})

    def test_confirmed_player_ids_are_copied(self):
        write_csv(self.root / "a/labels.csv", [shot(1, 0, 5), shot(2, 6, 10), shot(3, 11, 15)])
        labels = self.root / shot_index.PLAYER_LABELS
        write_csv(labels, [{"shot_uid": "a_001", "player_id": "red"}, {"shot_uid": "a_002", "player_id": ""}],
                  fields=["shot_uid", "player_id"])
        index, _ = self.build(self.source())
        self.assertEqual(index.player_id.tolist(), ["red", None, None])
        write_csv(labels, [{"shot_uid": "a_001", "player_id": "purple"}], fields=["shot_uid", "player_id"])
        with self.assertRaisesRegex(ValueError, "unexpected player_id"):
            self.build(self.source())

    def test_training_shots_are_own_footage_with_ok_pose(self):
        index = pd.DataFrame({"shot_uid": ["a", "b", "c", "d"],
                              "source": ["own", "own", "external_unconfirmed", "own"]})
        quality = pd.DataFrame({"shot_uid": ["a", "b", "c"], "status": ["ok", "ambiguous", "ok"]})
        self.assertEqual(shot_index.training_shots(index, quality).shot_uid.tolist(), ["a"])

    def test_window_past_the_end_of_the_video_is_an_error(self):
        write_csv(self.root / "a/labels.csv", [shot(1, 50, 60)])
        with self.assertRaisesRegex(ValueError, "ends after the video"):
            self.build(self.source())

    def test_checks(self):
        write_csv(self.root / "a/labels.csv", [shot(1, 0, 5), shot(2, 6, 10)])
        index, _ = self.build(self.source())
        shot_index.check_shot_index(index, self.root)  # a clean index passes
        cases = {
            "duplicate shot_uid": index.assign(shot_uid="a_001"),
            "start_frame >= end_frame": index.assign(end_frame=[5, 6]),
            "overlap": index.assign(start_frame=[0, 5]),
            "missing videos": index.assign(video_path="videos/nothing.mp4"),
        }
        for message, broken in cases.items():
            with self.assertRaisesRegex(ValueError, message):
                shot_index.check_shot_index(broken, self.root)
        other_video = pd.concat([index, index.assign(shot_uid=["b_001", "b_002"], video_id="other")])
        shot_index.check_shot_index(other_video, self.root)  # same frames in another video is fine


if __name__ == "__main__":
    unittest.main()
