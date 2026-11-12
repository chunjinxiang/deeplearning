"""Tests for the 6 Nov session intake. None of them reads session footage."""
import ast
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from courtvision.pose import session

ROOT = Path(__file__).resolve().parents[1]
SCORERS = {"baselines", "combined", "comparator", "dense", "evaluate", "fusion", "generalisation", "lifting", "live", "models", "motionbert",
           "score_diagnosis", "train", "viewaug"}


class LockedFootageTests(unittest.TestCase):
    def test_the_module_imports_no_scorer(self):
        tree = ast.parse((ROOT / "courtvision/pose/session.py").read_text(encoding="utf-8"))
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                names |= {node.module.rsplit(".", 1)[-1], *(alias.name for alias in node.names)}
            elif isinstance(node, ast.Import):
                names |= {alias.name.rsplit(".", 1)[-1] for alias in node.names}
        self.assertEqual(names & SCORERS, set())


class RecordingIdTests(unittest.TestCase):
    def test_individual_recordings_lose_their_names(self):
        ids = session.recording_ids(["individual_ann_bo", "individual_cy_di", "3ppl", "4ppl_part1"])
        self.assertEqual(list(ids), ["individual_1", "individual_2", "3ppl", "4ppl_part1"])
        self.assertEqual(ids["individual_2"], "individual_cy_di")

    def test_numbering_follows_the_given_order(self):
        self.assertEqual(session.recording_ids(["individual_b", "individual_a"])["individual_1"], "individual_b")

    def test_names_get_shooter_ids_in_first_seen_order(self):
        self.assertEqual(session.names_in(["individual_ann_bo", "3ppl", "individual_cy_ann"]), {"ann": "p1", "bo": "p2", "cy": "p3"})


class ManifestTests(unittest.TestCase):
    def test_committed_file_uses_the_id(self):
        path = Path("individual_ann_bo.MOV")
        details = {"duration_s": 1.0, "resolution": "1920x1080", "fps": 30.0, "frames": 30, "recorded_utc": "2026-11-06T01:00:00Z"}
        with mock.patch.object(session, "probe", return_value=details), mock.patch.object(session, "digest", return_value="0" * 64):
            row = session.manifest_row(path, "individual_1", "A")
        self.assertEqual(row["file"], "A/individual_1.MOV")
        self.assertNotIn("ann", " ".join(str(value) for value in row.values()))

    def test_columns_cover_the_task(self):
        for column in ("file", "phone", "recording", "duration_s", "resolution", "fps", "sha256"):
            self.assertIn(column, session.MANIFEST_COLUMNS)


class CandidateTests(unittest.TestCase):
    @staticmethod
    def shot(seconds, x, rise=0.3, track=0, frame=None):
        return {"release_time": seconds, "release_frame": frame if frame is not None else round(seconds * 30), "track": track, "side": "right",
                "peak_rise": rise, "box": [x, 100.0, x + 100.0, 400.0]}

    def test_two_people_releasing_together_stay_two_shots(self):
        shots = session.join_tracks([self.shot(10.0, 100, track=1), self.shot(10.1, 900, track=2)])
        self.assertEqual(len(shots), 2)

    def test_a_broken_track_of_one_person_is_joined(self):
        shots = session.join_tracks([self.shot(10.0, 100, 0.2, track=1), self.shot(10.3, 110, 0.5, track=2)])
        self.assertEqual(len(shots), 1)
        self.assertEqual(shots[0]["track"], 2)

    def test_the_same_place_later_is_another_shot(self):
        self.assertEqual(len(session.join_tracks([self.shot(10.0, 100), self.shot(20.0, 100)])), 2)

    def test_merging_is_per_track(self):
        tracks = [{"frames": np.arange(0, 40, 2.0)}, {"frames": np.arange(0, 40, 2.0)}]
        found = [[self.shot(1.0, 100, track=0)], [self.shot(1.0, 900, track=1)]]
        with mock.patch.object(session.extract, "track_people", return_value=tracks), \
                mock.patch.object(session.shot_detect, "track_candidates", side_effect=found):
            shots = session.track_shots([], [], 30.0)
        self.assertEqual(sorted(shot["track"] for shot in shots), [0, 1])

    def test_ids_depend_on_frame_and_box_position(self):
        rows = session.shot_rows([self.shot(10.0, 900, track=7, frame=300), self.shot(10.0, 100, track=3, frame=300)], "3ppl", 30.0, 1000)
        self.assertEqual([row["shot_id"] for row in rows], ["3ppl-000300-0", "3ppl-000300-1"])
        self.assertEqual(rows[0]["track"], 3)

    def test_windows_stay_inside_the_video(self):
        rows = session.shot_rows([self.shot(0.5, 100, frame=15), self.shot(33.0, 100, frame=990)], "3ppl", 30.0, 1000)
        self.assertEqual((rows[0]["window_start"], rows[0]["window_end"]), (0, 45))
        self.assertEqual((rows[1]["window_start"], rows[1]["window_end"]), (930, 999))

    def test_window_matches_the_shot_detector(self):
        row = session.shot_rows([self.shot(10.0, 100, frame=300)], "3ppl", 30.0, 1000)[0]
        self.assertEqual((row["window_start"], row["window_end"]), (240, 330))


class ReviewTests(unittest.TestCase):
    @staticmethod
    def table(*ids):
        return pd.DataFrame({"shot_id": list(ids), "release_frame": range(len(ids))})

    def test_a_first_run_has_empty_owner_columns(self):
        review = session.merge_review(None, self.table("a"))
        self.assertTrue(review[session.OWNER_COLUMNS].isna().all(axis=None))

    def test_a_rerun_keeps_labels_ids_and_order(self):
        old = session.merge_review(None, self.table("a", "b"))
        old.loc[0, "shooter"] = "p2"
        review = session.merge_review(old, self.table("a", "b"))
        self.assertEqual(list(review.shot_id), ["a", "b"])
        self.assertEqual(review.loc[0, "shooter"], "p2")

    def test_only_new_ids_are_added(self):
        old = session.merge_review(None, self.table("a"))
        old.loc[0, "notes"] = "kept"
        review = session.merge_review(old, self.table("a", "c"))
        self.assertEqual(list(review.shot_id), ["a", "c"])
        self.assertEqual(review.loc[0, "notes"], "kept")

    def test_a_row_added_by_hand_survives_a_rerun(self):
        old = session.merge_review(None, self.table("a", "m-1"))
        self.assertIn("m-1", list(session.merge_review(old, self.table("a")).shot_id))

    def test_the_task_columns_are_there(self):
        self.assertEqual(session.OWNER_COLUMNS, ["real shot (Y/N)", "shooter", "made/missed", "spot (rough)", "notes"])

    def test_strips_cover_load_release_and_follow_through(self):
        table = pd.DataFrame({"shot_id": ["a"], "release_frame": [100]})
        wanted = session.strip_frames(table, 30.0, 1000)
        self.assertEqual(sorted(wanted), [82, 100, 109])
        self.assertEqual(wanted[100], [("a", "release")])

    def test_strip_frames_stay_inside_the_video(self):
        table = pd.DataFrame({"shot_id": ["a"], "release_frame": [998]})
        self.assertEqual(max(session.strip_frames(table, 30.0, 1000)), 999)

    def test_crop_stays_inside_the_frame(self):
        self.assertEqual(session.crop_area((10, 10, 110, 310), (1080, 1920, 3)), (0, 0, 410, 385))


class RaisedArmTests(unittest.TestCase):
    @staticmethod
    def people(count, raised):
        """``count`` people, ``raised`` of them with the wrist well above the shoulder (image y points down)."""
        boxes, keypoints = np.tile([0.0, 0.0, 100.0, 300.0], (count, 1)), np.zeros((count, 17, 3))
        keypoints[..., 2] = 1.0
        keypoints[:, [5, 6], 1] = 100.0
        keypoints[:, [9, 10], 1] = 150.0
        keypoints[:raised, 9, 1] = 20.0
        keypoints[:raised, 10, 1] = 20.0
        return boxes, keypoints

    def scene(self, raised_per_frame):
        return np.arange(len(raised_per_frame)) * 2, [self.people(4, raised) for raised in raised_per_frame]

    def test_a_long_stretch_is_found(self):
        frames, detections = self.scene([0] * 10 + [3] * 30 + [0] * 10)
        self.assertEqual(session.raised_stretches(frames, detections, 30.0), [(20, 78, 3)])

    def test_one_person_is_not_a_stretch(self):
        frames, detections = self.scene([1] * 40)
        self.assertEqual(session.raised_stretches(frames, detections, 30.0), [])

    def test_a_short_moment_is_dropped(self):
        frames, detections = self.scene([0] * 5 + [2] * 5 + [0] * 5)
        self.assertEqual(session.raised_stretches(frames, detections, 30.0), [])

    def test_a_short_gap_is_bridged(self):
        frames, detections = self.scene([2] * 12 + [0] * 3 + [2] * 12)
        self.assertEqual(len(session.raised_stretches(frames, detections, 30.0)), 1)

    def test_frames_with_nobody_are_fine(self):
        frames = np.arange(40) * 2
        self.assertEqual(session.raised_stretches(frames, [(np.zeros((0, 4)), np.zeros((0, 17, 3)))] * 40, 30.0), [])


class PoseFileTests(unittest.TestCase):
    def test_all_people_of_all_frames_are_saved(self):
        boxes = np.arange(8.0).reshape(2, 4)
        keypoints = np.arange(102.0).reshape(2, 17, 3)
        detections = [(boxes, keypoints), (np.zeros((0, 4)), np.zeros((0, 17, 3))), (boxes[:1], keypoints[:1])]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "shot.npz"
            session.save_window(path, [5, 6, 7], detections)
            frames, loaded = session.load_window(path)
        np.testing.assert_array_equal(frames, [5, 6, 7])
        self.assertEqual([len(found[0]) for found in loaded], [2, 0, 1])
        np.testing.assert_allclose(loaded[0][1], keypoints)

    def test_a_window_with_nobody_is_saved(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "shot.npz"
            session.save_window(path, [5], [(np.zeros((0, 4)), np.zeros((0, 17, 3)))])
            self.assertEqual(len(session.load_window(path)[1][0][0]), 0)

    def test_both_models_are_the_ones_named_in_the_task(self):
        self.assertEqual(session.POSE_MODELS["accurate"], ("yolo11m-pose", 1280))
        self.assertEqual(session.POSE_MODELS["lite"], ("distill-own-trackid-960", 960))


def claps(times, seconds=60.0, rate=session.AUDIO_RATE, seed=0):
    """Quiet noise with a short decaying burst at each time."""
    rng = np.random.default_rng(seed)
    audio = rng.normal(0, 0.002, int(seconds * rate)).astype(np.float32)
    burst = (rng.normal(0, 0.8, rate // 50) * np.exp(-np.arange(rate // 50) / (rate / 400))).astype(np.float32)
    for moment in times:
        start = int(moment * rate)
        audio[start:start + len(burst)] += burst
    return audio


class SyncTests(unittest.TestCase):
    TIMES = [3.1, 3.9, 5.2, 11.7, 19.3, 28.4]

    def test_lag_is_found_when_b_starts_earlier(self):
        a, b = claps(self.TIMES), claps([t + 4.25 for t in self.TIMES], seed=1)
        lag, strength = session.best_lag(a, b)
        self.assertAlmostEqual(lag, 4.25, delta=0.003)
        self.assertGreater(strength, session.MIN_STRENGTH)

    def test_lag_is_negative_when_b_starts_later(self):
        a, b = claps([t + 2.0 for t in self.TIMES]), claps(self.TIMES, seed=1)
        self.assertAlmostEqual(session.best_lag(a, b)[0], -2.0, delta=0.003)

    def test_noise_alone_is_not_trusted(self):
        self.assertLess(session.best_lag(claps([]), claps([], seed=1))[1], session.MIN_STRENGTH)

    def test_refining_keeps_the_true_lag(self):
        a, b = claps(self.TIMES), claps([t + 4.2513 for t in self.TIMES], seed=1)
        coarse = session.best_lag(a, b)[0]
        self.assertAlmostEqual(session.refine_lag(a, b, coarse), 4.2513, delta=0.0011)

    def test_small_drift_is_ignored(self):
        self.assertEqual(session.fit_drift([120, 240, 360], [0.0, 0.001, 0.002], 400, 1 / 30), 0.0)

    def test_real_drift_is_measured(self):
        self.assertAlmostEqual(session.fit_drift([120, 240, 360], [0.012, 0.024, 0.036], 1200, 1 / 30), 1e-4, places=6)

    def test_too_few_checks_give_no_drift(self):
        self.assertEqual(session.fit_drift([120, 240], [0.0, 0.5], 400, 1 / 30), 0.0)

    def test_time_mapping_uses_offset_and_drift(self):
        self.assertAlmostEqual(session.to_phone_b(100.0, 2.0, 1e-3), 102.1)

    def test_sync_pair_reads_a_known_shift(self):
        full_a, full_b = claps(self.TIMES, 100.0), claps([t + 1.5 for t in self.TIMES], 100.0, seed=1)
        rate = session.AUDIO_RATE

        def read(path, start=0.0, seconds=None):
            audio = full_a if path == "a" else full_b
            first = int(start * rate)
            return audio[first:first + int(seconds * rate)]

        with mock.patch.object(session, "read_audio", side_effect=read):
            row = session.sync_pair("a", "b", 100.0, 30.0)
        self.assertAlmostEqual(row["offset_s"], 1.5, delta=0.002)
        self.assertTrue(row["trusted"])


class ClockTests(unittest.TestCase):
    def test_phone_b_starting_first_gives_a_positive_offset(self):
        self.assertEqual(session.clock_offset("2026-11-06T01:26:02Z", "2026-11-06T01:25:06Z"), 56.0)

    def test_the_search_stays_near_the_clocks(self):
        a, b = claps([3.1, 3.9, 5.2, 11.7]), claps([53.1, 53.9, 55.2, 61.7, 3.0], 70.0, seed=1)
        self.assertAlmostEqual(session.best_lag(a, b, around=50.0)[0], 50.0, delta=0.003)

    def test_a_phone_that_started_a_minute_early_still_syncs(self):
        times = [3.1, 3.9, 5.2, 11.7, 19.3, 28.4]
        full_a, full_b = claps(times, 100.0), claps([t + 56.0 for t in times], 160.0, seed=1)
        rate = session.AUDIO_RATE

        def read(path, start=0.0, seconds=None):
            audio = full_a if path == "a" else full_b
            first = int(start * rate)
            return audio[first:first + int(seconds * rate)]

        with mock.patch.object(session, "read_audio", side_effect=read):
            row = session.sync_pair("a", "b", 100.0, 30.0, 56.0)
        self.assertAlmostEqual(row["offset_s"], 56.0, delta=0.002)


class ShooterMatchTests(unittest.TestCase):
    @staticmethod
    def person(rise_at_release, x=100.0, raised=True, side=9):
        """A 300 px person whose wrist starts below the shoulder and rises at frame 60, in 90 frames."""
        frames = np.arange(0, 90, 1.0)
        keypoints = np.zeros((90, 17, 3))
        keypoints[..., 2] = 1.0
        keypoints[:, [5, 6], 1] = 150.0
        keypoints[:, [9, 10], 1] = 200.0
        if raised:
            keypoints[50:70, side, 1] = 150.0 - rise_at_release * 300.0
        return {"frames": frames, "boxes": np.tile([x, 100.0, x + 100.0, 400.0], (90, 1)), "keypoints": keypoints}

    def test_the_shooting_arm_is_the_one_read(self):
        left, right = self.person(0.3, side=9), self.person(0.3, side=10)
        self.assertEqual(len(session.arm_candidates([left], 60, 30.0, "left")), 1)
        self.assertEqual(len(session.arm_candidates([right], 60, 30.0, "left")), 0)

    def test_someone_standing_still_is_not_a_candidate(self):
        self.assertEqual(session.arm_candidates([self.person(0.3, raised=False)], 60, 30.0, "left"), [])

    def test_a_small_lift_is_not_a_candidate(self):
        self.assertEqual(session.arm_candidates([self.person(0.05)], 60, 30.0, "left"), [])

    def test_highest_first(self):
        found = session.arm_candidates([self.person(0.2, 100.0), self.person(0.4, 900.0)], 60, 30.0, "left")
        self.assertEqual(found[0][1]["boxes"][0, 0], 900.0)

    def test_nobody_rising_is_no_arm(self):
        self.assertEqual(session.choose_shooter([], []), ("no_arm", None))

    def test_one_person_rising_is_confident(self):
        self.assertEqual(session.choose_shooter(["a"], [None]), ("confident", 0))

    def test_colour_breaks_a_tie(self):
        self.assertEqual(session.choose_shooter(["a", "b"], [0.5, 0.2]), ("colour", 1))

    def test_close_colours_stay_ambiguous(self):
        self.assertEqual(session.choose_shooter(["a", "b"], [0.25, 0.2]), ("ambiguous", None))

    def test_no_colour_stays_ambiguous(self):
        self.assertEqual(session.choose_shooter(["a", "b"], [None, None]), ("ambiguous", None))

    def test_a_poor_colour_match_stays_ambiguous(self):
        self.assertEqual(session.choose_shooter(["a", "b"], [0.7, 0.95]), ("ambiguous", None))

    def test_a_red_shirt_is_closer_to_red_than_to_blue(self):
        keypoints = np.zeros((17, 3))
        keypoints[[5, 6, 11, 12], 2] = 1.0
        keypoints[[5, 6, 11, 12], :2] = [[10, 10], [40, 10], [10, 50], [40, 50]]
        red, blue = np.zeros((60, 60, 3), np.uint8), np.zeros((60, 60, 3), np.uint8)
        red[..., 2], blue[..., 0] = 220, 220
        same = session.colour_distance(session.torso_histogram(red, keypoints), session.torso_histogram(red, keypoints))
        other = session.colour_distance(session.torso_histogram(red, keypoints), session.torso_histogram(blue, keypoints))
        self.assertLess(same, other)

    def test_unseen_hips_give_no_colour(self):
        self.assertIsNone(session.torso_histogram(np.zeros((60, 60, 3), np.uint8), np.zeros((17, 3))))


class PhoneBTests(unittest.TestCase):
    @staticmethod
    def review():
        return pd.DataFrame({"shot_id": ["a", "b", "c"], "recording": ["r", "r", "other"], "release_s": [10.0, 99.5, 10.0], "window_start": [240, 2925, 240],
                             "window_end": [330, 3015, 330], "shooter": ["p1", None, None]})

    def columns(self):
        videos = pd.DataFrame({"recording": ["r"], "fps": [30.0]})
        with mock.patch.object(session, "phone_a", return_value=videos):
            return session.add_phone_b_columns(self.review(), {"r": {"offset_s": 2.0, "drift_ms_per_min": 0.0}}, {"r": 30.0}, {"r": 3000})

    def test_columns_are_only_added(self):
        review = self.columns()
        pd.testing.assert_frame_equal(review[list(self.review().columns)], self.review())
        self.assertEqual(review.loc[0, "phone_b_release_frame"], 360)
        self.assertEqual((review.loc[0, "phone_b_window_start"], review.loc[0, "phone_b_window_end"]), (300, 390))

    def test_shots_outside_phone_b_stay_empty(self):
        review = self.columns()
        self.assertTrue(pd.isna(review.loc[1, "phone_b_release_frame"]))
        self.assertTrue(pd.isna(review.loc[2, "phone_b_release_frame"]))

    def test_no_files_stops_with_a_message(self):
        videos = pd.DataFrame({"recording": ["r"], "fps": [30.0]})
        with mock.patch.object(session, "phone_a", return_value=videos), mock.patch.object(session, "video_of", return_value=None), \
                mock.patch.object(session, "log") as said:
            self.assertEqual(session.phone_b(), 2)
        self.assertIn("No phone B files", said.call_args[0][0])


class BallTests(unittest.TestCase):
    FPS = 30.0

    def track(self, frames=range(0, 61), wrist=(500.0, 300.0), nose=(500.0, 340.0), box=(450.0, 300.0, 550.0, 700.0)):
        """A person with a raised wrist, 400 px tall, in every frame. Release is frame 30."""
        count = len(frames)
        keypoints = np.zeros((count, 17, 3))
        keypoints[..., 2] = 1.0
        keypoints[:, 0, :2] = nose
        keypoints[:, [9, 10], :2] = wrist
        keypoints[:, 6, :2] = (500.0, 400.0)
        keypoints[:, 8, :2] = (500.0, 350.0)
        return {"frames": np.array(list(frames), float), "boxes": np.tile(np.array(box, float), (count, 1)), "keypoints": keypoints}

    @staticmethod
    def balls(path):
        """{frame: (centres, scores)} from {frame: (x, y)}."""
        return {frame: (np.array([point], float), np.array([0.6])) for frame, point in path.items()}

    def test_a_ball_leaving_the_hand_and_rising_is_an_attempt(self):
        path = {30: (500, 300), 36: (520, 200), 42: (540, 100)}
        near, rises, score = session.ball_check(self.track(), 30, self.FPS, self.balls(path))
        self.assertTrue(near and rises)
        self.assertAlmostEqual(score, 0.6)

    def test_a_ball_held_overhead_does_not_rise(self):
        near, rises, _ = session.ball_check(self.track(wrist=(500.0, 280.0)), 30, self.FPS, self.balls({30: (500, 270), 40: (500, 270)}))
        self.assertTrue(near)
        self.assertFalse(rises)

    def test_a_ball_far_from_the_hands_at_release_is_not_near(self):
        near, rises, _ = session.ball_check(self.track(), 30, self.FPS, self.balls({30: (1500, 300), 40: (1500, 100)}))
        self.assertFalse(near)
        self.assertTrue(rises)

    def test_no_ball_is_no_attempt(self):
        self.assertEqual(session.ball_check(self.track(), 30, self.FPS, {}), (False, False, 0.0))

    def test_a_ball_above_the_head_too_late_does_not_count(self):
        self.assertFalse(session.ball_check(self.track(frames=range(0, 90)), 30, self.FPS, self.balls({65: (900, 100)}))[1])

    def test_a_raised_straight_arm_is_more_shot_like_than_a_low_bent_one(self):
        high = session.shot_likeness(self.track(), 30, self.FPS, "right")
        low = self.track(wrist=(450.0, 350.0))
        self.assertGreater(high, session.shot_likeness(low, 30, self.FPS, "right"))
        self.assertLessEqual(high, 1.0)

    def test_unseen_joints_give_zero_shot_likeness(self):
        track = self.track()
        track["keypoints"][..., 2] = 0.0
        self.assertEqual(session.shot_likeness(track, 30, self.FPS, "right"), 0.0)

    def test_the_candidate_is_linked_to_the_track_on_its_box(self):
        boxes = [np.array([[100.0, 100.0, 200.0, 400.0], [900.0, 100.0, 1000.0, 400.0]]) for _ in range(5)]
        detections = [(box, np.zeros((2, 17, 3))) for box in boxes]
        track = session.person_track(np.arange(5.0), detections, [905, 100, 1000, 400], 2)
        self.assertEqual(track["boxes"][0, 0], 900.0)
        self.assertIsNone(session.person_track(np.arange(5.0), detections, [1500, 100, 1600, 400], 2))

    def row(self, shot_id, seconds, x, rise):
        return {"shot_id": shot_id, "release_s": seconds, "release_frame": round(seconds * 30), "peak_rise": rise, "x1": x, "y1": 300.0, "x2": x + 100, "y2": 700.0}

    def test_one_person_within_the_limit_is_merged_into_the_highest_rise(self):
        tracks = {"a": self.track(), "b": self.track()}
        merged = session.merged_into([self.row("a", 0.5, 450.0, 0.2), self.row("b", 1.0, 450.0, 0.4)], tracks)
        self.assertEqual(merged, {"a": "b"})

    def test_two_people_at_one_moment_are_not_merged(self):
        tracks = {"a": self.track(), "b": self.track(box=(900.0, 300.0, 1000.0, 700.0))}
        self.assertEqual(session.merged_into([self.row("a", 1.0, 450.0, 0.2), self.row("b", 1.0, 900.0, 0.4)], tracks), {})

    def test_sorting_keeps_every_row_in_the_asked_order(self):
        review = pd.DataFrame({"shot_id": list("abcdef"), "recording": ["4ppl_part1", "individual_1", "individual_1", "individual_2", "individual_1", "3ppl"],
                               "ball_attempt": ["Y", "N", "Y", "Y", "Y", "N"], "ball_rises": ["Y", "N", "Y", "Y", "Y", "N"], "merged_into": [None, None, None, None, "c", None],
                               "shot_likeness": [0.9, 0.9, 0.2, 0.8, 0.95, 0.1], "review_order": [0] * 6})
        ordered = session.sort_review(review)
        self.assertEqual(list(ordered.shot_id), ["d", "c", "e", "b", "a", "f"])
        self.assertEqual(list(ordered.review_order), [1, 2, 3, 4, 5, 6])
        self.assertEqual(len(ordered), len(review))

    def test_rises_only_rows_follow_the_ys_of_their_group(self):
        review = pd.DataFrame({"shot_id": list("abcde"), "recording": ["individual_1", "individual_1", "individual_1", "3ppl", "3ppl"],
                               "ball_attempt": ["N", "N", "Y", "N", "Y"], "ball_rises": ["N", "Y", "Y", "Y", "Y"], "merged_into": [None] * 5,
                               "shot_likeness": [0.9, 0.1, 0.5, 0.5, 0.5], "review_order": [0] * 5})
        self.assertEqual(list(session.sort_review(review).shot_id), ["c", "b", "a", "e", "d"])

    def test_only_the_frames_around_release_are_read(self):
        frames = session.ball_frames(pd.DataFrame({"release_frame": [10, 500]}), 30.0, 510)
        self.assertEqual((frames[0], frames[-1]), (0, 509))
        self.assertIn(40, frames)
        self.assertNotIn(41, frames)


if __name__ == "__main__":
    unittest.main()
