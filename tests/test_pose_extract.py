"""Tracking and shooter-selection checks on synthetic boxes and keypoints; no video or model."""
import unittest

import cv2
import numpy as np

from courtvision.pose import extract


def person(x, wrist_rise=0.0, height=100.0, conf=0.9):
    """Box and COCO17 keypoints for a person standing at x; wrists wrist_rise box heights above shoulders."""
    box = np.array([x, 100.0, x + 50, 100 + height])
    keypoints = np.zeros((17, 3))
    keypoints[:, 0] = x + 25
    keypoints[:, 1] = 100 + height / 2
    keypoints[:, 2] = conf
    keypoints[[5, 6], 1] = 100 + 0.25 * height                       # shoulders
    keypoints[[9, 10], 1] = 100 + 0.25 * height - wrist_rise * height  # wrists
    keypoints[[11, 12], 1] = 100 + 0.55 * height                     # hips
    keypoints[[5, 11], 0], keypoints[[6, 12], 0] = x + 10, x + 40
    return box, keypoints


def frame_of(*people):
    if not people:
        return np.zeros((0, 4)), np.zeros((0, 17, 3))
    boxes, keypoints = zip(*people)
    return np.array(boxes), np.array(keypoints)


class ExtractTests(unittest.TestCase):
    def test_clamp_window(self):
        self.assertEqual(extract.clamp_window(100, 150, 1000, before=30), (70, 165))
        self.assertEqual(extract.clamp_window(10, 50, 1000, before=30), (0, 65))
        self.assertEqual(extract.clamp_window(950, 990, 1000, before=30), (920, 999))
        self.assertEqual(extract.clamp_window(100, 150, 1000), (40, 165))   # default: 2 s pre-roll

    def test_box_iou(self):
        a = [[0, 0, 10, 10]]
        iou = extract.box_iou(a, [[0, 0, 10, 10], [20, 20, 30, 30], [5, 0, 15, 10], [0, 0, 0, 0]])
        np.testing.assert_allclose(iou, [[1.0, 0.0, 1 / 3, 0.0]])
        self.assertEqual(extract.box_iou(np.zeros((0, 4)), a).shape, (0, 1))

    def test_tracking_follows_two_people_and_bridges_a_short_gap(self):
        frames = list(range(10))
        detections = []
        for f in frames:
            left, right = person(100 + 2 * f), person(400 - 2 * f)
            detections.append(frame_of(left) if f in (4, 5) else frame_of(right, left))  # right missing twice
        tracks = extract.track_people(frames, detections)
        self.assertEqual(len(tracks), 2)
        lengths = sorted(len(t["frames"]) for t in tracks)
        self.assertEqual(lengths, [8, 10])
        for track in tracks:
            self.assertTrue(np.all(np.diff(track["boxes"][:, 0]) != 0))  # each track keeps one person
            self.assertEqual(track["keypoints"].shape[1:], (17, 3))

    def test_long_gap_or_far_jump_starts_a_new_track(self):
        frames = [0, 1, 2, 10, 11]
        detections = [frame_of(person(100)) for _ in frames]
        self.assertEqual(len(extract.track_people(frames, detections, max_gap=5)), 2)
        frames = [0, 1, 2]
        detections = [frame_of(person(100)), frame_of(person(100)), frame_of(person(600))]
        self.assertEqual(len(extract.track_people(frames, detections)), 2)

    def test_wrist_rise_ignores_low_confidence_joints(self):
        box, keypoints = person(0, wrist_rise=0.4)
        keypoints[9, 2] = 0.1  # left wrist unreliable
        rise = extract.wrist_rise(keypoints[None], box[None])
        self.assertTrue(np.isnan(rise[0, 0]))
        self.assertAlmostEqual(rise[0, 1], 0.4)

    def tracks(self, shooter_rise, other_rise, frames=range(20)):
        frames = list(frames)
        detections = [frame_of(person(100, shooter_rise if 5 <= f <= 15 else 0.0),
                               person(400, other_rise)) for f in frames]
        return extract.track_people(frames, detections)

    def test_shooter_is_the_track_with_the_highest_wrists(self):
        tracks = self.tracks(0.5, 0.1)
        choice = extract.select_shooter(tracks, 5, 15)
        self.assertEqual(tracks[choice["shooter"]]["boxes"][0, 0], 100)
        self.assertEqual(tracks[choice["runner_up"]]["boxes"][0, 0], 400)
        self.assertAlmostEqual(choice["shooter_score"], 0.5)
        self.assertFalse(choice["ambiguous"])

    def test_only_the_labelled_window_counts_for_the_choice(self):
        frames = list(range(20))
        detections = [frame_of(person(100, 0.5 if f >= 16 else 0.0), person(400, 0.3)) for f in frames]
        tracks = extract.track_people(frames, detections)
        choice = extract.select_shooter(tracks, 5, 15)
        self.assertEqual(tracks[choice["shooter"]]["boxes"][0, 0], 400)

    def test_short_false_detection_cannot_be_the_shooter(self):
        # A 'person' detected in the hoop for 3 frames with high wrists, vs the real shooter.
        frames = list(range(40))
        detections = [frame_of(person(100, 0.2), *([person(600, 0.9)] if 20 <= f < 23 else []))
                      for f in frames]
        tracks = extract.track_people(frames, detections)
        choice = extract.select_shooter(tracks, 10, 30)
        self.assertEqual(tracks[choice["shooter"]]["boxes"][0, 0], 100)
        self.assertIsNone(choice["runner_up"])
        # A shooter hidden for most of the labelled window still competes if tracked long enough.
        hidden = [frame_of(person(100, 0.3)) if f < 14 else frame_of(person(400, 0.0)) for f in frames]
        tracks = extract.track_people(frames, hidden)
        choice = extract.select_shooter(tracks, 10, 30)
        self.assertEqual(tracks[choice["shooter"]]["boxes"][0, 0], 100)

    def test_close_or_missing_raises_are_ambiguous(self):
        close = extract.select_shooter(self.tracks(0.5, 0.45), 5, 15)
        self.assertTrue(close["ambiguous"])
        self.assertIn("runner-up", close["reason"])
        low = extract.select_shooter(self.tracks(-0.1, -0.2), 5, 15)
        self.assertTrue(low["ambiguous"])
        self.assertIn("above its shoulder", low["reason"])
        nobody = extract.select_shooter([], 5, 15)
        self.assertEqual((nobody["shooter"], nobody["ambiguous"]), (None, True))

    def test_count_jumps(self):
        steady = [[0, 0, 50, 100], [5, 0, 55, 100], [10, 0, 60, 100]]
        self.assertEqual(extract.count_jumps(steady), 0)
        self.assertEqual(extract.count_jumps(steady + [[200, 0, 250, 100]]), 1)
        self.assertEqual(extract.count_jumps(steady[:1]), 0)

    def test_shot_quality_and_dense_arrays(self):
        tracks = self.tracks(0.5, 0.1)
        choice = extract.select_shooter(tracks, 5, 15)
        shooter = tracks[choice["shooter"]]
        frames = list(range(25))  # window longer than the track
        quality = extract.shot_quality(frames, shooter, choice)
        self.assertAlmostEqual(quality["shooter_found_fraction"], 20 / 25)
        self.assertEqual((quality["status"], quality["track_jumps"]), ("ok", 0))
        self.assertAlmostEqual(quality["arm_conf"], 0.9)
        keypoints, boxes = extract.dense(shooter, frames)
        self.assertEqual(keypoints.shape, (25, 17, 3))
        self.assertTrue(np.isnan(boxes[20:]).all() and np.isfinite(boxes[:20]).all())
        lost = extract.shot_quality(list(range(40)), shooter, choice)
        self.assertEqual(lost["status"], "failed")
        self.assertIn("found in 50%", lost["reason"])
        # A long pre-roll without the shooter does not count when quality is measured on the core window.
        core = extract.shot_quality(list(range(-30, 20)), shooter, choice, core=(0, 19))
        self.assertEqual((core["status"], core["n_frames"], core["shooter_found_fraction"]), ("ok", 20, 1.0))
        unseen = extract.shot_quality(list(range(40)), shooter, choice, core=(25, 39))
        self.assertEqual(unseen["status"], "failed")

    def test_torso_colour(self):
        image = np.zeros((300, 300, 3), np.uint8)
        box, keypoints = person(100)
        x1, y1, x2, y2 = extract.torso_box(keypoints)
        self.assertTrue(110 < x1 < x2 < 140 and 125 < y1 < y2 < 155)
        image[100:200, 100:150] = (0, 0, 200)                   # red shirt in BGR
        image[130:135, 100:150] = (5, 0, 200)                   # slightly purple-red stripe
        hue, saturation, value = extract.torso_hsv([image], [keypoints])
        self.assertTrue(hue < 5 or hue > 175)
        self.assertGreater(saturation, 200)
        navy = np.full((300, 300, 3), (90, 30, 20), np.uint8)
        hue, _, _ = extract.torso_hsv([navy], [keypoints])
        self.assertAlmostEqual(hue, cv2.cvtColor(navy[:1, :1], cv2.COLOR_BGR2HSV)[0, 0, 0], delta=1)
        keypoints[11, 2] = 0.0
        self.assertIsNone(extract.torso_hsv([image], [keypoints]))


if __name__ == "__main__":
    unittest.main()
