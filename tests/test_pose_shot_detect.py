"""Pose-only shot detection on synthetic people (image coordinates, every 2nd frame at 30 fps)."""
import unittest

import numpy as np
import pandas as pd

from courtvision.pose import shot_detect

FPS = 30.0


def person(x, lift, height=300.0):
    """Box and keypoints of a person at x. lift 0 = arm hanging, 1 = arm straight up (image y points down)."""
    box = np.array([x, 100.0, x + 120, 100 + height])
    k = np.zeros((17, 3))
    k[:, 2] = 0.9
    k[:, 0], k[:, 1] = x + 60, 100 + height / 2
    shoulder_y = 100 + 0.25 * height
    for side, sx in ((0, x + 30), (1, x + 90)):
        k[5 + side] = [sx, shoulder_y, 0.9]
        k[11 + side] = [sx, 100 + 0.55 * height, 0.9]
        k[13 + side] = [sx, 100 + 0.75 * height, 0.9]
        k[15 + side] = [sx, 100 + height, 0.9]
    # Right arm: upper arm swings from down to up; elbow straightens as it rises.
    swing = np.pi * lift
    elbow = np.array([x + 90 + 60 * np.sin(swing) * 0.2, shoulder_y + 70 * np.cos(swing)])
    bend = np.radians(80 * (1 - lift))
    forearm = np.array([np.sin(swing + bend) * 0.2, np.cos(swing + bend)])
    k[8, :2], k[10, :2] = elbow, elbow + 65 * forearm / np.linalg.norm(forearm)
    k[7, :2], k[9, :2] = [x + 30, shoulder_y + 70], [x + 30, shoulder_y + 135]   # left arm hangs
    return box, k


def video(lifts, others=()):
    """frames, times, detections for a lift profile (one value per processed frame) plus static people."""
    frames = np.arange(len(lifts)) * 2
    detections = []
    for lift in lifts:
        people = [person(300, lift)] + [person(x, 0.0) for x in others]
        boxes, keypoints = zip(*people)
        detections.append((np.array(boxes), np.array(keypoints)))
    return frames, frames / FPS, detections


def shot_profile(n=45, at=20, rise=8):
    """Arm down, a raise lasting ``rise`` processed frames peaking at index ``at``, then down again."""
    lifts = np.zeros(n)
    lifts[at - rise:at + 1] = np.linspace(0, 1, rise + 1)
    lifts[at + 1:at + 5] = 1.0
    return lifts


class ShotDetectTests(unittest.TestCase):
    def test_a_raise_from_below_the_shoulder_is_one_shot(self):
        frames, times, detections = video(shot_profile(), others=[700])
        shots = shot_detect.find_shots(frames, times, detections, FPS, n_frames=200)
        self.assertEqual(len(shots), 1)
        shot = shots.iloc[0]
        self.assertEqual(shot.side, "right")
        self.assertTrue(24 <= shot.release_frame <= 42, shot.release_frame)     # rising part, frames 24-40
        self.assertEqual(shot.window_start, max(0, shot.release_frame - 60))
        self.assertEqual(shot.window_end, shot.release_frame + 30)

    def test_arm_already_up_without_a_low_start_is_not_a_shot(self):
        lifts = np.ones(45)
        lifts[30:] = 0.0
        frames, times, detections = video(lifts)
        self.assertEqual(len(shot_detect.find_shots(frames, times, detections, FPS)), 0)

    def test_raises_closer_than_merge_time_are_one_shot(self):
        lifts = np.maximum(shot_profile(n=60, at=15, rise=5), shot_profile(n=60, at=28, rise=5))
        frames, times, detections = video(lifts)
        candidates = []
        tracks = shot_detect.extract.track_people(frames, detections)
        for i, track in enumerate(tracks):
            track["times"] = track["frames"] / FPS
            candidates += shot_detect.track_candidates(track, i)
        self.assertEqual(len(candidates), 2)                                     # two raise events ...
        self.assertEqual(len(shot_detect.find_shots(frames, times, detections, FPS)), 1)   # ... one shot
        far = np.maximum(shot_profile(n=90, at=15, rise=5), shot_profile(n=90, at=60, rise=5))
        frames, times, detections = video(far)                                   # 3 s apart: two shots
        self.assertEqual(len(shot_detect.find_shots(frames, times, detections, FPS)), 2)

    def test_raise_events_need_a_recent_low_and_a_real_rise(self):
        times = np.arange(10) / 15
        rise = np.array([-0.2, -0.1, 0.1, 0.3, 0.2, -0.1, np.nan, 0.02, 0.03, -0.2])
        self.assertEqual(shot_detect.raise_events(rise, times), [(2, 4)])        # second run peaks below 0.05

    def test_matching_is_one_to_one(self):
        labelled = pd.DataFrame({"start_frame": [100, 300], "end_frame": [150, 360]})
        to_label, to_detection = shot_detect.match([88, 110, 320, 900], labelled)
        self.assertEqual(to_label.tolist(), [-1, 0, 1, -1])                     # 110 is closest to start 100
        self.assertEqual(to_detection.tolist(), [1, 2])
        to_label, to_detection = shot_detect.match([500], labelled)
        self.assertEqual((to_label.tolist(), to_detection.tolist()), ([-1], [-1, -1]))
        to_label, _ = shot_detect.match([86, 374], labelled)                     # within the 15-frame margin
        self.assertEqual(to_label.tolist(), [0, 1])


if __name__ == "__main__":
    unittest.main()
