"""Release detection on synthetic throws (3D with a ball, and 2D image coordinates)."""
import unittest

import numpy as np

from courtvision.pose import release
from courtvision.pose.kinematics import JOINTS, UP_IMAGE
from courtvision.pose.spl import COCO17_INDEX, SPLTrial

T, FPS = 60, 30


def arm_motion(n=T, release_at=30):
    """Right arm rises and straightens until release_at, then follows through higher; left arm stays down.

    Returns COCO17 points [n, 17, 3] in feet (z up).
    """
    p = np.zeros((n, 17, 3))
    p[:, JOINTS["shoulder"][1]] = [0.6, 0, 5.0]
    p[:, JOINTS["shoulder"][0]] = [-0.6, 0, 5.0]
    p[:, JOINTS["hip"][0]], p[:, JOINTS["hip"][1]] = [-0.3, 0, 3.0], [0.3, 0, 3.0]
    p[:, JOINTS["elbow"][0]], p[:, JOINTS["wrist"][0]] = [-0.6, 0, 4.0], [-0.6, 0, 3.0]
    for f in range(n):
        lift = min(f / release_at, 1.0)                        # 0 -> 1 at release
        bend = np.radians(90 * (1 - lift))                      # elbow 90 deg -> straight
        elbow = np.array([0.6, 0, 5.0 + lift])                  # upper arm rises
        p[f, JOINTS["elbow"][1]] = elbow
        p[f, JOINTS["wrist"][1]] = elbow + [0, np.sin(bend), np.cos(bend)]
        if f > release_at:                                      # follow-through keeps the wrist rising
            p[f, JOINTS["wrist"][1]] += [0, 0, 0.01 * (f - release_at)]
    return p


def spl_trial(points, ball):
    joints = np.full((len(points), 69, 3), np.nan)
    joints[:, list(COCO17_INDEX)] = points
    return SPLTrial("P9", "2025-01-01", "T0001", FPS, np.arange(len(points)) / FPS, joints,
                    np.asarray(ball, float), "made", 45.0, 0.0, 0.0)


def ball_track(points, release_at=30):
    """Ball in the right hand until release, then flying away and up."""
    ball = points[:, JOINTS["wrist"][1]] + [0, 0.3, 0.3]
    for f in range(release_at + 1, len(points)):
        ball[f] = ball[release_at] + [0, 0.8 * (f - release_at), 0.4 * (f - release_at) - 0.02 * (f - release_at) ** 2]
    return ball


class BallReleaseTests(unittest.TestCase):
    def test_release_is_highest_ball_near_a_wrist(self):
        points = arm_motion()
        r = release.ball_release(spl_trial(points, ball_track(points)))
        self.assertTrue(r.found)
        self.assertEqual((r.hand, r.frame), ("right", 31))   # last frame the ball is within 1.5 ft
        self.assertAlmostEqual(r.time, 31 / FPS)
        self.assertGreater(r.hand_margin, 1.0)

    def test_missing_ball_frames_are_ignored(self):
        points = arm_motion()
        ball = ball_track(points)
        ball[31] = np.nan                                     # the true answer is missing
        r = release.ball_release(spl_trial(points, ball))
        self.assertEqual(r.frame, 30)

    def test_reasons_when_no_release(self):
        points = arm_motion()
        r = release.ball_release(spl_trial(points, np.full((T, 3), np.nan)))
        self.assertEqual((r.found, r.reason), (False, "no ball positions"))
        r = release.ball_release(spl_trial(points, np.tile([20.0, 20.0, 20.0], (T, 1))))
        self.assertIn("never within 1.5 ft", r.reason)

    def test_hand_margin_shows_a_near_tie(self):
        points = arm_motion()
        points[:, JOINTS["wrist"][0]] = points[:, JOINTS["wrist"][1]] + [0.02, 0, 0]   # both hands on the ball
        r = release.ball_release(spl_trial(points, ball_track(points)))
        self.assertLess(r.hand_margin, 0.05)


class BallFreeReleaseTests(unittest.TestCase):
    def test_release_is_first_extended_elbow_frame_not_the_wrist_peak(self):
        points = arm_motion()
        r = release.ballfree_release(points, np.arange(T) / FPS)
        self.assertEqual(r.hand, "right")
        self.assertTrue(24 <= r.frame <= 30, r.frame)        # elbow within 15 deg of straight
        self.assertLess(r.frame, T - 1)                       # not the follow-through peak
        strict = release.ballfree_release(points, np.arange(T) / FPS, elbow_tolerance=1)
        self.assertGreater(strict.frame, r.frame)

    def test_straight_arm_hanging_down_does_not_set_the_maximum(self):
        points = arm_motion(release_at=40)
        points[:5, JOINTS["elbow"][1]] = [0.6, 0, 4.0]       # arm hanging straight (180 deg), wrist low
        points[:5, JOINTS["wrist"][1]] = [0.6, 0, 3.0]
        r = release.ballfree_release(points, np.arange(T) / FPS)
        self.assertTrue(r.found, r.reason)
        self.assertTrue(30 <= r.frame <= 40, r.frame)

    def test_side_and_search_window(self):
        points = arm_motion()
        left = release.ballfree_release(points, np.arange(T) / FPS, side="left")
        self.assertEqual((left.found, left.reason), (False, "wrist never above shoulder"))
        early = release.ballfree_release(points, np.arange(T) / FPS, search=(0, 15))
        self.assertTrue(early.frame <= 15)

    def test_image_coordinates_and_missing_joints(self):
        points = arm_motion()
        # Side view (camera along x) so the forearm bend is visible; image y points down.
        image = np.stack([points[..., 1] * 100, 800 - points[..., 2] * 100], axis=-1)
        r = release.ballfree_release(image, np.arange(T) / FPS, up=UP_IMAGE)
        self.assertTrue(24 <= r.frame <= 30, r.frame)
        hidden = image.copy()
        hidden[:, JOINTS["elbow"][1]] = np.nan
        r = release.ballfree_release(hidden, np.arange(T) / FPS, side="right", up=UP_IMAGE)
        self.assertEqual(r.reason, "elbow angle unavailable")
        hidden[:, JOINTS["wrist"][1]] = np.nan
        r = release.ballfree_release(hidden, np.arange(T) / FPS, side="right", up=UP_IMAGE)
        self.assertEqual(r.reason, "shoulder or wrist not visible")


class OwnShotReleaseTests(unittest.TestCase):
    def test_searches_the_labelled_window_plus_15_frames_in_video_frame_numbers(self):
        points = arm_motion()
        # As saved by extraction: pixels (side view, y down) with confidence, frames 100..159 of a video.
        keypoints = np.concatenate([np.stack([points[..., 1] * 100, 800 - points[..., 2] * 100], axis=-1),
                                    np.ones((T, 17, 1))], axis=-1)
        frames = np.arange(100, 100 + T)
        r = release.own_shot_release(frames, frames / FPS, keypoints, start_frame=140, end_frame=150)
        self.assertTrue(124 <= frames[r.frame] <= 130, frames[r.frame])   # found 15 frames before the label
        late = release.own_shot_release(frames, frames / FPS, keypoints, start_frame=150, end_frame=155)
        self.assertGreaterEqual(frames[late.frame], 135)                  # cannot look before 150 - 15
        keypoints[..., 2] = 0.1                                           # nothing confident
        self.assertFalse(release.own_shot_release(frames, frames / FPS, keypoints, 140, 150).found)

    def test_a_known_side_overrides_the_wrist_that_rises_highest(self):
        points = arm_motion()
        keypoints = np.concatenate([np.stack([points[..., 1] * 100, 800 - points[..., 2] * 100], axis=-1),
                                    np.ones((T, 17, 1))], axis=-1)
        frames = np.arange(100, 100 + T)
        free = release.own_shot_release(frames, frames / FPS, keypoints, 140, 150)
        self.assertEqual(release.own_shot_release(frames, frames / FPS, keypoints, 140, 150, side=free.hand).frame, free.frame)
        other = "left" if free.hand == "right" else "right"
        forced = release.own_shot_release(frames, frames / FPS, keypoints, 140, 150, side=other)
        self.assertTrue(not forced.found or forced.hand == other)


if __name__ == "__main__":
    unittest.main()
