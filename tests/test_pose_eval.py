"""Tests for task 12 evaluation: matching, PCK, OKS and the bootstrap, on made-up skeletons."""
import unittest

import numpy as np

from courtvision.pose import pose_eval, trackid


def person(x, y, height=100.0):
    """A TrackID skeleton [10, 2] standing at (x, y)."""
    return np.column_stack([np.full(10, x) + np.arange(10), np.linspace(y, y + height, 10)])


def detection(points, confidence=0.9):
    """A COCO detection [17, 3] holding these TrackID points on the shared joints."""
    coco = trackid.to_coco(points)
    coco[:, 2] = confidence
    return coco


class OksTests(unittest.TestCase):
    def test_perfect_is_one(self):
        self.assertAlmostEqual(pose_eval.oks(np.zeros(8), 1000.0), 1.0)

    def test_falls_with_distance(self):
        self.assertLess(pose_eval.oks(np.full(8, 20.0), 1000.0), pose_eval.oks(np.full(8, 5.0), 1000.0))

    def test_same_error_costs_less_on_a_bigger_person(self):
        self.assertGreater(pose_eval.oks(np.full(8, 10.0), 40000.0), pose_eval.oks(np.full(8, 10.0), 1000.0))

    def test_uses_a_sigma_for_every_shared_joint(self):
        self.assertEqual(sorted(pose_eval.SIGMAS), trackid.SHARED_COCO)


class PckTests(unittest.TestCase):
    def test_counts_joints_within_alpha_of_box_height(self):
        distances = np.array([[0, 5, 9, 10, 11, 20, 30, 40.0]])
        self.assertAlmostEqual(pose_eval.pck(distances, [100.0], 0.1)[0], 4 / 8)

    def test_scale_follows_the_person(self):
        distances = np.full((2, 8), 15.0)
        np.testing.assert_array_equal(pose_eval.pck(distances, [100.0, 200.0], 0.1), [0.0, 1.0])

    def test_missed_person_scores_zero(self):
        self.assertEqual(pose_eval.pck(np.full((1, 8), np.inf), [100.0], 0.1)[0], 0)


class AssignTests(unittest.TestCase):
    def test_each_person_gets_their_own_detection(self):
        a, b = person(100, 100), person(500, 100)
        truth = np.array([a[list(trackid.TO_COCO)], b[list(trackid.TO_COCO)]])
        distances, scores, chosen = pose_eval.assign(truth, [2500.0, 2500.0], np.array([detection(b), detection(a)]))
        np.testing.assert_array_equal(chosen, [1, 0])
        np.testing.assert_allclose(distances, 0)
        np.testing.assert_allclose(scores, 1)

    def test_more_people_than_detections_leaves_one_missed(self):
        a, b = person(100, 100), person(500, 100)
        truth = np.array([a[list(trackid.TO_COCO)], b[list(trackid.TO_COCO)]])
        distances, _, chosen = pose_eval.assign(truth, [2500.0, 2500.0], np.array([detection(b)]))
        np.testing.assert_array_equal(chosen, [-1, 0])
        self.assertTrue(np.isinf(distances[0]).all())

    def test_no_detections(self):
        truth = person(0, 0)[list(trackid.TO_COCO)][None]
        distances, scores, chosen = pose_eval.assign(truth, [100.0], np.zeros((0, 17, 3)))
        self.assertTrue(np.isinf(distances).all())
        self.assertEqual((scores[0], chosen[0]), (0, -1))


class FrameTests(unittest.TestCase):
    def setUp(self):
        self.people = {"a": person(100, 100), "b": person(500, 100)}
        self.boxes = np.array([[90, 90, 130, 210], [490, 90, 530, 210]], float)

    def test_an_assigned_detection_far_away_is_not_found(self):
        far = detection(self.people["a"])
        far[:, :2] += 2000
        result = pose_eval.score_frame({"a": self.people["a"]}, self.boxes[:1], np.array([far]))
        self.assertFalse(result["found"][0])
        self.assertTrue(np.isnan(result["confidence"]).all())
        self.assertEqual(result["pck_0.1"][0], 0.0)

    def test_found_and_missed_people(self):
        result = pose_eval.score_frame(self.people, self.boxes, np.array([detection(self.people["a"])]))
        np.testing.assert_array_equal(result["found"], [True, False])
        np.testing.assert_array_equal(result["pck_0.1"], [1, 0])
        np.testing.assert_array_equal(result["heights"], [120, 120])

    def test_only_shared_joints_are_scored(self):
        found = detection(self.people["a"])
        found[[0, 11, 12, 13, 14], :2] = 9999            # wrong on joints TrackID does not label
        result = pose_eval.score_frame({"a": self.people["a"]}, self.boxes[:1], np.array([found]))
        self.assertEqual(result["pck_0.05"][0], 1)

    def test_extra_detections_are_not_penalised(self):
        extra = detection(person(900, 100))
        alone = pose_eval.score_frame({"a": self.people["a"]}, self.boxes[:1], np.array([detection(self.people["a"])]))
        more = pose_eval.score_frame({"a": self.people["a"]}, self.boxes[:1], np.array([detection(self.people["a"]), extra]))
        self.assertEqual(alone["pck_0.1"][0], more["pck_0.1"][0])

    def test_missed_person_has_no_confidence(self):
        result = pose_eval.score_frame(self.people, self.boxes, np.array([detection(self.people["a"], 0.7)]))
        np.testing.assert_allclose(result["confidence"][0], 0.7)
        self.assertTrue(np.isnan(result["confidence"][1]).all())


class SummaryTests(unittest.TestCase):
    def test_per_image_mean_handles_uneven_people(self):
        saved = {"frames": np.array([3, 7]), "frame_of_person": np.array([3, 3, 7]), "oks": np.array([1.0, 0.0, 0.5])}
        np.testing.assert_allclose(pose_eval.per_image(saved, "oks"), [0.5, 0.5])

    def test_interval_holds_the_mean(self):
        values = np.random.default_rng(0).normal(0.2, 0.05, 500)
        low, high = pose_eval.bootstrap_mean(values, resamples=500)
        self.assertLess(low, values.mean())
        self.assertGreater(high, values.mean())

    def test_blocks_widen_the_interval_of_correlated_frames(self):
        rng = np.random.default_rng(0)
        groups = np.repeat(np.arange(20), 50)
        values = rng.normal(0, 1, 20)[groups] + rng.normal(0, 0.05, 1000)
        by_image = pose_eval.bootstrap_mean(values, resamples=500)
        by_block = pose_eval.bootstrap_mean(values, groups, resamples=500)
        self.assertGreater(by_block[1] - by_block[0], 2 * (by_image[1] - by_image[0]))

    def test_subsets_count_equally(self):
        small = (np.full(10, 1.0), np.arange(10))
        large = (np.zeros(1000), np.arange(1000))
        low, high = pose_eval.bootstrap_subsets([small, large], resamples=200)
        self.assertAlmostEqual(low, 0.5)
        self.assertAlmostEqual(high, 0.5)


class JitterTests(unittest.TestCase):
    def track(self, length=90, moving_from=None):
        """A still person seen in every frame, starting to walk at ``moving_from``."""
        keypoints = np.zeros((length, 17, 3))
        keypoints[..., 0] = 500 + np.arange(17) * 3
        keypoints[..., 1] = 300 + np.arange(17) * 10
        keypoints[..., 2] = 0.9
        if moving_from is not None:
            keypoints[moving_from:, :, 0] += 20 * (np.arange(moving_from, length) - moving_from + 1)[:, None]
        boxes = np.tile([480.0, 280.0, 560.0, 480.0], (length, 1))
        return {"frames": np.arange(length, dtype=float), "boxes": boxes, "keypoints": keypoints}

    def test_still_person_gives_non_overlapping_windows(self):
        np.testing.assert_array_equal(pose_eval.still_windows(self.track()), [0, 30, 60])

    def test_moving_person_gives_none(self):
        self.assertEqual(pose_eval.still_windows(self.track(moving_from=0)), [])

    def test_a_window_stops_before_the_move(self):
        self.assertEqual(pose_eval.still_windows(self.track(moving_from=40)), [0])

    def test_unsure_joints_do_not_count_as_still(self):
        track = self.track()
        track["keypoints"][:, 9, 2] = 0.1
        self.assertEqual(pose_eval.still_windows(track), [])

    def test_a_gap_in_the_track_breaks_the_window(self):
        track = self.track()
        track["frames"][20:] += 5
        self.assertNotIn(0, pose_eval.still_windows(track))

    def test_constant_speed_has_no_wobble(self):
        points = np.zeros((20, 17, 3))
        points[..., 0] = np.arange(20)[:, None] * 4.0
        np.testing.assert_allclose(pose_eval.wobble(points, 100.0), 0, atol=1e-9)

    def test_wobble_scales_with_box_height(self):
        points = np.zeros((20, 17, 3))
        points[::2, :, 0] = 2.0
        self.assertAlmostEqual(pose_eval.wobble(points, 100.0)[0] * 2, pose_eval.wobble(points, 50.0)[0])

    def test_matched_points_marks_frames_with_no_overlap(self):
        box = np.array([[0.0, 0.0, 100.0, 200.0], [0.0, 0.0, 100.0, 200.0]])
        keypoints = np.ones((1, 17, 3))
        found = [(box[:1], keypoints), (np.array([[500.0, 500.0, 600.0, 700.0]]), keypoints)]
        points = pose_eval.matched_points(found, np.array([0, 1]), box)
        self.assertTrue(np.isfinite(points[0]).all())
        self.assertTrue(np.isnan(points[1]).all())


class ReviewTests(unittest.TestCase):
    def test_blur_changes_only_the_head_region(self):
        image = np.random.default_rng(0).integers(0, 255, (400, 400, 3), np.uint8)
        keypoints = np.zeros((1, 17, 3))
        keypoints[0, 0] = [200, 100, 0.9]
        blurred = pose_eval.blur_heads(image, keypoints, np.array([[150.0, 80.0, 250.0, 380.0]]))
        self.assertFalse((blurred[90:110, 190:210] == image[90:110, 190:210]).all())
        np.testing.assert_array_equal(blurred[250:, :], image[250:, :])


if __name__ == "__main__":
    unittest.main()
