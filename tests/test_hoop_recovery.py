"""Check recovery mechanics; these fixtures do not measure accuracy."""
import unittest
from unittest.mock import patch

import numpy as np

from courtvision.core import BallTracker, Detection
from courtvision.hoop_recovery import HoopCropRetry

HOOP = (100, 100, 140, 140)


def ball(x, y):
    return Detection("ball", .8, (x-2, y-2, x+2, y+2))


class HoopRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tracker = BallTracker(max_gap=6, max_speed=45)
        self.tracker.update(0, [ball(120, 85)])
        self.key = ("video", 1)

    def recovery(self, full=None, crop=None, cached_only=True):
        return HoopCropRetry(
            "unused.pt", "video", .1, tracker=self.tracker,
            cache={self.key: []} if full is None else full,
            crop_cache={} if crop is None else crop, cached_only=cached_only,
        )

    def test_unusable_ball_does_not_block_recovery_or_advance_tracker(self):
        retry = self.recovery(crop={self.key: [ball(120, 105)]})
        distractor = ball(500, 500)
        result = retry.apply(1, [distractor], HOOP, self.tracker.last, 6, None, None)
        self.assertEqual(result, [distractor, ball(120, 105)])
        self.assertEqual(self.tracker.last.frame, 0)
        self.assertEqual(self.tracker.frame, 0)
        self.assertTrue(retry.crop_log[0]["reused"])

    def test_usable_base_detection_skips_both_retries(self):
        retry = self.recovery()
        result = retry.apply(1, [ball(120, 100)], HOOP, self.tracker.last, 6, None, None)
        self.assertEqual(result, [ball(120, 100)])
        self.assertEqual(retry.log, [])
        self.assertEqual(retry.crop_log, [])

    def test_successful_full_retry_skips_crop(self):
        retry = self.recovery(full={self.key: [ball(120, 105)]})
        result = retry.apply(1, [], HOOP, self.tracker.last, 6, None, None)
        self.assertEqual(result, [ball(120, 105)])
        self.assertEqual(retry.crop_log, [])

    def test_missing_crop_in_cached_mode_fails_without_inference(self):
        retry = self.recovery()
        with patch("courtvision.hoop_recovery.YOLODetector") as detector:
            with self.assertRaisesRegex(RuntimeError, "Missing hoop-crop"):
                retry.apply(1, [], HOOP, self.tracker.last, 6, None, None)
            detector.assert_not_called()

    def test_crop_coordinates_are_restored_and_reused(self):
        retry = self.recovery(cached_only=False)
        image = np.zeros((400, 400, 3), dtype=np.uint8)
        with patch("courtvision.hoop_recovery.YOLODetector") as detector:
            detector.return_value.predict.return_value = [ball(80, 60)]
            result = retry.apply(1, [], HOOP, self.tracker.last, 6, image, None)
            self.assertEqual(result[0].center, (120, 100))
            self.assertEqual(detector.return_value.predict.call_args.args[0].shape, (160, 160, 3))
            retry.apply(1, [], HOOP, self.tracker.last, 6, image, None)
            detector.return_value.predict.assert_called_once()
        self.assertEqual(retry.crop_records()[0]["balls"][0]["xyxy"], (118, 98, 122, 102))

    def test_expired_track_skips_recovery(self):
        retry = self.recovery()
        self.assertEqual(retry.apply(8, [], HOOP, self.tracker.last, 6, None, None), [])
        self.assertEqual(retry.log, [])


if __name__ == "__main__":
    unittest.main()
