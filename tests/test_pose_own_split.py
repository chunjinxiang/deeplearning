"""The committed own-footage split keeps test and adaptation apart (shots and time ranges)."""
import json
import unittest

from courtvision.pose import evaluate


class OwnSplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not evaluate.OWN_SPLIT.exists():
            raise unittest.SkipTest("own split not built yet")
        cls.split = json.loads(evaluate.OWN_SPLIT.read_text(encoding="utf-8"))

    def test_no_shot_in_both_parts(self):
        test = set(self.split["test"]["shots"])
        adaptation = set(self.split["adaptation"]["labelled"]) | set(self.split["adaptation"]["mined"])
        self.assertTrue(test and adaptation)
        self.assertFalse(test & adaptation)

    def test_test_shots_come_only_from_the_test_clips(self):
        clips = tuple(self.split["test"]["clips"])
        self.assertEqual(set(clips), set(evaluate.OWN_TEST_CLIPS))
        self.assertTrue(all(uid.startswith(clips) for uid in self.split["test"]["shots"]))
        self.assertFalse(any(uid.startswith(clips) for uid in self.split["adaptation"]["labelled"]))

    def test_no_adaptation_shot_inside_a_test_time_range(self):
        margin = self.split["margin_s"]
        times = self.split["adaptation"]["source_time"]
        for uid in self.split["adaptation"]["labelled"] + self.split["adaptation"]["mined"]:
            video, seconds = times[uid]["video"], times[uid]["seconds"]
            self.assertIsNotNone(seconds, uid)
            for clip in self.split["test"]["source_ranges_s"]:
                inside = clip["video"] == video and clip["start_s"] - margin <= seconds <= clip["end_s"] + margin
                self.assertFalse(inside, f"{uid} at {seconds} s is inside {clip['clip']}")


if __name__ == "__main__":
    unittest.main()
