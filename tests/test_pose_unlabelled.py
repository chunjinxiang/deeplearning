"""Unlabelled-shot mining: exclusion of labelled clip ranges."""
import unittest

import pandas as pd


class LabelledRangeTests(unittest.TestCase):
    def test_detections_near_labelled_clips_are_excluded(self):
        from courtvision.pose import unlabelled
        ranges = pd.DataFrame({"video": ["A.MOV", "A.MOV", "B.MOV"], "start_s": [0.0, 100.0, 0.0],
                               "end_s": [30.0, 160.0, 500.0], "clip": ["a", "b", "c"], "note": ""})
        keep = unlabelled.outside_labelled([10, 31.9, 32.1, 98.5, 97.9, 161.5, 200], "A.MOV", ranges)
        self.assertEqual(keep.tolist(), [False, False, True, False, True, False, True])
        self.assertTrue(unlabelled.outside_labelled([10], "C.MOV", ranges).all())   # no clips cut from C

    def test_committed_clip_ranges(self):
        from courtvision.pose import unlabelled
        ranges = unlabelled.labelled_ranges()
        self.assertEqual(len(ranges), 6)
        self.assertEqual(set(ranges.video), {"IMG_3110.MOV", "IMG_3111.MOV"})
        self.assertTrue((ranges.end_s > ranges.start_s).all())



if __name__ == "__main__":
    unittest.main()
