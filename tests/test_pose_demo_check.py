"""The demo check's committed data (tools/demo_pose_check.py): small, keypoints only, and matching its reference scores (no GPU needed)."""
import json
import sys
import unittest

import numpy as np

from courtvision.pose.shot_index import ROOT

sys.path.insert(0, str(ROOT / "tools"))
import demo_pose_check  # noqa: E402


class ParityData(unittest.TestCase):
    def test_the_windows_are_small_and_keypoints_only(self):
        self.assertLess(demo_pose_check.PARITY_NPZ.stat().st_size, 1_000_000)
        data = np.load(demo_pose_check.PARITY_NPZ)
        self.assertEqual(data["queries"].shape, (20, 48, 17, 3))
        self.assertEqual(data["references"].shape[1:], (48, 17, 3))
        self.assertEqual(set(data.files), {"references", "queries", "reference_uids", "query_uids"})

    def test_the_reference_has_a_score_per_shot_for_cuda_and_cpu(self):
        reference = json.loads(demo_pose_check.PARITY_JSON.read_text(encoding="utf-8"))
        for device in ("cuda", "cpu"):
            self.assertEqual(len(reference["scores"][device]["score"]), 20)
        gap = np.abs(np.array(reference["scores"]["cuda"]["score"]) - np.array(reference["scores"]["cpu"]["score"]))
        self.assertAlmostEqual(float(gap.max()), reference["cpu_vs_cuda_max_score_difference"])

    def test_no_reserved_or_session_shot_is_used(self):
        data = np.load(demo_pose_check.PARITY_NPZ)
        splits = json.loads((ROOT / "data/pose/splits_own.json").read_text(encoding="utf-8"))
        uids = set(data["reference_uids"].tolist()) | set(data["query_uids"].tolist())
        self.assertTrue(uids <= set(splits["adaptation"]["labelled"]))


class Thresholds(unittest.TestCase):
    def test_the_pass_limits(self):
        self.assertEqual((demo_pose_check.MIN_FPS, demo_pose_check.MAX_SCORING_MS, demo_pose_check.MAX_SCORE_GAP), (20.0, 50.0, 1.0))
        self.assertEqual(demo_pose_check.SIZES, (1280, 960, 640))


if __name__ == "__main__":
    unittest.main()
