"""Leave-one-player-out split checks (synthetic metadata and the committed splits file)."""
import json
import unittest

import pandas as pd

from courtvision.pose import datasets

PARTS = ("train", "validation", "test")


def check_folds(test_case, splits, players):
    tested = []
    for fold in splits["folds"]:
        members = {part: set(fold[part]) for part in PARTS}
        for a in PARTS:
            for b in PARTS:
                if a < b:
                    test_case.assertFalse(members[a] & members[b], f"fold {fold['fold']}: {a} and {b} overlap")
        test_case.assertEqual(set().union(*members.values()), set(players))
        test_case.assertEqual((len(fold["test"]), len(fold["validation"])), (1, 1))
        tested += fold["test"]
    test_case.assertEqual(sorted(tested), sorted(players))


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.spl = pd.DataFrame({
            "participant": ["P0001"] * 4 + ["P0002"] * 2 + ["P0003"] * 2 + ["P0004", "P0005"],
            "session": ["2024-08-28", "2024-08-28", "2025-12-18", "2025-12-18"] + ["2025-12-18"] * 6,
            "trial_id": [f"T{i:04d}" for i in range(10)]})
        self.own = pd.DataFrame({"shot_uid": ["a_001", "a_002", "b_001"],
                                 "recording_id": ["rec_01", "rec_01", "rec_02"]})

    def test_folds_are_disjoint_and_every_player_is_tested_once(self):
        splits = datasets.lopo_splits(self.spl, self.own)
        check_folds(self, splits, ["P0001", "P0002", "P0003", "P0004", "P0005"])
        self.assertEqual(splits["folds"][0]["validation"], ["P0002"])
        self.assertEqual(sum(f["trials"]["test"] for f in splits["folds"]), len(self.spl))

    def test_both_p0001_sessions_land_in_the_same_part(self):
        splits = datasets.lopo_splits(self.spl, self.own)
        for fold in splits["folds"]:
            for part in PARTS:
                rows = self.spl.iloc[datasets.fold_rows(self.spl, fold, part)]
                p1 = rows[rows.participant == "P0001"]
                self.assertIn(len(p1), (0, 4))

    def test_own_footage_is_kept_out_of_the_spl_folds(self):
        splits = datasets.lopo_splits(self.spl, self.own)
        self.assertEqual(splits["own"]["recordings"], {"rec_01": ["a_001", "a_002"], "rec_02": ["b_001"]})
        for fold in splits["folds"]:
            self.assertFalse(set().union(*(fold[p] for p in PARTS)) & set(self.own.shot_uid))

    def test_committed_splits_file(self):
        if not datasets.SPLITS.exists():
            self.skipTest("splits not built yet")
        splits = json.loads(datasets.SPLITS.read_text(encoding="utf-8"))
        check_folds(self, splits, sorted(splits["trials_per_participant"]))
        own = [uid for uids in splits["own"]["recordings"].values() for uid in uids]
        self.assertEqual(len(own), len(set(own)))


if __name__ == "__main__":
    unittest.main()
