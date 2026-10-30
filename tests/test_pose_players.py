"""Hue-based player proposal on synthetic hues (OpenCV scale 0-179)."""
import unittest

import numpy as np

from courtvision.pose import players


class PlayerProposalTests(unittest.TestCase):
    def test_red_wraps_around_zero_and_navy_is_the_other_cluster(self):
        hues = [2, 178, 5, 172, 118, 125, 110, np.nan]
        self.assertEqual(list(players.propose_players(hues)),
                         ["red", "red", "red", "red", "navy", "navy", "navy", ""])

    def test_labels_follow_the_cluster_nearer_red_not_the_start_order(self):
        hues = [60, 62, 58, 175, 3, 1]          # a green-ish group and a red group
        self.assertEqual(list(players.propose_players(hues)), ["navy"] * 3 + ["red"] * 3)

    def test_hue_order_keeps_red_together(self):
        hues = np.array([120, 178, 3, 115])
        order = np.argsort(players.hue_order(hues))
        self.assertEqual(sorted(hues[order[:2]].tolist()), [3, 178])


if __name__ == "__main__":
    unittest.main()
