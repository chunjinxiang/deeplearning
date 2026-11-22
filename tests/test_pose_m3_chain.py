"""Post-M3 task: the M3 chain test's pairing, bootstrap and rule, on synthetic distances (no GPU, no data)."""
import unittest

import numpy as np

from courtvision.pose import m3_chain


def distances(seed, groups=(("g1", 12), ("g2", 9)), shift=1.0):
    """{group: {"typical", "clean", (fault, size)}} of [1 model, shots], faults further than clean by ``shift`` on average."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, n in groups:
        clean = rng.normal(1.0, 0.3, (1, n))
        out[name] = {"typical": np.array([1.0]), "clean": clean,
                     **{(fault, size): clean + shift * size / 4 + rng.normal(0, 0.3, (1, n)) for fault in m3_chain.generalisation.OWN_FAULTS for size in (1, 2, 3, 4)}}
    return out


class CommonShots(unittest.TestCase):
    def test_dropped_shots_leave_both_sets_aligned(self):
        plan = [("01 red", ["a", "b", "c"], ["d", "e", "f"]), ("02 red", ["g"], ["h", "i"])]
        kept, dropped = m3_chain.common(plan, {"a", "c", "d", "f", "g", "h", "i"})
        self.assertEqual(kept, [("01 red", ["a", "c"], ["d", "f"]), ("02 red", ["g"], ["h", "i"])])
        self.assertEqual(dropped["01 red"], {"enrolment": ["b"], "later": ["e"]})
        self.assertEqual(dropped["02 red"], {"enrolment": [], "later": []})

    def test_windows_follow_the_plan_order(self):
        windows = {u: np.full((48, 17, 3), i, float) for i, u in enumerate("abcd")}
        (name, enrolment, later), = m3_chain.as_groups([("g", ["b", "a"], ["d"])], windows)
        self.assertEqual((name, enrolment[:, 0, 0, 0].tolist(), later[:, 0, 0, 0].tolist()), ("g", [1.0, 0.0], [3.0]))


class PairedBootstrap(unittest.TestCase):
    def test_identical_chains_differ_by_exactly_zero(self):
        stock = distances(0)
        row = m3_chain.paired(stock, stock, n_bootstrap=50)
        self.assertEqual(row["difference"], 0.0)
        self.assertEqual(row["ci"], [0.0, 0.0])

    def test_a_clearly_better_chain_has_its_ci_above_zero(self):
        weak, strong = distances(0, shift=0.3), distances(0, shift=3.0)
        row = m3_chain.paired(weak, strong, n_bootstrap=200)
        self.assertGreater(row["m3_auc"], row["stock_auc"])
        self.assertTrue(m3_chain.helps(row["ci"]))

    def test_the_same_seed_gives_the_same_ci(self):
        a, b = distances(1), distances(2)
        self.assertEqual(m3_chain.paired(a, b, n_bootstrap=100)["ci"], m3_chain.paired(a, b, n_bootstrap=100)["ci"])


class Rule(unittest.TestCase):
    def test_helps_needs_the_lower_bound_above_zero(self):
        self.assertTrue(m3_chain.helps([0.001, 0.05]))
        self.assertFalse(m3_chain.helps([0.0, 0.05]))
        self.assertFalse(m3_chain.helps([-0.01, 0.05]))


if __name__ == "__main__":
    unittest.main()
