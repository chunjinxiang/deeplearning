"""Evaluation protocol and metrics on synthetic shots (no raw data needed)."""
import unittest

import numpy as np
import pandas as pd

from courtvision.pose import evaluate
from tests.test_pose_faults import shot

MAGNITUDES = {"elbow_flare": [10, 20], "timing_shift": [-55, 55]}
PLAYERS = ["P0001", "P0002"]


def synthetic_spl(per_player=14):
    """Facing-normalised 3D shots for two players with small per-shot differences."""
    rng = np.random.default_rng(0)
    sequences, rows = [], []
    for player in PLAYERS:
        for t in range(per_player):
            sequences.append(shot() + rng.normal(0, 0.01, (1, 17, 3)))
            rows.append({"participant": player, "trial_id": f"T{t:04d}", "result": "made" if t % 3 else "missed",
                         "torso_ft": 1.75, "hip_height_ft": 3.2})
    return np.array(sequences), pd.DataFrame(rows)


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sequences, cls.metadata = synthetic_spl()

    def build(self, condition="fixed", seed=0, player="P0001"):
        return evaluate.build_protocol(self.sequences, self.metadata, player, condition, seed, MAGNITUDES)

    def test_references_are_never_queries_and_counts(self):
        protocol = self.build()
        self.assertEqual(protocol.references.shape, (10, 48, 17, 3))
        self.assertFalse(set(protocol.reference_trials) & set(protocol.info.base))
        self.assertEqual(len(protocol.info), 4 * (1 + 4))                    # 4 query shots x (clean + 4 faults)
        self.assertEqual(set(protocol.info.base) | set(protocol.reference_trials),
                         set(self.metadata.index[self.metadata.participant == "P0001"]))
        self.assertEqual(set(protocol.info.fault), {"clean", "elbow_flare", "timing_shift"})

    def test_same_seed_same_protocol(self):
        a, b, c = self.build(seed=0), self.build(seed=0), self.build(seed=1)
        np.testing.assert_array_equal(a.queries, b.queries)
        np.testing.assert_array_equal(a.references, b.references)
        self.assertNotEqual(a.reference_trials, c.reference_trials)

    def test_cameras(self):
        self.assertEqual(evaluate.fixed_camera("P0001"), evaluate.fixed_camera("P0001"))
        self.assertNotEqual(evaluate.fixed_camera("P0001"), evaluate.fixed_camera("P0002"))
        self.assertNotEqual(evaluate.shot_camera(3), evaluate.shot_camera(4))
        for condition in ("fixed", "random"):
            protocol = self.build(condition)
            info = protocol.info
            base = info.base.iloc[0]
            clean = protocol.queries[((info.base == base) & (info.fault == "clean")).to_numpy()][0]
            flare = protocol.queries[((info.base == base) & (info.fault == "elbow_flare")).to_numpy()][0]
            untouched = [j for j in range(17) if j not in (8, 10)]            # flare moves only the right arm
            np.testing.assert_allclose(flare[:, untouched], clean[:, untouched], atol=1e-9)
        fixed, random = self.build("fixed"), self.build("random")
        self.assertFalse(np.allclose(fixed.references, random.references))


class SensitivityTests(unittest.TestCase):
    def test_ratio_is_zero_for_ignored_joints_and_scale_free(self):
        sequences, metadata = synthetic_spl()
        protocol = evaluate.build_protocol(sequences, metadata, "P0001", "fixed", 0, MAGNITUDES)

        class Legs(evaluate.Scorer):                 # embedding sees only hips, knees and ankles
            scale = 1.0

            def embed(self, s):
                return self.scale * np.nan_to_num(np.asarray(s)[:, :, 11:, :2]).reshape(len(s), -1)

        ratios = evaluate.sensitivity(Legs(), protocol)
        self.assertEqual(list(ratios), ["elbow_flare|10", "elbow_flare|20", "timing_shift|-55", "timing_shift|55"])
        self.assertEqual(ratios["elbow_flare|20"], 0.0)                         # flare moves only the arm
        self.assertGreater(ratios["timing_shift|55"], 0.0)
        scaled = Legs()
        scaled.scale = 10.0
        for key, value in evaluate.sensitivity(scaled, protocol).items():
            self.assertAlmostEqual(value, ratios[key])


class CheckTests(unittest.TestCase):
    """Task 10b: reduced training sets and the canonical-3D protocol."""

    def test_training_subset(self):
        _, metadata = synthetic_spl(per_player=10)
        metadata = pd.concat([metadata, metadata.assign(participant="P0003"), metadata.assign(participant="P0004")],
                             ignore_index=True)
        fold = {"train": ["P0004", "P0002", "P0003"], "validation": ["P0001"], "test": ["P0005"]}
        one = evaluate.training_subset(fold, metadata, players=1)
        self.assertEqual(set(metadata.participant[one]), {"P0002"})              # lowest ID first
        two = evaluate.training_subset(fold, metadata, players=2)
        self.assertEqual(set(metadata.participant[two]), {"P0002", "P0003"})
        half = evaluate.training_subset(fold, metadata, fraction=0.5)
        self.assertEqual(metadata.participant[half].value_counts().to_dict(), {"P0002": 5, "P0003": 10, "P0004": 10})
        self.assertEqual(half, evaluate.training_subset(fold, metadata, fraction=0.5))            # seeded
        self.assertNotEqual(half, evaluate.training_subset(fold, metadata, fraction=0.5, seed=1))
        self.assertFalse(set(metadata.participant[evaluate.training_subset(fold, metadata)]) & {"P0001", "P0005"})

    def test_training_data_rows(self):
        spl = synthetic_spl()
        rows = [0, 3, 5]
        views, meta = evaluate.training_data(["P0001"], spl, rows=rows, views=2)
        self.assertEqual(len(views), 6)
        self.assertEqual(sorted(meta.row.unique()), rows)

    def test_protocol_3d_matches_the_2d_protocol(self):
        sequences, metadata = synthetic_spl()
        flat = evaluate.build_protocol(sequences, metadata, "P0001", "fixed", 0, MAGNITUDES)
        deep = evaluate.protocol_3d("P0001", (sequences, metadata), 0, magnitudes=MAGNITUDES)
        self.assertEqual(deep.reference_trials, flat.reference_trials)
        pd.testing.assert_frame_equal(deep.info, flat.info)
        self.assertEqual(deep.queries.shape[1:], (48, 17, 4))
        np.testing.assert_array_equal(deep.queries[..., 3], 1.0)
        clean = (deep.info.fault == "clean").to_numpy()
        np.testing.assert_allclose(deep.queries[clean][0][..., :3], sequences[deep.info.base[clean].iloc[0]])
        noisy = evaluate.protocol_3d("P0001", (sequences, metadata), 0, noise=0.05, magnitudes=MAGNITUDES)
        again = evaluate.protocol_3d("P0001", (sequences, metadata), 0, noise=0.05, magnitudes=MAGNITUDES)
        np.testing.assert_array_equal(noisy.queries, again.queries)                                  # seeded
        difference = noisy.queries[..., :3] - deep.queries[..., :3]
        self.assertAlmostEqual(float(difference.std()), 0.05, delta=0.005)
        np.testing.assert_array_equal(noisy.queries[..., 3], 1.0)

    def test_b2_and_b5_use_three_coordinates_on_3d_input(self):
        from courtvision.pose import baselines, dense
        sequences, metadata = synthetic_spl()
        deep = evaluate.protocol_3d("P0001", (sequences, metadata), 0, magnitudes=MAGNITUDES)
        b2 = baselines.PCAMahalanobis()
        b2.candidates = (3, 5)                                                 # no validation: the 2nd is used
        b2.fit(deep.queries, metadata.iloc[:len(deep.queries)])
        self.assertEqual(b2.parameters, 5 * 48 * 17 * 3 + 48 * 17 * 3)
        self.assertEqual(b2.score(deep.queries, deep.references).shape, (len(deep.queries),))
        maps = dense.raw_scorer("knn").deviation_map(deep.queries, deep.references)
        self.assertEqual(maps.shape, (len(deep.queries), 48, 17))
        self.assertTrue(np.isfinite(maps).all())


class LeaveOneFaultOutTests(unittest.TestCase):
    def test_restrict_keeps_clean_and_the_chosen_faults(self):
        sequences, metadata = synthetic_spl()
        protocol = evaluate.build_protocol(sequences, metadata, "P0001", "fixed", 0, MAGNITUDES)
        held = evaluate.restrict(protocol, ["timing_shift"])
        self.assertEqual(set(held.info.fault), {"clean", "timing_shift"})
        keep = protocol.info.fault.isin(["clean", "timing_shift"]).to_numpy()
        np.testing.assert_array_equal(held.queries, protocol.queries[keep])
        np.testing.assert_array_equal(held.references, protocol.references)
        self.assertEqual(list(held.info.index), list(range(len(held.info))))
        scores = np.abs(held.info.magnitude.to_numpy())
        self.assertEqual(held.mean_auc(scores), 1.0)                            # only the kept fault is scored


class ScoreSensitivityTests(unittest.TestCase):
    def test_signed_ratio_of_shot_scores(self):
        info = pd.DataFrame({"base": [0, 0, 1, 1, 2, 2], "fault": ["clean", "elbow_flare"] * 3,
                             "magnitude": [0.0, 10.0] * 3})
        scores = np.array([1.0, 3.0, 2.0, 4.0, 4.0, 6.0])                       # every fault adds 2
        ratios = evaluate.score_sensitivity(scores, info)
        self.assertAlmostEqual(ratios["elbow_flare|10"], 2.0 / 2.0)              # clean pair gaps 1, 3, 2 -> median 2
        lowered = np.array([1.0, 0.0, 2.0, 1.0, 4.0, 3.0])
        self.assertLess(evaluate.score_sensitivity(lowered, info)["elbow_flare|10"], 0)


class LocalisationTests(unittest.TestCase):
    def setUp(self):
        rows = [{"base": b, "fault": f, "magnitude": m} for b in range(4)
                for f, m in [("clean", 0.0), ("elbow_flare", 20.0), ("guide_hand_push", 12.0)]]
        self.info = pd.DataFrame(rows)
        rng = np.random.default_rng(0)
        self.noise = rng.uniform(0, 0.1, (len(self.info), 48, 17))

    def maps(self, gain):
        maps = self.noise.copy()
        for i, (fault, magnitude) in enumerate(zip(self.info.fault, self.info.magnitude)):
            if fault != "clean":
                maps[i] += gain * evaluate.affected_mask(fault, magnitude)
        return maps

    def test_affected_mask(self):
        mask = evaluate.affected_mask("elbow_flare", 20)
        self.assertEqual(set(np.flatnonzero(mask.any(axis=0))), {8, 10})
        self.assertFalse(evaluate.affected_mask("elbow_flare", 0).any())
        self.assertTrue(evaluate.affected_mask("timing_shift", 55)[:, :11].all())

    def test_perfect_map(self):
        maps = self.maps(gain=1.0)
        chosen = evaluate.localisation(maps, self.info, evaluate.choose_threshold(maps, self.info))
        self.assertTrue((chosen.iou > 0.9).all() and (chosen.dice > 0.9).all())   # threshold from a quantile grid
        cells = evaluate.localisation(maps, self.info, threshold=0.5)
        self.assertEqual(len(cells), 2)
        for column in ("token_auc", "joint_hit", "frame_hit", "iou", "dice"):
            np.testing.assert_allclose(cells[column], 1.0, err_msg=column)
        np.testing.assert_allclose(cells.joint_chance, 2 / 17)
        summary = evaluate.localisation_summary(cells)
        self.assertAlmostEqual(summary["mean"]["miou"], 1.0)
        self.assertAlmostEqual(summary["mean"]["mean_dice"], 1.0)

    def test_uninformative_map(self):
        cells = evaluate.localisation(self.maps(gain=0.0), self.info, threshold=0.05)
        self.assertTrue((abs(cells.token_auc - 0.5) < 0.1).all())
        self.assertTrue((cells.iou < 0.1).all())                                 # half the tokens flagged, few right
        flag_nothing = evaluate.localisation(self.maps(gain=0.0), self.info, threshold=10.0)
        self.assertTrue((flag_nothing.iou == 0).all() and (flag_nothing.dice == 0).all())


class CacheTests(unittest.TestCase):
    def test_cached_protocol_round_trip(self):
        import tempfile
        from pathlib import Path
        sequences, metadata = synthetic_spl()
        original_cache, original_magnitudes = evaluate.PROTOCOL_CACHE, evaluate.faults.MAGNITUDES
        with tempfile.TemporaryDirectory() as folder:
            evaluate.PROTOCOL_CACHE = Path(folder)
            evaluate.faults.MAGNITUDES = MAGNITUDES
            try:
                built = evaluate.cached_protocol("P0001", "random", (sequences, metadata))
                loaded = evaluate.cached_protocol("P0001", "random", (sequences, metadata))   # from the file
            finally:
                evaluate.PROTOCOL_CACHE, evaluate.faults.MAGNITUDES = original_cache, original_magnitudes
        np.testing.assert_allclose(loaded.queries, built.queries, atol=1e-5)
        self.assertEqual(loaded.reference_trials, built.reference_trials)
        pd.testing.assert_frame_equal(loaded.info.reset_index(drop=True), built.info, check_dtype=False)

    def test_identity_references_share_the_test_players_camera_when_fixed(self):
        import tempfile
        from pathlib import Path
        spl = synthetic_spl()
        sequences, metadata = spl
        original_cache, original_magnitudes = evaluate.PROTOCOL_CACHE, evaluate.faults.MAGNITUDES
        with tempfile.TemporaryDirectory() as folder:
            evaluate.PROTOCOL_CACHE = Path(folder)
            evaluate.faults.MAGNITUDES = MAGNITUDES
            try:
                other = evaluate.identity_references("P0002", "P0001", "fixed", spl, k=5)
                own = evaluate.identity_references("P0001", "P0001", "fixed", spl, k=5)
                protocol_other = evaluate.cached_protocol("P0002", "fixed", spl)
                protocol_own = evaluate.cached_protocol("P0001", "fixed", spl)
                random = evaluate.identity_references("P0002", "P0001", "random", spl, k=5)
                protocol_random = evaluate.cached_protocol("P0002", "random", spl)
            finally:
                evaluate.PROTOCOL_CACHE, evaluate.faults.MAGNITUDES = original_cache, original_magnitudes
        camera = evaluate.fixed_camera("P0001")
        expected = [evaluate.view(sequences[i], metadata.loc[i], camera) for i in protocol_other.reference_trials[:5]]
        np.testing.assert_allclose(other, expected, atol=1e-9)                  # P0002 seen through P0001's camera
        self.assertFalse(np.allclose(other, protocol_other.references[:5]))     # not through P0002's own camera
        np.testing.assert_allclose(own, protocol_own.references[:5], atol=1e-5)
        np.testing.assert_allclose(random, protocol_random.references[:5], atol=1e-5)


class ComparisonTests(unittest.TestCase):
    def test_per_player_comparison_and_seed_averaging(self):
        import json
        import tempfile
        from pathlib import Path

        def write(folder, name, values):
            per_fold = [{"test": p, "mean_auc": v} for p, v in values.items()]
            Path(folder, f"{name}.json").write_text(json.dumps({"settings": {"fixed_k10": {"per_fold": per_fold}}}))

        original = evaluate.RESULTS
        with tempfile.TemporaryDirectory() as folder:
            evaluate.RESULTS = Path(folder)
            try:
                write(folder, "A-seed0", {"P1": 0.8, "P2": 0.6, "P3": 0.9})
                write(folder, "A-seed1", {"P1": 0.6, "P2": 0.6, "P3": 0.7})
                write(folder, "B", {"P1": 0.65, "P2": 0.65, "P3": 0.75})
                seeds = evaluate.per_player(["A-seed0", "A-seed1"])
                result = evaluate.compare(["A-seed0", "A-seed1"], "B")
            finally:
                evaluate.RESULTS = original
        self.assertEqual(seeds.round(3).tolist(), [0.7, 0.6, 0.8])
        self.assertEqual((result["a"], result["b"]), ("A", "B"))
        self.assertEqual(result["wins"], 2)                                      # P1 and P3
        self.assertAlmostEqual(result["a_mean"], 0.7)
        self.assertAlmostEqual(result["b_std"], float(np.std([0.65, 0.65, 0.75], ddof=1)))
        self.assertEqual(result["per_player"].difference.round(3).tolist(), [0.05, -0.05, 0.05])


class MetricTests(unittest.TestCase):
    def info(self, bases=20):
        rows = []
        for b in range(bases):
            for fault, magnitude in [("clean", 0.0), ("elbow_flare", 10.0), ("elbow_flare", 20.0), ("timing_shift", -55.0)]:
                rows.append({"base": b, "trial_id": f"T{b}", "fault": fault, "magnitude": magnitude,
                             "result": "missed" if b % 2 else "made"})
        return pd.DataFrame(rows)

    def test_auc(self):
        self.assertEqual(evaluate.auc([0, 1], [2, 3]), 1.0)
        self.assertEqual(evaluate.auc([2, 3], [0, 1]), 0.0)
        self.assertEqual(evaluate.auc([1, 1], [1, 1]), 0.5)

    def test_perfect_and_constant_scorers(self):
        info = self.info()
        rng = np.random.default_rng(0)
        perfect = np.abs(info.magnitude.to_numpy()) + rng.uniform(0, 0.1, len(info))
        metrics = evaluate.fold_metrics(evaluate.arrange(perfect, info))
        self.assertEqual(metrics["mean_auc"], 1.0)
        self.assertGreater(metrics["spearman"]["elbow_flare"], 0.9)
        constant = evaluate.fold_metrics(evaluate.arrange(np.zeros(len(info)), info))
        self.assertEqual(constant["mean_auc"], 0.5)
        self.assertEqual(set(metrics["cell_auc"]), {"elbow_flare|10", "elbow_flare|20", "timing_shift|-55"})

    def test_make_miss_identity_and_bootstrap(self):
        info = self.info()
        scores = np.where(info.result == "missed", 1.0, 0.0) + np.abs(info.magnitude.to_numpy())
        identity = np.arange(20) % 4 != 0                                    # 75% correct
        fold = evaluate.arrange(scores, info, identity, "P0001")
        metrics = evaluate.fold_metrics(fold)
        self.assertEqual(metrics["make_miss_auc"], 1.0)
        self.assertAlmostEqual(metrics["identity"], 0.75)
        summary = evaluate.aggregate([fold, fold], n_bootstrap=50)
        low, high = summary["identity"]["ci"]
        self.assertTrue(low <= 0.75 <= high and high - low > 0)
        self.assertEqual(summary["mean_auc"]["value"], 1.0)
        self.assertEqual(len(summary["per_fold"]), 2)

    def test_protocol_mean_auc_matches_fold_metrics(self):
        info = self.info()
        scores = np.abs(info.magnitude.to_numpy())
        protocol = evaluate.Protocol("P0001", "fixed", np.zeros((10, 48, 17, 3)), np.zeros((len(info), 48, 17, 3)), info)
        self.assertEqual(protocol.mean_auc(scores), evaluate.fold_metrics(evaluate.arrange(scores, info))["mean_auc"])


if __name__ == "__main__":
    unittest.main()
