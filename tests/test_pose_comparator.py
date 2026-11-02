"""Reference-conditioned comparator: model pieces on small synthetic inputs."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from courtvision.pose import comparator, models, train
from tests.test_pose_baselines import views

TRAIN_FAULTS = ["elbow_flare", "reduced_knee_bend", "short_follow_through", "guide_hand_push"]


def tiny(use_b5=True):
    torch.manual_seed(0)
    encoder = models.SpatioTemporalTransformer(width=32, depth=1, hidden=64)
    return comparator.Comparator(TRAIN_FAULTS, encoder=encoder, use_b5=use_b5, width=32, hidden=64, depth=1).eval()


def inputs(b=2, q=3, k=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    queries, references = torch.randn(b, q, 48, 17, 3, generator=g), torch.randn(b, k, 48, 17, 3, generator=g)
    queries[..., 2], references[..., 2] = 1.0, 1.0
    return queries, references, torch.rand(b, q, 48, 17, generator=g)


class ComparatorModelTests(unittest.TestCase):
    def test_output_shapes(self):
        queries, references, b5 = inputs()
        with torch.no_grad():
            out = tiny()(queries, references, b5)
        self.assertEqual(tuple(out["map"].shape), (2, 3, 48, 17))
        self.assertEqual(tuple(out["shot"].shape), (2, 3))
        self.assertEqual(tuple(out["fault_type"].shape), (2, 3, len(TRAIN_FAULTS) + 1))

    def test_cross_attention_is_restricted_to_the_same_joint(self):
        torch.manual_seed(0)
        cross = comparator.JointCrossAttention(width=16, heads=2).eval()
        query, references = torch.randn(1, 48, 17, 16), torch.randn(1, 4, 48, 17, 16)
        hidden = torch.zeros(1, 4, 48, 17, dtype=torch.bool)
        changed = references.clone()
        changed[:, :, :, 3] += 3.0
        with torch.no_grad():
            difference = (cross(query, references, hidden) - cross(query, changed, hidden)).abs().sum(dim=(0, 1, 3))
        self.assertGreater(float(difference[3]), 0)
        self.assertEqual(float(difference[[j for j in range(17) if j != 3]].sum()), 0.0)

    def test_b5_input_is_optional(self):
        queries, references, b5 = inputs()
        with_b5, without = tiny(True), tiny(False)
        self.assertEqual(with_b5.merge.in_features, 33)
        self.assertIsNone(without.merge)
        with torch.no_grad():
            self.assertEqual(tuple(without(queries, references)["map"].shape), (2, 3, 48, 17))
            changed = with_b5(queries, references, b5 + 1.0)["map"]
            self.assertFalse(torch.allclose(changed, with_b5(queries, references, b5)["map"]))

    def test_invisible_joints_stay_finite(self):
        queries, references, b5 = inputs()
        queries[:, :, :, 5, 2] = 0.0
        references[:, :, 10, :, 2] = 0.0
        references[0, :, :, 7, 2] = 0.0                                         # a joint invisible in every reference
        with torch.no_grad():
            out = tiny()(queries, references, b5)
        self.assertTrue(all(torch.isfinite(v).all() for v in out.values()))

    def test_encoder_starts_from_the_v2_checkpoint(self):
        torch.manual_seed(3)
        v2 = models.SpatioTemporalTransformer()
        original = train.RUNS
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / comparator.V2_VARIANT / "fold2" / "seed1"
            path.mkdir(parents=True)
            torch.save({"state_dict": v2.state_dict()}, path / "model.pt")
            train.RUNS = Path(folder)
            try:
                model = comparator.Comparator.from_v2(2, 1, TRAIN_FAULTS)
            finally:
                train.RUNS = original
        for name, value in v2.state_dict().items():
            torch.testing.assert_close(model.encoder.state_dict()[name], value)
        counts = model.parameter_counts()
        self.assertEqual(counts["encoder (token features)"],
                         v2.parameter_counts()["encoder"] - sum(p.numel() for p in [v2.pool_query, *v2.pool.parameters()]))

    def test_b5_input_matches_the_raw_dense_map(self):
        from courtvision.pose import dense
        references, queries = views(10, seed=2), views(3, "elbow_flare", 20, seed=3)
        expected = np.log1p(dense.raw_scorer("mahalanobis").deviation_map(queries, references))
        np.testing.assert_allclose(comparator.b5_input(queries, references), expected, rtol=1e-5)


class EpisodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.test_pose_evaluate import synthetic_spl
        cls.spl = synthetic_spl(per_player=14)
        cls.rows = cls.spl[1].index[cls.spl[1].participant == "P0001"]

    def episode(self, seed, **kwargs):
        sequences, metadata = self.spl
        return comparator.make_episode(sequences, metadata, self.rows, TRAIN_FAULTS, np.random.default_rng(seed), **kwargs)

    def test_contents_targets_and_held_out_fault(self):
        from courtvision.pose import evaluate
        seen = set()
        for seed in range(30):
            e = self.episode(seed, noise=0.01, dropout=0.05)
            info = e["info"]
            seen.add(info["fault"])
            self.assertNotEqual(info["fault"], "timing_shift")                     # the held-out fault never appears
            used = info["references"] + [info["clean"], info["base"]]
            self.assertEqual(len(set(used)), 12)                                   # all different shots
            self.assertLess(abs(info["m1"]), abs(info["m2"]))
            low, high = comparator.RANGES[info["fault"]]
            self.assertGreaterEqual(abs(info["m2"]) - abs(info["m1"]), 0.15 * (high - low) - 1e-9)
            self.assertEqual(e["queries"].shape, (3, 48, 17, 3))
            self.assertEqual(e["references"].shape, (10, 48, 17, 3))
            self.assertEqual(e["b5"].shape, (3, 48, 17))
            np.testing.assert_array_equal(e["map"][0], 0)
            np.testing.assert_array_equal(e["map"][2], evaluate.affected_mask(info["fault"], info["m2"]))
            self.assertEqual(e["shot"].tolist(), [0, 1, 1])
            self.assertEqual(e["fault_type"][1], 1 + TRAIN_FAULTS.index(info["fault"]))
        self.assertEqual(seen, set(TRAIN_FAULTS))

    def test_shared_and_mixed_cameras(self):
        from unittest import mock
        from courtvision.pose import project
        for rate, cameras in ((0.0, 1), (1.0, 1 + 10 + 1 + 1)):        # shared: one; mixed: refs, clean, faulted pair
            with mock.patch.object(comparator.project, "random_camera", wraps=project.random_camera) as spy:
                e = self.episode(1, mixed_camera_rate=rate)
            self.assertEqual(spy.call_count, cameras)
            self.assertEqual(e["info"]["mixed_cameras"], rate == 1.0)
        # the faulted pair shares one camera: the ankles (moved by no training fault) project identically
        faulted = self.episode(2, mixed_camera_rate=1.0)
        np.testing.assert_allclose(faulted["queries"][1][:, 15:, :2], faulted["queries"][2][:, 15:, :2], atol=1e-6)

    def test_losses(self):
        logits = torch.full((1, 3, 48, 17), -20.0)
        target = torch.zeros(1, 3, 48, 17)
        self.assertLess(float(comparator.soft_dice(logits, target)), 1e-3)          # predicts nothing, nothing there
        target[0, 1, :, 8] = 1.0
        logits[0, 1, :, 8] = 20.0
        self.assertLess(float(comparator.soft_dice(logits, target)), 1e-3)          # exact map; clean query empty
        logits[0, 0, :, 8] = 20.0                                                   # false positives on the clean query
        self.assertAlmostEqual(float(comparator.soft_dice(logits, target)), 1 - (2 * 48 + 1) / (96 + 48 + 1), places=4)
        out = {"map": logits, "shot": torch.tensor([[-3.0, 1.0, 2.5]]), "fault_type": torch.zeros(1, 3, 5)}
        batch = {"map": target, "shot": torch.tensor([[0.0, 1.0, 1.0]]), "fault_type": torch.tensor([[0, 1, 1]])}
        parts = comparator.comparator_loss(out, batch, comparator.ComparatorConfig())
        self.assertAlmostEqual(float(parts["ranking"]), 0.0)                      # m2 beats m1 by the margin
        out["shot"] = torch.tensor([[-3.0, 2.0, 1.5]])
        self.assertAlmostEqual(float(comparator.comparator_loss(out, batch, comparator.ComparatorConfig())["ranking"]), 1.5)

    def test_short_training_run(self):
        sequences, metadata = self.spl
        config = comparator.ComparatorConfig(epochs=2, warmup_epochs=1, episodes_per_epoch=8, batch_episodes=4,
                                             validation_episodes=4, workers=0)

        def make():
            encoder = models.SpatioTemporalTransformer(width=32, depth=1, hidden=64)
            return comparator.Comparator(TRAIN_FAULTS, encoder=encoder, width=32, hidden=64, depth=1)

        with tempfile.TemporaryDirectory() as folder:
            model, history = comparator.train_comparator(make, self.spl, self.rows, metadata.index[metadata.participant == "P0002"],
                                                         TRAIN_FAULTS, config, seed=0, run_dir=Path(folder), device="cpu",
                                                         log=lambda m: None)
            saved = torch.load(Path(folder) / "model.pt")
            self.assertTrue((Path(folder) / "log.csv").exists())
        self.assertEqual(saved["train_faults"], TRAIN_FAULTS)
        self.assertEqual(list(history.epoch), [1, 2])
        self.assertTrue(np.isfinite(history[["train_loss", "val_loss", "val_ranking"]].to_numpy()).all())
        self.assertFalse(model.training)


if __name__ == "__main__":
    unittest.main()
