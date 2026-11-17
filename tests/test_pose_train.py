"""Contrastive training pieces on synthetic data (CPU, tiny model)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from courtvision.pose import train
from tests.test_pose_evaluate import synthetic_spl


class Tiny(nn.Module):
    """Smallest model with the interface train.py expects: model(x) -> embedding, model.head -> projection."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(48 * 17 * 3, 16))
        self.head = nn.Sequential(nn.ReLU(), nn.Linear(16, 8))

    def forward(self, x):
        return self.encoder(x)


class TinyMasked(Tiny):
    """Tiny plus ``reconstruct`` (embedding -> x, y of every joint-frame) for the masked objective."""

    def __init__(self):
        super().__init__()
        self.decoder = nn.Linear(16, 48 * 17 * 2)

    def reconstruct(self, embedding):
        return self.decoder(embedding).view(len(embedding), 48, 17, 2)

    def masked_forward(self, x, mask):
        embedding = self(x.masked_fill(mask[..., None], 0.0))
        return embedding, self.reconstruct(embedding)


class BatchAndMaskTests(unittest.TestCase):
    def test_single_player_batches(self):
        rows = np.arange(100, 115)
        players = np.array(["A"] * 9 + ["B"] * 6)
        batches = train.single_player_batches(rows, players, 4, 2, np.random.default_rng(0))
        self.assertEqual(sorted(len(b) for b in batches), [2, 4, 4, 4])       # A: 4, 4 (+1 skipped); B: 4, 2
        for b in batches:
            self.assertEqual(len(set(players[b - 100])), 1)                     # one player per batch
        seen = np.concatenate(batches)
        self.assertEqual(len(seen), len(set(seen)))                             # each row at most once
        self.assertEqual(len(set(seen) & set(rows[9:])), 6)                     # all of B
        again = train.single_player_batches(rows, players, 4, 2, np.random.default_rng(0))
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(batches, again)))

    def test_mixed_batches_keep_the_v1_order(self):
        rows = np.arange(20)
        batches = train.mixed_batches(rows, 8, 5, np.random.default_rng(3))
        order = np.random.default_rng(3).permutation(rows)
        self.assertEqual([len(b) for b in batches], [8, 8])                     # last batch of 4 skipped
        np.testing.assert_array_equal(np.concatenate(batches), order[:16])

    def test_mask_ratio_parts_and_seed(self):
        mask = train.mask_joint_frames(32, 0.4, np.random.default_rng(1))
        self.assertEqual(mask.shape, (32, 48, 17))
        np.testing.assert_array_equal(mask.sum(axis=(1, 2)), round(0.4 * 48 * 17))
        self.assertTrue(all(m.all(axis=0).sum() >= 2 for m in mask))           # whole joints
        self.assertTrue(all(m.all(axis=1).sum() >= 4 for m in mask))           # time spans over all joints
        np.testing.assert_array_equal(mask, train.mask_joint_frames(32, 0.4, np.random.default_rng(1)))

    def test_masked_mse_uses_only_masked_visible_entries(self):
        target = torch.ones(2, 48, 17, 3)
        target[0, 0, 0, 2] = 0.0                                                # not visible before masking
        mask = torch.zeros(2, 48, 17, dtype=torch.bool)
        mask[0, 0, :2] = True
        prediction = torch.full((2, 48, 17, 2), 5.0)                           # wrong everywhere ...
        prediction[0, 0, 1] = 3.0                                               # ... error 2 on the one counted entry
        self.assertAlmostEqual(float(train.masked_mse(prediction, target, mask)), 4.0)
        inputs = np.ones((2, 48, 17, 3), np.float32)
        masked = train.apply_mask(inputs, mask.numpy())
        self.assertTrue((masked[0, 0, :2] == 0).all() and (masked[0, 0, 2:] == 1).all())


class LossTests(unittest.TestCase):
    def test_nt_xent_prefers_matching_views(self):
        torch.manual_seed(0)
        z = torch.randn(16, 8)
        matched = train.nt_xent(z, z + 0.01 * torch.randn(16, 8))
        shuffled = train.nt_xent(z, z[torch.randperm(16)])
        self.assertLess(float(matched), 0.1)
        self.assertGreater(float(shuffled), float(matched) + 1.0)

    def test_supcon_prefers_grouped_labels(self):
        torch.manual_seed(0)
        centres = torch.randn(3, 8) * 5
        labels = torch.arange(3).repeat_interleave(6)
        grouped = centres[labels] + 0.1 * torch.randn(18, 8)
        self.assertLess(float(train.supcon(grouped, labels)), float(train.supcon(grouped, labels[torch.randperm(18)])))
        self.assertEqual(float(train.supcon(grouped, torch.arange(18))), 0.0)       # no positives at all

    def test_learning_rate_schedule(self):
        config = train.TrainConfig(epochs=10, warmup_epochs=2)
        factors = [train.learning_rate_factor(s, 5, config) for s in range(50)]
        self.assertAlmostEqual(factors[9], 1.0)                                     # end of warm-up
        self.assertLess(factors[0], 0.2)
        self.assertLess(factors[-1], 0.01)
        self.assertTrue(all(a >= b for a, b in zip(factors[10:], factors[11:])))   # cosine decays


class DataAndLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spl = synthetic_spl(per_player=12)

    def test_views_are_seeded_and_have_model_shape(self):
        sequences, metadata = self.spl
        rows = metadata.index[:4]
        a = train.two_views(sequences, metadata, rows, np.random.default_rng(3), noise=0.01, dropout=0.2)
        b = train.two_views(sequences, metadata, rows, np.random.default_rng(3), noise=0.01, dropout=0.2)
        self.assertEqual(a[0].shape, (4, 48, 17, 3))
        self.assertEqual(a[0].dtype, np.float32)
        np.testing.assert_array_equal(a[0], b[0])
        self.assertFalse(np.allclose(a[0], a[1]))                                  # two different cameras
        dropped = a[0][..., 2] == 0
        self.assertTrue(dropped.any() and np.all(a[0][dropped][:, :2] == 0))
        self.assertFalse(np.isnan(a[0]).any())

    def test_short_training_run_logs_and_checkpoints(self):
        sequences, metadata = self.spl
        train_rows = metadata.index[metadata.participant == "P0001"]
        validation_rows = metadata.index[metadata.participant == "P0002"]
        config = train.TrainConfig(epochs=2, warmup_epochs=1, batch_size=8, lambda_id=0.25)
        with tempfile.TemporaryDirectory() as folder:
            model, history = train.train_encoder(Tiny, self.spl, train_rows, validation_rows, config, seed=0,
                                                 run_dir=Path(folder), device="cpu", log=lambda m: None)
            self.assertTrue((Path(folder) / "log.csv").exists() and (Path(folder) / "model.pt").exists())
        self.assertEqual(list(history.epoch), [1, 2])
        self.assertTrue(np.isfinite(history[["train_loss", "val_ntxent"]].to_numpy()).all())
        self.assertFalse(model.training)
        self.assertIn("best_epoch", model.fold_info)

    def test_masked_and_single_player_training_runs(self):
        sequences, metadata = self.spl
        train_rows = metadata.index[metadata.participant == "P0001"]
        validation_rows = metadata.index[metadata.participant == "P0002"]
        for objective, lambda_nce, batching in [("masked", 0.0, "mixed"), ("masked", 0.5, "single_player"),
                                                ("contrastive", 0.5, "single_player")]:
            config = train.TrainConfig(epochs=2, warmup_epochs=1, batch_size=8, objective=objective,
                                       lambda_nce=lambda_nce, batching=batching)
            make = TinyMasked if objective == "masked" else Tiny
            model, history = train.train_encoder(make, self.spl, train_rows, validation_rows, config, seed=0,
                                                 device="cpu", log=lambda m: None)
            self.assertTrue(np.isfinite(history[["train_loss", "val_loss"]].to_numpy()).all(), objective)
            if objective == "masked":
                self.assertTrue((history.train_recon > 0).all())
                expected = history.val_recon + lambda_nce * history.val_ntxent
                np.testing.assert_allclose(history.val_loss, expected, rtol=1e-5)
                self.assertEqual((history.train_ntxent == 0).all(), lambda_nce == 0)

    def test_small_transformer_stops_on_reconstruction(self):
        from courtvision.pose import models
        sequences, metadata = self.spl
        train_rows = metadata.index[metadata.participant == "P0001"]
        validation_rows = metadata.index[metadata.participant == "P0002"]
        config = train.TrainConfig(epochs=3, warmup_epochs=1, batch_size=8, objective="masked", lambda_nce=0.1,
                                   stop_on="recon", amp=True, learning_rate=3e-4)      # amp is ignored on CPU
        model, history = train.train_encoder(lambda: models.SpatioTemporalTransformer(width=32, depth=1, hidden=64),
                                             self.spl, train_rows, validation_rows, config, seed=0, device="cpu",
                                             log=lambda m: None)
        self.assertTrue(np.isfinite(history[["train_recon", "val_recon", "val_ntxent"]].to_numpy()).all())
        self.assertEqual(model.fold_info["best_val_loss"], history.val_recon.min())     # stopped on recon only
        self.assertTrue((history.train_ntxent > 0).all())


if __name__ == "__main__":
    unittest.main()
