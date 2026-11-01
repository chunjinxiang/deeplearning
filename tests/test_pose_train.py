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


if __name__ == "__main__":
    unittest.main()
