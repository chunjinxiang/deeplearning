"""Temporal CNN encoder (v1) and the encoder scorer."""
import unittest

import numpy as np
import torch

from courtvision.pose import models


class TemporalCNNTests(unittest.TestCase):
    def test_shapes_unit_embeddings_and_parameters(self):
        torch.manual_seed(0)
        model = models.TemporalCNN().eval()
        x = torch.randn(4, 48, 17, 3)
        embedding = model(x)
        self.assertEqual(tuple(embedding.shape), (4, 128))
        np.testing.assert_allclose(embedding.norm(dim=1).detach().numpy(), 1.0, atol=1e-5)
        self.assertEqual(tuple(model.head(embedding).shape), (4, 128))
        counts = model.parameter_counts()
        self.assertEqual(counts["total"], sum(p.numel() for p in model.parameters()))
        self.assertEqual(counts["encoder"] + counts["projection_head"], counts["total"])
        self.assertTrue(200_000 < counts["encoder"] < 600_000, counts)

    def test_temporal_downsampling(self):
        model = models.TemporalCNN().eval()
        x = model.stem(torch.randn(2, 48, 17, 3).flatten(2).transpose(1, 2))
        lengths = []
        for block in model.blocks:
            x = block(x)
            lengths.append(x.shape[2])
        self.assertEqual(lengths, [48, 48, 24, 12])                              # stride 2 in blocks 3 and 4


class MaskedTemporalCNNTests(unittest.TestCase):
    def test_decoder_shape_and_parameter_split(self):
        model = models.MaskedTemporalCNN().eval()
        embedding = model(torch.randn(3, 48, 17, 3))
        self.assertEqual(tuple(model.reconstruct(embedding).shape), (3, 48, 17, 2))
        counts = model.parameter_counts()
        self.assertEqual(counts["encoder"] + counts["projection_head"] + counts["decoder"], counts["total"])
        self.assertEqual(counts["encoder"], models.TemporalCNN().parameter_counts()["encoder"])
        missing, unexpected = model.load_state_dict(models.TemporalCNN().state_dict(), strict=False)
        self.assertFalse(unexpected)                                             # v1 weights fit the encoder
        self.assertTrue(all(k.startswith("decoder") for k in missing))


    def test_masked_forward_zeroes_masked_entries(self):
        torch.manual_seed(0)
        model = models.MaskedTemporalCNN().eval()
        x = torch.randn(2, 48, 17, 3)
        mask = torch.rand(2, 48, 17) < 0.4
        embedding, prediction = model.masked_forward(x, mask)
        zeroed = x.clone()
        zeroed[mask] = 0.0
        torch.testing.assert_close(embedding, model(zeroed))
        torch.testing.assert_close(prediction, model.reconstruct(model(zeroed)))


class SpatioTemporalTransformerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = models.SpatioTemporalTransformer().eval()
        self.x = torch.randn(2, 48, 17, 3)
        self.x[..., 2] = 1.0

    def test_shapes_and_parameters(self):
        self.assertEqual(tuple(self.model.tokens(self.x).shape), (2, 48, 17, 128))
        embedding = self.model(self.x)
        np.testing.assert_allclose(embedding.norm(dim=1).detach().numpy(), 1.0, atol=1e-5)
        mask = torch.zeros(2, 48, 17, dtype=torch.bool)
        pooled, prediction = self.model.masked_forward(self.x, mask)
        self.assertEqual(tuple(prediction.shape), (2, 48, 17, 2))
        counts = self.model.parameter_counts()
        self.assertEqual(counts["encoder"] + counts["decoder"] + counts["projection_head"], counts["total"])
        self.assertTrue(1_000_000 < counts["encoder"] < 1_600_000, counts)

    def test_hidden_tokens_do_not_leak(self):
        invisible = self.x.clone()
        invisible[:, :, 3, 2] = 0.0                                            # joint 3 invisible in every frame
        moved = invisible.clone()
        moved[:, :, 3, :2] += 5.0                                              # its coordinates must not matter
        with torch.no_grad():
            torch.testing.assert_close(self.model.tokens(invisible), self.model.tokens(moved))
            mask = torch.zeros(2, 48, 17, dtype=torch.bool)
            mask[:, 10:20, 8] = True
            shifted = self.x.clone()
            shifted[:, 10:20, 8, :2] += 5.0                                    # masked tokens: same, by mask token
            torch.testing.assert_close(self.model.masked_forward(self.x, mask)[1],
                                       self.model.masked_forward(shifted, mask)[1])
            visible = self.x.clone()
            visible[:, 10, 8, :2] += 5.0                                       # a visible change spreads to others
            self.assertFalse(torch.allclose(self.model.tokens(self.x)[:, 10, 0], self.model.tokens(visible)[:, 10, 0]))

    def test_fully_hidden_frames_and_joints_stay_finite(self):
        x = self.x.clone()
        x[:, 7, :, 2] = 0.0                                                    # a whole frame invisible
        x[:, :, 12, 2] = 0.0                                                   # a whole joint invisible
        mask = torch.zeros(2, 48, 17, dtype=torch.bool)
        mask[:, 20:26] = True                                                  # a whole time span masked
        with torch.no_grad():
            pooled, prediction = self.model.masked_forward(x, mask)
            self.assertFalse(torch.isnan(prediction).any() or torch.isnan(pooled).any())
            self.assertFalse(torch.isnan(self.model.tokens(x)).any())


class ScorerTests(unittest.TestCase):
    def test_score_is_mean_cosine_distance_to_nearest_references(self):
        scorer = models.EncoderScorer(seed=0, device="cpu")
        scorer.model = models.TemporalCNN().eval()
        rng = np.random.default_rng(0)
        references = rng.normal(size=(5, 48, 17, 3))
        queries = np.concatenate([references[:2], rng.normal(size=(3, 48, 17, 3))])
        scores = scorer.score(queries, references)
        self.assertEqual(scores.shape, (5,))
        q, r = scorer.embed(queries), scorer.embed(references)
        expected = np.sort(1 - q @ r.T, axis=1)[:, :3].mean(axis=1)
        np.testing.assert_allclose(scores, expected, atol=1e-6)
        self.assertEqual(scorer.name, "v1-tcnn-lid0-seed0")
        self.assertEqual(models.EncoderScorer(lambda_id=0.25, seed=2).name, "v1-tcnn-lid0.25-seed2")

    def test_mahalanobis_scoring_and_variant_names(self):
        from courtvision.pose import baselines
        scorer = models.EncoderScorer(seed=1, device="cpu", scoring="mahalanobis")
        scorer.model = models.TemporalCNN().eval()
        rng = np.random.default_rng(0)
        references, queries = rng.normal(size=(10, 48, 17, 3)), rng.normal(size=(4, 48, 17, 3))
        expected = baselines.mahalanobis(scorer.embed(queries), scorer.embed(references))
        np.testing.assert_allclose(scorer.score(queries, references), expected, rtol=1e-6)
        self.assertEqual(scorer.name, "v1-tcnn-lid0-maha-seed1")
        variant = models.EncoderScorer.from_variant("e4-single-mask-nce0.5", seed=2, scoring="mahalanobis")
        self.assertEqual((variant.name, variant.run_name), ("e4-single-mask-nce0.5-maha-seed2", "e4-single-mask-nce0.5"))
        self.assertEqual((variant.config.batching, variant.config.objective), ("single_player", "masked"))
        self.assertEqual(models.EncoderScorer.from_variant("v1-tcnn-lid0", seed=0).name, "v1-tcnn-lid0-seed0")

    def test_fold_comes_from_the_validation_player(self):
        import pandas as pd

        class Validation:
            player = "P0004"                                                   # validation player of fold 2

        scorer = models.EncoderScorer(seed=0, device="cpu", reuse=True, run_name="v2-stt-nce0-players1")
        scorer.load = lambda run_dir: run_dir
        run_dir = scorer.fit(None, pd.DataFrame({"participant": ["P0001"], "row": [0]}), validation=Validation())
        self.assertEqual(run_dir.parts[-3:], ("v2-stt-nce0-players1", "fold2", "seed0"))

    def test_reuse_loads_checkpoint_and_training_time(self):
        import tempfile
        from pathlib import Path
        import pandas as pd
        torch.manual_seed(1)
        trained = models.TemporalCNN().eval()
        x = np.random.default_rng(0).normal(size=(3, 48, 17, 3))
        with tempfile.TemporaryDirectory() as folder:
            torch.save({"state_dict": trained.state_dict(), "best_epoch": 4, "best_val_ntxent": 1.5},
                       Path(folder) / "model.pt")
            pd.DataFrame({"epoch": [1, 2], "seconds": [3.0, 7.5]}).to_csv(Path(folder) / "log.csv", index=False)
            scorer = models.EncoderScorer(seed=0, device="cpu", reuse=True).load(Path(folder))
        with torch.no_grad():
            expected = trained(torch.tensor(x, dtype=torch.float32)).numpy()
        np.testing.assert_allclose(scorer.embed(x), expected, atol=1e-6)
        self.assertEqual(scorer.fold_info["train_seconds"], 7.5)
        self.assertEqual(scorer.fold_info["best_epoch"], 4)


if __name__ == "__main__":
    unittest.main()
