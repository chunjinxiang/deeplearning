"""Dense per-token scoring on synthetic projected shots."""
import unittest

import numpy as np
import pandas as pd

from courtvision.pose import dense, evaluate
from tests.test_pose_baselines import views


class LedoitWolfTests(unittest.TestCase):
    def test_batched_matches_sklearn(self):
        from sklearn.covariance import LedoitWolf
        rng = np.random.default_rng(0)
        samples = rng.normal(size=(4, 30, 6)) * rng.uniform(0.1, 3, size=(4, 1, 6))
        mean, covariance = dense.ledoit_wolf(samples)
        for i in range(4):
            reference = LedoitWolf().fit(samples[i])
            np.testing.assert_allclose(mean[i], reference.location_, atol=1e-12)
            np.testing.assert_allclose(covariance[i], reference.covariance_, atol=1e-10)


class HelperTests(unittest.TestCase):
    def test_window_is_truncated_at_the_edges(self):
        self.assertEqual(dense.window(0).tolist(), [0, 1, 2])
        self.assertEqual(dense.window(20).tolist(), [18, 19, 20, 21, 22])
        self.assertEqual(dense.window(47).tolist(), [45, 46, 47])

    def test_top_mean_uses_the_top_five_percent_and_ignores_nan(self):
        maps = np.arange(2 * 48 * 17, dtype=float).reshape(2, 48, 17)
        maps[1, 0, 0] = np.nan
        flat = np.sort(maps[0].ravel())[::-1]
        self.assertAlmostEqual(dense.top_mean(maps)[0], flat[:41].mean())          # ceil(0.05 * 816) = 41
        self.assertTrue(np.isfinite(dense.top_mean(maps)[1]))


class Tokens128:
    """Fake 128-d feature source: x, y spread into 128 channels plus a little fixed noise."""
    parameters = 7

    def fit(self, train_sequences, metadata, validation=None):
        self.weights = np.random.default_rng(0).normal(size=(2, 128))
        return self

    def tokens(self, sequences):
        return np.nan_to_num(np.asarray(sequences, float)[..., :2]) @ self.weights


class DenseScorerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = views(30, seed=1)
        cls.references = views(10, seed=2)
        cls.clean = views(6, seed=3)
        cls.flared = views(6, "elbow_flare", 20, seed=3)
        cls.metadata = pd.DataFrame({"participant": ["P0002"] * 30})

    def test_raw_map_points_at_the_flared_arm(self):
        for method in dense.METHODS:
            scorer = dense.raw_scorer(method).fit(self.train, self.metadata)
            maps = scorer.deviation_map(self.flared, self.references)
            self.assertEqual(maps.shape, (6, 48, 17))
            joint_scores = np.nanmean(maps, axis=(0, 1))
            self.assertIn(int(np.argmax(joint_scores)), (8, 10), method)             # right elbow or wrist
            clean, flared = scorer.score(self.clean, self.references), scorer.score(self.flared, self.references)
            self.assertGreater(evaluate.auc(clean, flared), 0.95, method)
            self.assertEqual(scorer.identity_score(self.clean, self.references).tolist(), clean.tolist())

    def test_knn_of_a_reference_is_zero(self):
        scorer = dense.raw_scorer("knn").fit(self.train, self.metadata)
        np.testing.assert_allclose(scorer.deviation_map(self.references[:2], self.references), 0.0, atol=1e-6)

    def test_pca_per_joint_and_cache(self):
        scorer = dense.DenseScorer(Tokens128(), "mahalanobis", name="fake").fit(self.train, self.metadata)
        self.assertEqual(scorer.pca["components"].shape, (17, 128, 16))
        projected = scorer.project(self.references)
        self.assertEqual(projected.shape, (10, 48, 17, 16))
        self.assertIs(scorer.project(self.references.copy()), projected)              # same content: cached
        self.assertEqual(scorer.parameters, 7)
        self.assertTrue(np.isfinite(scorer.score(self.flared, self.references)).all())

    def test_invisible_query_tokens_are_ignored(self):
        scorer = dense.raw_scorer().fit(self.train, self.metadata)
        hidden = self.flared.copy()
        hidden[:, :, 4, 2] = 0.0
        maps = scorer.deviation_map(hidden, self.references)
        self.assertTrue(np.isnan(maps[:, :, 4]).all() and np.isfinite(maps[:, :, :4]).all())


if __name__ == "__main__":
    unittest.main()
