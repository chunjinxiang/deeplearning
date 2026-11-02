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


if __name__ == "__main__":
    unittest.main()
