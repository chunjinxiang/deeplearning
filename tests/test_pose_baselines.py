"""Baselines on synthetic projected shots: each should rank strongly faulted shots above clean ones."""
import unittest

import numpy as np
import pandas as pd

from courtvision.pose import baselines, evaluate, faults, project
from tests.test_pose_faults import shot

INFO = {"torso_ft": 1.75, "hip_height_ft": 3.2}
CAMERA = project.Camera(yaw=20, pitch=8, distance=8.0, height=1.4)


def views(n, fault=None, magnitude=0, seed=0):
    """n slightly different clean (or faulted) shots seen by one fixed camera."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        sequence = shot() + rng.normal(0, 0.01, (1, 17, 3))
        if fault:
            sequence = faults.inject(sequence, fault, magnitude, torso_cm=53.0)[0]
        out.append(evaluate.view(sequence, INFO, CAMERA))
    return np.array(out)


class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = views(40, seed=1)
        cls.references = views(10, seed=2)
        cls.clean = views(10, seed=3)
        cls.faulted = views(10, "reduced_knee_bend", 0.6, seed=3)    # a clear, whole-body change
        cls.metadata = pd.DataFrame({"participant": ["P0002"] * 40})

    def separates(self, scorer):
        scorer.fit(self.train, self.metadata)
        clean = scorer.score(self.clean, self.references)
        faulted = scorer.score(self.faulted, self.references)
        self.assertEqual(clean.shape, (10,))
        self.assertGreater(evaluate.auc(clean, faulted), 0.95, scorer.name)

    def test_raw_distance(self):
        self.separates(baselines.RawDistance())
        scorer = baselines.RawDistance()
        self.assertAlmostEqual(float(scorer.score(self.references[:1], self.references)[0]), 0.0)

    def test_angle_dtw(self):
        self.separates(baselines.AngleDTW())

    def test_dtw_identity_symmetry_and_time_warp(self):
        rng = np.random.default_rng(0)
        a = rng.normal(size=(1, 48, 8))
        self.assertAlmostEqual(float(baselines.dtw(a, a)[0]), 0.0)
        b = rng.normal(size=(1, 48, 8))
        self.assertAlmostEqual(float(baselines.dtw(a, b)[0]), float(baselines.dtw(b, a)[0]))
        t = np.linspace(0, 1, 48)
        curve = np.sin(2 * np.pi * t)[None, :, None] * np.ones((1, 1, 8))
        warped = np.sin(2 * np.pi * t ** 1.3)[None, :, None] * np.ones((1, 1, 8))
        frame_by_frame = np.linalg.norm(curve - warped, axis=-1).sum()
        self.assertLess(float(baselines.dtw(curve, warped)[0]), 0.5 * frame_by_frame)

    def test_pca_component_choice_uses_validation_only(self):
        class Validation:
            queries, references = views(4, seed=5), views(10, seed=6)

            def mean_auc(self, scores):
                return {5: 0.6, 10: 0.7, 20: 0.9, 40: 0.8}[scorer.pca.n_components_]

        scorer = baselines.PCAMahalanobis()
        scorer.fit(self.train, self.metadata, validation=Validation())
        self.assertEqual(scorer.components, 20)
        self.assertEqual(sorted(scorer.choices), [5, 10, 20])               # capped at 40 sequences - 1
        self.assertEqual(baselines.PCAMahalanobis.candidates[-3:], (160, 200, 240))
        self.assertEqual(scorer.parameters, 20 * 48 * 17 * 2 + 48 * 17 * 2)
        self.separates(baselines.PCAMahalanobis())

    def test_autoencoder(self):
        latent = baselines.PilotAutoencoder("latent")
        latent.epochs = 30
        self.separates(latent)
        self.assertEqual(latent.embed(self.clean).shape, (10, 16))
        again = baselines.PilotAutoencoder("latent")
        again.epochs = 30
        again.fit(self.train, self.metadata)
        np.testing.assert_allclose(again.score(self.clean, self.references),
                                   latent.score(self.clean, self.references), rtol=1e-5)    # seeded
        recon = baselines.PilotAutoencoder("recon")
        recon.epochs = 2
        recon.fit(self.train, self.metadata)
        self.assertFalse(recon.uses_references)
        np.testing.assert_allclose(recon.score(self.clean, self.references), recon.score(self.clean, self.references[:3]))


if __name__ == "__main__":
    unittest.main()
