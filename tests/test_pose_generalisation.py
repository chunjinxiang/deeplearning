"""View-shift protocol and own-footage measures (no footage or weights needed)."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from courtvision.pose import baselines, evaluate, faults, generalisation, live, project


def small_spl(players=("P0001",), trials=12):
    """Facing-normalised 3D windows with bones long enough for the fault code."""
    rng = np.random.default_rng(0)
    base = np.zeros((48, 17, 3))
    heights = [1.6, 1.6, 1.6, 1.6, 1.6, 1.0, 1.0, 1.1, 1.1, 1.4, 1.4, 0.0, 0.0, -0.9, -0.9, -1.7, -1.7]
    base[..., 2] = np.array(heights)[None]
    base[:, 1::2, 0], base[:, 2::2, 0] = -0.3, 0.3
    base[:, :, 1] = 0.05 * np.arange(17)[None] % 0.2
    sequences = base[None] + rng.normal(0, 0.01, (trials, 48, 17, 3))
    metadata = pd.DataFrame({"participant": list(players) * trials, "trial_id": [f"t{i}" for i in range(trials)],
                             "result": ["made"] * trials, "torso_ft": 1.7, "hip_height_ft": 3.0})
    return sequences, metadata


class CameraTests(unittest.TestCase):
    def test_only_the_queries_turn(self):
        sequences, metadata = small_spl(trials=evaluate.MAX_K + 2)
        camera = project.Camera(0.0, 5.0, 9.0, 1.5)
        turned = project.Camera(30.0, 5.0, 9.0, 1.5)
        magnitudes = {"elbow_flare": [0, 10]}
        same = evaluate.build_protocol(sequences, metadata, "P0001", "fixed", magnitudes=magnitudes, cameras=(camera, camera))
        shifted = evaluate.build_protocol(sequences, metadata, "P0001", "fixed", magnitudes=magnitudes, cameras=(camera, turned))
        np.testing.assert_array_equal(same.references, shifted.references)
        self.assertFalse(np.allclose(same.queries, shifted.queries))
        self.assertEqual(same.queries.shape, shifted.queries.shape)


class FlakyScorer(evaluate.Scorer):
    """Stops on a chosen fold, as a restart would, and counts the folds it was fitted on."""
    name = "test-flaky"
    parameters = 1
    fitted = []
    stop_on = None
    uses_references = False

    def fit(self, train_sequences, metadata, validation=None):
        if len(self.fitted) == self.stop_on:
            raise KeyboardInterrupt
        self.fitted.append(validation.player)
        return self

    def score(self, queries, references):
        return np.arange(len(queries), dtype=float)


class ResumeTests(unittest.TestCase):
    def test_partial_state_round_trips_and_needs_the_same_settings(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(evaluate, "PARTIAL", Path(folder)):
            evaluate.save_partial("run", {"seed": 0}, done=[1, 2])
            self.assertEqual(evaluate.load_partial("run", {"seed": 0})["done"], [1, 2])
            self.assertIsNone(evaluate.load_partial("run", {"seed": 1}))
            self.assertEqual(list(Path(folder).iterdir()), [Path(folder) / "run.pkl"])       # no temporary file left
            evaluate.clear_partial("run")
            self.assertIsNone(evaluate.load_partial("run", {"seed": 0}))

    def test_an_interrupted_evaluation_redoes_only_the_unfinished_folds(self):
        folds = {"folds": [{"fold": i, "train": ["P0001"], "validation": ["P0002"], "test": ["P0003"]} for i in range(3)],
                 "trials_per_participant": {"P0001": 1, "P0002": 1, "P0003": 1}}
        protocol = evaluate.Protocol("P0002", "fixed", np.zeros((10, 48, 17, 3)), np.zeros((3, 48, 17, 3)),
                                     pd.DataFrame({"base": [1, 1, 1], "trial_id": ["a"] * 3, "fault": ["clean", "elbow_flare", "elbow_flare"],
                                                   "magnitude": [0.0, 5.0, 10.0], "result": ["made", "made", "made"]}))
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(evaluate, "PARTIAL", Path(folder)), \
                mock.patch.object(evaluate, "RESULTS", Path(folder) / "results"), \
                mock.patch.object(evaluate, "load_spl", return_value=(None, None)), \
                mock.patch.object(evaluate, "training_data", return_value=(np.zeros((2, 48, 17, 3)), pd.DataFrame({"participant": ["P0001"] * 2, "row": [0, 1]}))), \
                mock.patch.object(evaluate, "cached_protocol", return_value=protocol), \
                mock.patch.object(evaluate, "sensitivity", side_effect=NotImplementedError), \
                mock.patch.object(evaluate, "save_results", return_value=None), \
                mock.patch.object(evaluate.json, "loads", return_value=folds), \
                mock.patch.object(evaluate.datasets.SPLITS.__class__, "read_text", return_value="{}"):
            FlakyScorer.fitted, FlakyScorer.stop_on = [], 2
            with self.assertRaises(KeyboardInterrupt):
                evaluate.evaluate(FlakyScorer(), conditions=("fixed",), ks=(10,), n_bootstrap=2, log=lambda m: None)
            self.assertEqual(len(FlakyScorer.fitted), 2)
            FlakyScorer.stop_on = None
            results = evaluate.evaluate(FlakyScorer(), conditions=("fixed",), ks=(10,), n_bootstrap=2, log=lambda m: None)
            self.assertEqual(len(FlakyScorer.fitted), 3)                             # one more fit, not three
            self.assertEqual([record["fold"] for record in results["folds"]], [0, 1, 2])
            self.assertIsNone(evaluate.load_partial("test-flaky", {}))


class OwnMeasureTests(unittest.TestCase):
    def distances(self, gap):
        clean = np.array([[1.0, 2.0, 3.0, 4.0]] * 2)
        return {"a": {"typical": np.array([2.0, 2.0]), "clean": clean, ("elbow_flare", 1): clean + gap}}

    def test_a_clear_gap_gives_auc_one_and_no_gap_one_half(self):
        self.assertEqual(generalisation.mean_auc(self.distances(10.0)), 1.0)
        self.assertEqual(generalisation.mean_auc(self.distances(0.0)), 0.5)

    def test_the_report_gives_r_ratio_and_share(self):
        report = generalisation.own_report(self.distances(1.0))["a"]
        self.assertAlmostEqual(report["r"], 1.25)
        self.assertEqual(report["faults"]["elbow_flare|1"]["shots_further"], 1.0)
        self.assertEqual(report["mean_auc"], report["faults"]["elbow_flare|1"]["auc"])

    def test_picks_resample_the_shots(self):
        distances = self.distances(0.5)
        self.assertEqual(generalisation.mean_auc(distances, {"a": np.array([3, 3, 3, 3])}), 0.0 + 1.0)

    def test_every_fault_and_size_is_made(self):
        later = np.zeros((2, 48, 17, 3))
        later[:, :, 6] = [0.3, 1.0, 1.0]
        later[:, :, 8] = [0.4, 1.5, 1.0]
        later[:, :, 10] = [0.3, 2.0, 1.0]
        windows = generalisation.fault_windows(later)
        self.assertEqual(len(windows), 8)
        self.assertEqual(windows[("elbow_flare", 4)].shape, later.shape)

    def test_b2_builder_uses_the_live_components(self):
        label, make = generalisation.builder("B2")
        self.assertEqual(label, "B2")
        self.assertIsInstance(make(), baselines.PCAMahalanobis)
        self.assertEqual(make().fixed_components, live.FINAL_COMPONENTS)


if __name__ == "__main__":
    unittest.main()
