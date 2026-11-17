"""Minimal 2D-to-3D lifter: model, augmentation, losses and a short training run on synthetic data."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from courtvision.pose import faults, lifting
from tests.test_pose_faults import shot


class LifterModelTests(unittest.TestCase):
    def test_shape_and_parameters(self):
        model = lifting.Lifter().eval()
        with torch.no_grad():
            out = model(torch.zeros(2, 48, 17, 3))
        self.assertEqual(tuple(out.shape), (2, 48, 17, 3))
        counts = model.parameter_counts()
        self.assertEqual(counts["regression head"], 128 * 3 + 3)
        self.assertEqual(counts["total"], sum(p.numel() for p in model.parameters()))
        self.assertFalse(hasattr(model.encoder, "pool"))                      # unused parts removed

    def test_lift_input_visibility(self):
        views = np.ones((48, 17, 3))
        views[0, 3, 2] = 0.2                                                   # low confidence
        views[1, 4, :2] = np.nan                                               # missing
        x = lifting.lift_input(views)
        self.assertEqual(x.dtype, np.float32)
        self.assertEqual((x[0, 3, 2], x[1, 4, 2], x[2, 5, 2]), (0.0, 0.0, 1.0))
        self.assertTrue((x[0, 3, :2] == 0).all() and (x[1, 4, :2] == 0).all())


class AugmentationTests(unittest.TestCase):
    def test_limb_rotation_keeps_bones_and_moves_only_the_limb(self):
        sequence = shot()
        for seed in range(20):
            out, applied = lifting.augment_limbs(sequence, np.random.default_rng(seed), probability=1.0)
            self.assertTrue(applied)
            self.assertLess(faults.max_bone_change(sequence, out), 1e-6)
            moved = set()
            for limb in applied:
                moved |= set(lifting.LIMBS[limb["limb"]][1])
                self.assertLessEqual(abs(limb["degrees"]), 15.0)
            still = [j for j in range(17) if j not in moved]
            np.testing.assert_allclose(out[:, still], sequence[:, still])
            frames = sorted({f for limb in applied for f in limb["frames"]})
            outside = [t for t in range(48) if t not in frames]
            np.testing.assert_allclose(out[outside], sequence[outside])
        unchanged, none = lifting.augment_limbs(sequence, np.random.default_rng(0), probability=0.0)
        self.assertEqual(none, [])
        np.testing.assert_array_equal(unchanged, sequence)

    def test_wrist_swap_changes_only_the_wrists(self):
        view = np.random.default_rng(0).normal(size=(48, 17, 3))
        swapped = lifting.swap_wrists(view, np.random.default_rng(1), probability=1.0)
        others = [j for j in range(17) if j not in (9, 10)]
        np.testing.assert_array_equal(swapped[:, others], view[:, others])
        changed = np.flatnonzero((swapped[:, 9] != view[:, 9]).any(axis=1))
        self.assertTrue(2 <= len(changed) <= 12)
        np.testing.assert_array_equal(swapped[changed, 9], view[changed, 10])
        np.testing.assert_array_equal(lifting.swap_wrists(view, np.random.default_rng(1), probability=0.0), view)


class LossTests(unittest.TestCase):
    def test_trivial_cases(self):
        target = torch.tensor(shot(), dtype=torch.float32)[None]
        config = lifting.LifterConfig()
        parts = lifting.lifter_loss(target.clone(), target, config)
        self.assertAlmostEqual(float(parts["mpjpe"]), 0.0)
        self.assertAlmostEqual(float(parts["velocity"]), 0.0)
        self.assertLess(float(parts["bone"]), 1e-5)                            # the synthetic shot has constant bones
        shifted = target + torch.tensor([0.1, 0.0, 0.0])
        self.assertAlmostEqual(float(lifting.mpjpe(shifted, target)), 0.1, places=5)
        self.assertAlmostEqual(float(lifting.velocity_error(shifted, target)), 0.0, places=6)


class EvaluationTests(unittest.TestCase):
    def test_procrustes_removes_scale_rotation_and_translation(self):
        target = np.random.default_rng(0).normal(size=(4, 48, 17, 3))
        angle = 0.7
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        moved = 1.3 * target @ rotation.T + [0.5, -0.2, 0.1]
        error, aligned = lifting.joint_errors(moved, target)
        self.assertGreater(error.mean(), 0.1)
        self.assertLess(aligned.max(), 1e-9)
        mirrored = target * [-1, 1, 1]                                         # a reflection is not a rotation
        self.assertGreater(lifting.joint_errors(mirrored, target)[1].mean(), 0.1)

    def test_error_structure(self):
        rng = np.random.default_rng(0)
        iid = lifting.error_structure(rng.normal(size=(50, 48, 17, 3)))
        self.assertLess(abs(iid["autocorrelation lag 1"]), 0.02)
        self.assertAlmostEqual(iid["share constant per player"], 1 / 50, delta=0.005)
        self.assertAlmostEqual(iid["share constant per trial"], 1 / 48, delta=0.005)
        constant = lifting.error_structure(np.broadcast_to(rng.normal(size=(1, 1, 17, 3)), (50, 48, 17, 3)))
        self.assertAlmostEqual(constant["autocorrelation lag 5"], 1.0)
        self.assertAlmostEqual(constant["share constant per player"], 1.0)
        self.assertAlmostEqual(constant["share constant per trial"], 1.0)

    def test_phase_frames_are_ordered(self):
        frames = lifting.phase_frames(shot())
        self.assertLessEqual(frames["load"], frames["set"])
        self.assertLessEqual(frames["set"], frames["release"])
        self.assertLess(frames["release"], frames["follow-through"])


class TrainingTests(unittest.TestCase):
    def test_short_run_respects_the_minimum_epochs(self):
        from tests.test_pose_evaluate import synthetic_spl
        spl = synthetic_spl(per_player=6)
        metadata = spl[1]
        config = lifting.LifterConfig(epochs=4, min_epochs=3, patience=0, warmup_epochs=1, batch_size=8,
                                      samples_per_trial=2)

        def tiny():
            model = lifting.Lifter(width=32, depth=1, hidden=64)
            return model

        with tempfile.TemporaryDirectory() as folder:
            model, history = lifting.train_lifter(tiny, spl, metadata.index[metadata.participant == "P0001"],
                                                  metadata.index[metadata.participant == "P0002"], config, seed=0,
                                                  run_dir=Path(folder), device="cpu", log=lambda m: None)
            self.assertTrue((Path(folder) / "model.pt").exists() and (Path(folder) / "log.csv").exists())
        self.assertGreaterEqual(len(history), 3)                               # never stops before min_epochs
        self.assertTrue(np.isfinite(history[["train_mpjpe", "val_mpjpe"]].to_numpy()).all())
        lifted = lifting.lift(model, np.ones((3, 48, 17, 3)), "cpu")
        self.assertEqual(lifted.shape, (3, 48, 17, 3))
        self.assertEqual(lifting.with_visibility(lifted).shape, (3, 48, 17, 4))


if __name__ == "__main__":
    unittest.main()
