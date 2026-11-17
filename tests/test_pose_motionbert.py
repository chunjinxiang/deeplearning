"""MotionBERT adapter, checksum and scorers (a tiny model: no weights needed)."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from courtvision.pose import dense, evaluate, extract, motionbert, project

TINY = dict(dim_feat=16, dim_rep=24, depth=1, num_heads=2, mlp_ratio=2, maxlen=48)


def coco_window(n=2):
    """Each COCO joint at a distinct place that moves with time, confidence rising with the joint index."""
    out = np.zeros((n, 48, 17, 3))
    out[..., 0] = np.arange(17)[None, None]
    out[..., 1] = 2.0 * np.arange(17)[None, None] + np.arange(48)[None, :, None] / 48
    out[..., 2] = 0.5 + np.arange(17)[None, None] / 34
    return out


class AdapterTests(unittest.TestCase):
    def test_joints_follow_the_repo_mapping(self):
        out = motionbert.coco_to_h36m(coco_window())[0, 0]
        expected = [11.5, 12, 14, 16, 11, 13, 15, 8.5, 5.5, 0, 1.5, 5, 7, 9, 6, 8, 10]
        np.testing.assert_allclose(out[:, 0], expected)

    def test_confidence_moves_with_the_joints(self):
        window = coco_window()
        out = motionbert.coco_to_h36m(window)[0, 0]
        self.assertAlmostEqual(out[motionbert.H36M_NAMES.index("right wrist"), 2], window[0, 0, 10, 2], places=5)
        self.assertAlmostEqual(out[motionbert.H36M_NAMES.index("left knee"), 2], window[0, 0, 13, 2], places=5)
        self.assertAlmostEqual(out[motionbert.ROOT_JOINT, 2], window[0, 0, 11, 2], places=5)         # lowest source
        self.assertAlmostEqual(out[7, 2], window[0, 0, 5, 2], places=5)                              # belly: lowest of 4

    def test_a_joint_with_an_invisible_source_is_zeroed(self):
        window = coco_window()
        window[:, :, 11, 2] = 0.0
        out = motionbert.coco_to_h36m(window)
        np.testing.assert_array_equal(out[:, :, motionbert.ROOT_JOINT], 0.0)
        np.testing.assert_array_equal(out[:, :, motionbert.LEFT_HIP], 0.0)
        self.assertTrue((out[:, :, motionbert.RIGHT_HIP, 2] > 0).all())

    def test_crop_fills_the_box_flips_y_and_keeps_the_aspect_ratio(self):
        out, scale = motionbert.normalise(motionbert.coco_to_h36m(coco_window()))
        self.assertEqual(out.shape, (2, 48, 17, 3))
        self.assertAlmostEqual(float(np.abs(out[..., :2]).max()), 1.0, places=5)
        self.assertGreater(out[0, 0, motionbert.H36M_NAMES.index("right ankle"), 1], -2)
        nose, ankle = motionbert.H36M_NAMES.index("nose"), motionbert.H36M_NAMES.index("right ankle")
        self.assertGreater(out[0, 0, nose, 1], out[0, 0, ankle, 1])                                  # input nose below ankle
        wide = out[0, 0, ankle, 0] - out[0, 0, nose, 0]
        self.assertAlmostEqual(float(wide), 16 / float(scale[0]) * 2, places=4)

    def test_fixed_scale_ignores_the_window_extent(self):
        small, large = coco_window(), coco_window()
        large[..., 0, :2] *= 1.5
        first = motionbert.normalise(motionbert.coco_to_h36m(small), "fixed")[0]
        second = motionbert.normalise(motionbert.coco_to_h36m(large), "fixed")[0]
        np.testing.assert_array_equal(first[0, 0, 1], second[0, 0, 1])

    def test_missing_joints_stay_invisible(self):
        window = coco_window()
        window[0, 3, 10, :2] = np.nan
        out = motionbert.adapt(window)
        np.testing.assert_array_equal(out[0, 3, motionbert.H36M_NAMES.index("right wrist")], 0.0)
        self.assertTrue(np.isfinite(out).all())

    def test_an_unknown_normalisation_is_refused(self):
        with self.assertRaises(ValueError):
            motionbert.normalise(motionbert.coco_to_h36m(coco_window()), "image")

    def test_facing_frame_undoes_a_turn_about_the_vertical(self):
        rng = np.random.default_rng(0)
        points = rng.normal(0, 0.2, (48, 17, 3)).astype(np.float32)
        points[:, motionbert.RIGHT_HIP] = [0.5, 0, 0]
        points[:, motionbert.LEFT_HIP] = [-0.5, 0, 0]
        points[:, motionbert.RIGHT_SHOULDER] = [0.5, -1, 0]
        points[:, motionbert.LEFT_SHOULDER] = [-0.5, -1, 0]
        points[:, motionbert.NECK] = [0, -1, 0]
        points[:, motionbert.ROOT_JOINT] = 0
        angle = np.radians(40)
        turn = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]], np.float32)
        np.testing.assert_allclose(motionbert.facing_frame(points @ turn.T), motionbert.facing_frame(points), atol=1e-4)

    def test_camera_target_is_root_relative_and_faces_the_camera_axes(self):
        spl_sequence = np.zeros((48, 17, 3))
        spl_sequence[..., 2] = np.arange(17)[None] / 16
        spl_sequence[..., 0] = np.where(np.arange(17) % 2 == 0, 0.3, -0.3)[None]
        info = {"torso_ft": 1.7, "hip_height_ft": 3.0}
        camera = project.Camera(0.0, 0.0, 9.0, 1.5)
        target = motionbert.camera_target(spl_sequence, info, camera, 2.0)
        np.testing.assert_allclose(target[:, motionbert.ROOT_JOINT], 0.0, atol=1e-5)
        self.assertGreater(target[0, 16, 0], target[0, 13, 0])                # right wrist right of the left wrist


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = motionbert.Backbone(**TINY)

    def test_a_48_frame_window_gives_tokens_and_3d(self):
        x = torch.tensor(motionbert.adapt(coco_window()))
        self.assertEqual(self.model.tokens(x).shape, (2, 48, 17, 24))
        self.assertEqual(self.model(x).shape, (2, 48, 17, 3))

    def test_masked_forward_hides_masked_joints(self):
        x = torch.tensor(motionbert.adapt(coco_window()))
        mask = torch.zeros(2, 48, 17, dtype=torch.bool)
        mask[:, :, 13] = True
        changed = x.clone()
        changed[:, :, 13, :2] += 0.3
        self.model.eval()
        with torch.no_grad():
            np.testing.assert_allclose(self.model.masked_forward(x, mask)[1].numpy(),
                                       self.model.masked_forward(changed, mask)[1].numpy(), atol=1e-5)
        self.assertEqual(self.model.masked_forward(x, mask)[1].shape, (2, 48, 17, 2))

    def test_parameter_groups_give_the_heads_the_higher_rate(self):
        low, high = self.model.parameter_groups()
        self.assertEqual((low["lr"], high["lr"]), (motionbert.BACKBONE_LR, motionbert.HEAD_LR))
        heads = {id(p) for p in self.model.net.head.parameters()} | {id(p) for p in self.model.decoder.parameters()}
        self.assertEqual({id(p) for p in high["params"]}, heads)
        self.assertFalse(heads & {id(p) for p in low["params"]})

    def test_freezing_removes_blocks_from_the_optimiser(self):
        before = len(self.model.parameter_groups()[0]["params"])
        self.model.freeze_blocks(1)
        self.assertLess(len(self.model.parameter_groups()[0]["params"]), before)


class WeightTests(unittest.TestCase):
    def test_a_wrong_file_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "weights.bin"
            path.write_bytes(b"not the weights")
            with self.assertRaises(ValueError):
                motionbert.weights(path)

    def test_the_recorded_file_passes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "weights.bin"
            path.write_bytes(b"weights")
            digest = extract.digest(path)
            with mock.patch.dict(motionbert.PROVENANCE["weights"], {"sha256": digest}):
                self.assertEqual(motionbert.weights(path), path)


class FakeFeatures:
    """Tokens where one H36M joint stands out, so its place in the map shows the joint order."""
    parameters = 0
    fold_info = {}

    def __init__(self, loud):
        self.loud = loud

    def tokens(self, sequences):
        out = np.zeros(np.asarray(sequences).shape[:3] + (2,), np.float32)
        out[:, :, self.loud, 0] = 1.0
        return out


class LayerTests(unittest.TestCase):
    def test_the_last_block_is_what_the_output_tokens_are_built_from(self):
        torch.manual_seed(0)
        model = motionbert.Backbone(dim_feat=16, dim_rep=32, depth=2, num_heads=2, mlp_ratio=2, maxlen=48).eval()
        x = torch.rand(2, 48, 17, 3)
        with torch.no_grad():
            expected = model.tokens(x)
            built = model.net.pre_logits(model.net.norm(model.layer_tokens(x, 2)))
            first = model.layer_tokens(x, 1)
        self.assertTrue(torch.allclose(built, expected, atol=1e-5))
        self.assertEqual(tuple(first.shape), (2, 48, 17, 16))
        self.assertFalse(torch.allclose(first, model.layer_tokens(x, 2)))

    def test_block_variants_only_change_which_tokens_are_read(self):
        self.assertEqual(motionbert.VARIANTS["mb-frozen-block3"].block, 3)
        self.assertEqual(motionbert.VARIANTS["mb-frozen-block3"].objective, "frozen")
        self.assertIsNone(motionbert.VARIANTS["mb-frozen"].block)


class RetentionTests(unittest.TestCase):
    def shots(self):
        rng = np.random.default_rng(0)
        clean = rng.normal(size=(1, 48, 17, 3)).astype(np.float32)
        faulted = clean.copy()
        faulted[:, :, motionbert.COCO_FROM_H36M[8]] += [0.3, 0.0, 0.0]     # the elbow and wrist of elbow_flare
        faulted[:, :, motionbert.COCO_FROM_H36M[10]] += [0.3, 0.0, 0.0]
        return np.concatenate([clean, faulted])

    def ratios(self, lifted, truth):
        return motionbert.retention_ratios(lifted, truth, np.array([1]), np.array([0]), "elbow_flare")

    def test_a_perfect_lift_keeps_all_of_the_fault(self):
        truth = self.shots()
        ratios = self.ratios(truth, truth)
        self.assertAlmostEqual(float(ratios["fault_joints"][0]), 1.0, places=5)
        self.assertAlmostEqual(float(ratios["leak"][0]), 0.0, places=5)

    def test_a_lift_that_halves_the_fault_keeps_half(self):
        truth = self.shots()
        lifted = truth.copy()
        lifted[1] = (truth[0] + truth[1]) / 2
        self.assertAlmostEqual(float(self.ratios(lifted, truth)["fault_joints"][0]), 0.5, places=5)

    def test_jitter_on_other_joints_shows_as_leak_not_as_kept_fault(self):
        truth = self.shots()
        lifted = truth.copy()
        lifted[1, :, 4] += [0.3, 0.0, 0.0]
        ratios = self.ratios(lifted, truth)
        self.assertAlmostEqual(float(ratios["fault_joints"][0]), 1.0, places=5)
        self.assertGreater(float(ratios["leak"][0]), 0.0)
        self.assertGreater(float(ratios["all_joints"][0]), 1.0)


class LocalisationTests(unittest.TestCase):
    def test_every_coco_joint_maps_to_the_token_built_from_it(self):
        for coco, token in enumerate(motionbert.COCO_FROM_H36M):
            self.assertIn(coco, motionbert.H36M_SOURCES[token] if coco not in (3, 4) else (3, 4))

    def test_the_map_is_in_coco_order_and_the_score_is_unchanged(self):
        wrist = motionbert.H36M_NAMES.index("right wrist")
        scorer = motionbert.H36MDense(FakeFeatures(wrist), "knn")
        queries, references = coco_window(2), coco_window(3)
        scorer.tokens = None
        scorer.project = lambda sequences: np.where(
            (np.arange(17) == wrist)[None, None, :, None], 1.0 if len(sequences) == 2 else 0.0, 0.0
        ) * np.ones((len(sequences), 48, 17, 2))
        tokens = scorer.token_map(queries, references)
        coco = scorer.deviation_map(queries, references)
        self.assertEqual(int(np.nanargmax(tokens[0, 0])), wrist)
        self.assertEqual(int(np.nanargmax(coco[0, 0])), 10)                   # COCO right wrist
        np.testing.assert_allclose(scorer.score(queries, references), dense.top_mean(tokens, scorer.top))


class ScorerTests(unittest.TestCase):
    def test_dense_visibility_follows_the_h36m_joint_order(self):
        window = coco_window(1)
        window[:, :, 10, :2] = np.nan                                         # COCO right wrist
        visible = motionbert.H36MDense.visible(window)[0, 0]
        self.assertFalse(visible[motionbert.H36M_NAMES.index("right wrist")])
        self.assertTrue(visible[10])                                          # H36M head is not COCO joint 10
        self.assertFalse(dense.DenseScorer.visible(window)[0, 0, 10])


if __name__ == "__main__":
    unittest.main()
