"""Software checks for the independent pose notebook; not basketball accuracy tests."""
import ast
import json
from pathlib import Path
import unittest

import numpy as np
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'notebooks/pose/CourtVision_Pose_Consistency_SPL.ipynb'


def notebook_namespace():
    cells = json.loads(NOTEBOOK.read_text(encoding='utf-8'))['cells']
    namespace = {'np': np, 'torch': torch, 'nn': nn, 'json': json, 'Path': Path}
    for tag in ('pose_processing', 'pose_baselines', 'pose_model'):
        cell = next(c for c in cells if tag in c.get('metadata', {}).get('tags', []))
        source = ''.join(cell['source'])
        if tag == 'pose_baselines':
            # Load definitions only. Do not download, train, plot or export during tests.
            tree = ast.parse(source)
            tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
            source = compile(tree, f'{NOTEBOOK.name}:{tag}', 'exec')
        exec(source, namespace)
    return namespace


class PoseNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = notebook_namespace()
        torch.set_num_threads(2)

    def test_known_angles_and_degenerate_bone(self):
        angle = self.ns['joint_angle']
        a = np.array([[1., 0, 0], [1, 0, 0], [0, 0, 0]])
        b = np.zeros((3, 3))
        c = np.array([[0., 1, 0], [-1, 0, 0], [1, 0, 0]])
        actual = angle(a, b, c)
        np.testing.assert_allclose(actual[:2], [90, 180])
        self.assertTrue(np.isnan(actual[2]))

    def test_angles_invariant_to_rigid_motion_and_scale(self):
        rng = np.random.default_rng(3)
        a, b, c = rng.normal(size=(3, 10, 3))
        rotation = np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])
        transform = lambda points: (points @ rotation) * 4 + np.array([7., 2, -3])
        angle = self.ns['joint_angle']
        np.testing.assert_allclose(angle(a, b, c), angle(transform(a), transform(b), transform(c)))

    def test_short_gap_interpolation_does_not_modify_input(self):
        values = np.array([10., np.nan, np.nan, 40.])
        original = values.copy()
        result = self.ns['fill_short_gaps'](values, max_gap=2)
        np.testing.assert_allclose(result, [10, 20, 30, 40])
        np.testing.assert_array_equal(values, original)

    def test_long_gaps_and_unobserved_edges_rejected(self):
        fill = self.ns['fill_short_gaps']
        for values in ([1, np.nan, np.nan, np.nan, 5], [np.nan, 2, 3], [1, 2, np.nan], [np.nan]*5):
            with self.subTest(values=values), self.assertRaises(ValueError):
                fill(values, max_gap=2)

    def test_chronological_split_boundaries(self):
        split = self.ns['split_for_trial']
        self.assertEqual([split(i) for i in [1, 75, 76, 100, 101, 125]],
                         ['train', 'train', 'validation', 'validation', 'test', 'test'])
        for number in [0, 126]:
            with self.assertRaises(ValueError):
                split(number)

    def test_dtw_identity_constant_offset_and_time_warp(self):
        dtw = self.ns['dtw_distance']
        a = np.zeros((8, 16))
        self.assertEqual(dtw(a, a), 0)
        self.assertAlmostEqual(dtw(a, a + 12), 12)
        x = np.array([[0., 0, 1, 1, 2, 2]])
        y = np.array([[0., 1, 1, 1, 2, 2]])
        self.assertEqual(dtw(x, y), 0)

    def test_dtw_invalid_data_rejected(self):
        dtw = self.ns['dtw_distance']
        with self.assertRaises(ValueError):
            dtw(np.zeros((8, 4)), np.zeros((7, 4)))
        with self.assertRaises(ValueError):
            dtw(np.zeros((8, 4)), np.full((8, 4), np.nan))
        with self.assertRaises(ValueError):
            dtw(np.zeros((8, 4)), np.zeros((8, 10)), band=2)

    def test_normalization_constant_channels_are_finite(self):
        mean, std = self.ns['fit_normalization'](np.full((3, 8, 64), 45., dtype=np.float32))
        self.assertEqual(mean.shape, (1, 8, 1))
        np.testing.assert_allclose(mean, 45)
        np.testing.assert_allclose(std, 1)

    def test_autoencoder_shape_and_gradient(self):
        model = self.ns['PoseAutoencoder']()
        inputs = torch.randn(3, 8, 64)
        output = model(inputs)
        self.assertEqual(output.shape, inputs.shape)
        self.assertEqual(model.encoder(inputs).shape, (3, 16))
        (output - inputs).square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        with self.assertRaises(ValueError):
            model(torch.zeros(2, 5, 32))

    def test_real_trial_loading_and_pose_shape_when_downloaded(self):
        path = ROOT / 'data/raw/spl_pose/2024-08-28/P0001/BB_FT_P0001_T0001.json'
        if not path.exists():
            self.skipTest('SPL source data not downloaded; run the pose notebook first.')
        raw, times, joints = self.ns['load_trial'](path)
        sequence, info = self.ns['pose_sequence'](times, joints)
        self.assertEqual(raw['participant_id'], 'P0001')
        self.assertEqual(sequence.shape, (8, 64))
        self.assertTrue(np.isfinite(sequence).all())
        self.assertTrue(((sequence >= 0) & (sequence <= 180)).all())
        self.assertGreater(info['end_seconds'], info['start_seconds'])


if __name__ == '__main__':
    unittest.main()
