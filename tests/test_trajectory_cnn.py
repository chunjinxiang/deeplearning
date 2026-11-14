"""Frozen CNN parity against saved validation predictions; no model training."""
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import torch
from courtvision.trajectory_cnn import FrozenTrajectoryCNNScorer

ROOT=Path(__file__).resolve().parents[1]

class FrozenCNNTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.folder=ROOT/'live-demo/assets/cnn'
        cls.source=ROOT/'outputs/trajectory_architecture_comparison_v1'
        cls.scorer=FrozenTrajectoryCNNScorer(cls.folder)

    def test_probabilities_match_all_23_saved_validation_attempts(self):
        manifest=json.loads((self.source/'result_manifest.json').read_text())
        path=self.source/'practice_validation_inputs.npz'
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),manifest['dataset_hashes'][path.name])
        prior=pd.read_csv(self.source/'predictions.csv',dtype={'shot_id':str})
        prior=prior[(prior.dataset=='practice_validation')&(prior.model=='1D CNN')]
        inputs=np.load(path)
        self.assertEqual(len(prior),23)
        np.testing.assert_array_equal(prior.shot_id,inputs['ids'].astype(str))
        result=self.scorer.predict(inputs['raw'])
        np.testing.assert_allclose([p['made_score'] for p in result],prior.made_score,atol=1e-6,rtol=0)
        np.testing.assert_array_equal([p['predicted'] for p in result],prior.predicted)

    def test_empty_or_missing_trajectory_is_not_a_confident_prediction(self):
        self.assertEqual(self.scorer.predict(np.zeros((0,32,6),np.float32)),[])
        result=self.scorer.predict(np.zeros((1,32,6),np.float32))[0]
        self.assertEqual(result['predicted'],'unknown');self.assertIsNone(result['made_score'])

    def test_invalid_features_are_rejected(self):
        for raw in [np.zeros((32,6)),np.full((1,32,6),np.nan),np.full((1,32,6),2)]:
            with self.assertRaises(ValueError):self.scorer.predict(raw)

    def test_packaged_weights_are_exact_originals_and_frozen(self):
        for item in self.scorer.manifest['checkpoints']:
            self.assertEqual((self.folder/item['path']).read_bytes(),(self.source/item['path']).read_bytes())
        for model,_,_ in self.scorer.members:
            self.assertFalse(model.training)
            self.assertFalse(any(p.requires_grad for p in model.parameters()))
            self.assertEqual(sum(p.numel() for p in model.parameters()),1122)

if __name__=='__main__':unittest.main()
