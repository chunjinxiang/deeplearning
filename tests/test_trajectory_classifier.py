"""Regression checks against saved notebook outputs; no training or GPU work."""
from pathlib import Path
import json
import tempfile
import unittest
import numpy as np
import pandas as pd
import torch
from courtvision.trajectory_classifier import FrozenTrajectoryScorer, trajectory_input

ROOT=Path(__file__).resolve().parents[1]


class TrajectoryClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folders={'prior':ROOT/'outputs/trackid_trajectory_expansion_v1',
                     'expanded':ROOT/'outputs/trackid_outdoor_training_v1'}
        if not all((p/'frozen_manifest.json').exists() for p in cls.folders.values()):
            raise unittest.SkipTest('Local frozen experiment checkpoints are required for regression parity.')
        torch.set_num_threads(4)
        cls.scorers={k:FrozenTrajectoryScorer(v) for k,v in cls.folders.items()}

    def test_all_170_notebook_predictions_reproduce(self):
        # 23 validation + 21 own repeat + 20 Drone + 21 automatic, for both models.
        specs=[
            ('outputs/basket_interaction_candidate_v1/validation_inputs.npz',
             'outputs/trackid_outdoor_training_v1/validation_predictions.csv','stage',None,
             {'prior':'Own 109 + public 17','expanded':'Expanded reviewed batch'}),
            ('outputs/trackid_outdoor_transfer_v1/own_repeat_inputs.npz',
             'outputs/trackid_outdoor_transfer_v1/predictions.csv','model','Own repeat 21',
             {'prior':'Own 109 + public 17','expanded':'Expanded 525'}),
            ('outputs/trackid_outdoor_transfer_v1/drone_inputs.npz',
             'outputs/trackid_outdoor_transfer_v1/predictions.csv','model','Public Drone 20',
             {'prior':'Own 109 + public 17','expanded':'Expanded 525'}),
            ('outputs/automatic_gru_pilot_v1/automatic_inputs.npz',
             'outputs/automatic_gru_pilot_v1/predictions.csv','model',None,
             {'prior':'Own 109 + public 17','expanded':'Expanded 525'})]
        count=0
        for cache_path,pred_path,column,dataset,names in specs:
            data=np.load(ROOT/cache_path,allow_pickle=False)
            reference=pd.read_csv(ROOT/pred_path)
            if dataset:reference=reference[reference.dataset.eq(dataset)]
            for key,name in names.items():
                with self.subTest(cache=cache_path,model=key):
                    expected=reference[reference[column].eq(name)]
                    if 'shot_id' in data.files:
                        expected=expected.set_index('shot_id').loc[data['shot_id']]
                    actual=self.scorers[key].predict(data['raw'])
                    labels=expected.predicted.map({0:'missed',1:'made'}).fillna(expected.predicted).tolist()
                    self.assertEqual([r['predicted'] for r in actual],labels)
                    np.testing.assert_allclose([r['made_score'] for r in actual],expected.made_score,atol=1e-7,rtol=0)
                    count+=len(actual)
        self.assertEqual(count,170)

    def test_all_automatic_features_reproduce(self):
        folder=ROOT/'outputs/automatic_gru_pilot_v1'
        records=json.loads((ROOT/'data/automatic_gru_pilot_v1/records.json').read_text())
        expected=np.load(folder/'automatic_inputs.npz',allow_pickle=False)['raw']
        for i,r in enumerate(records):
            p=pd.read_csv(folder/'attempts'/f"{r['index']:04d}"/'positions.csv')
            raw,_=trajectory_input(p[['x','y']].to_numpy(),r['start'],r['end'],r['hoop'],30)
            np.testing.assert_array_equal(raw,expected[i])

    def test_no_observation_is_unknown_and_bad_inputs_rejected(self):
        scorer=self.scorers['expanded']
        result=scorer.predict(np.zeros((1,32,6),np.float32))[0]
        self.assertEqual(result,dict(predicted='unknown',made_score=None,outcome_source='no_observations'))
        with self.assertRaises(ValueError):scorer.predict(np.zeros((1,16,6)))
        bad=np.zeros((1,32,6));bad[0,0,4]=2
        with self.assertRaises(ValueError):scorer.predict(bad)

    def test_changed_checkpoint_is_rejected_before_loading(self):
        manifest=json.loads((self.folders['expanded']/'frozen_manifest.json').read_text())
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)
            (p/'frozen_manifest.json').write_text(json.dumps(manifest))
            (p/manifest['checkpoints'][0]['path']).write_bytes(b'changed checkpoint')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):FrozenTrajectoryScorer(p)


if __name__=='__main__':
    unittest.main()
