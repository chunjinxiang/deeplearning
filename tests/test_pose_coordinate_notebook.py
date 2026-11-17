"""Direct-coordinate software checks; these are not consistency-accuracy tests."""
import ast
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT/'archive/notebooks/pose/CourtVision_Pose_Consistency_SPL.ipynb'
NAMES = [f'{side}_{joint}' for side in ('LEFT','RIGHT')
         for joint in ('SHOULDER','ELBOW','WRIST','HIP','KNEE','ANKLE','THUMB','PINKY')]


def definitions():
    nb = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    ns = {'np':np,'torch':torch,'nn':nn}
    for tag in ('pose_coordinate_definitions','pose_coordinate_model'):
        cell = next(c for c in nb['cells'] if tag in c.get('metadata',{}).get('tags',[]))
        tree = ast.parse(''.join(cell['source']))
        tree.body = [n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))]
        exec(compile(tree,str(NOTEBOOK),'exec'),ns)
    return ns


class CoordinateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = definitions()
        torch.set_num_threads(2)

    def fixture(self):
        times = np.linspace(0,2,61)
        xyz = np.zeros((len(times),len(NAMES),3))
        for side,x in [('LEFT',-1.),('RIGHT',1.)]:
            for joint in ('SHOULDER','ELBOW','WRIST','HIP','KNEE','ANKLE','THUMB','PINKY'):
                xyz[:,NAMES.index(f'{side}_{joint}'),0] = x
            xyz[:,NAMES.index(f'{side}_SHOULDER'),2] = 2
        xyz[:,NAMES.index('RIGHT_WRIST'),:] = [1.,2.,3.]
        return times,xyz

    def test_coordinate_order_shape_and_scale(self):
        times,xyz = self.fixture()
        before = xyz.copy()
        x,scale = self.ns['coordinate_sequence'](times,xyz,NAMES,.5,1.5)
        self.assertEqual(x.shape,(48,64))
        self.assertEqual(scale,2.)
        start = 3*NAMES.index('RIGHT_WRIST')
        np.testing.assert_allclose(x[start:start+3],np.tile([[.5],[1.],[1.5]],(1,64)))
        np.testing.assert_array_equal(xyz,before)

    def test_input_invariant_to_global_translation_and_uniform_scale(self):
        times,xyz = self.fixture()
        a,_ = self.ns['coordinate_sequence'](times,xyz,NAMES,.5,1.5)
        b,_ = self.ns['coordinate_sequence'](times,xyz*7.3+[120.,-50.,4.],NAMES,.5,1.5)
        np.testing.assert_allclose(a,b,atol=1e-6)

    def test_missing_degenerate_or_incomplete_data_are_not_silently_filled(self):
        times,xyz = self.fixture()
        extract = self.ns['coordinate_sequence']
        missing = xyz.copy();missing[30,2,0] = np.nan
        with self.assertRaisesRegex(ValueError,'Missing coordinate'):
            extract(times,missing,NAMES,.5,1.5)
        with self.assertRaisesRegex(ValueError,'Incomplete'):
            extract(times,xyz,NAMES,-.1,1.5)
        with self.assertRaisesRegex(ValueError,'Degenerate torso'):
            extract(times,np.zeros_like(xyz),NAMES,.5,1.5)
        indices = np.r_[0:25,28:61]
        with self.assertRaisesRegex(ValueError,'Timestamp gap'):
            extract(times[indices],xyz[indices],NAMES,.5,1.5)

    def test_normalization_uses_training_only_and_has_finite_constant_channels(self):
        x = np.full((4,48,64),3.,dtype=np.float32)
        training = np.array([True,True,False,False])
        x[2:] = 1000
        mean,std = self.ns['coordinate_normalization'](x,training)
        np.testing.assert_allclose(mean,3.)
        np.testing.assert_allclose(std,.01)
        x[2:] = -1e6
        other = self.ns['coordinate_normalization'](x,training)
        np.testing.assert_array_equal(mean,other[0])
        np.testing.assert_array_equal(std,other[1])
        with self.assertRaises(ValueError):
            self.ns['coordinate_normalization'](x,np.zeros(4,bool))

    def test_template_does_not_read_validation_or_development_trials(self):
        x = np.zeros((4,48,64))
        x[1] = 2;x[2:] = 1000
        training = np.array([True,True,False,False])
        template = self.ns['coordinate_template'](x,training)
        np.testing.assert_allclose(template,1.)
        x[2:] = -1000
        np.testing.assert_array_equal(template,self.ns['coordinate_template'](x,training))

    def test_matched_cohort_rejects_changed_split_and_order(self):
        table = pd.DataFrame({'trial_id':['T0001','T0076','T0101'],
                              'trial_number':[1,76,101],'split':['train','validation','test']})
        check = self.ns['check_coordinate_cohort']
        check(table,table.trial_id.tolist())
        with self.assertRaises(ValueError):
            check(table,table.trial_id.tolist()[::-1])
        changed = table.copy();changed.loc[2,'split'] = 'train'
        with self.assertRaisesRegex(ValueError,'split assignments'):
            check(changed,table.trial_id.tolist())

    def test_coordinate_model_shape_gradients_and_invalid_input(self):
        model = self.ns['CoordinateAutoencoder']()
        x = torch.randn(3,48,64)
        y = model(x)
        self.assertEqual(y.shape,x.shape)
        self.assertEqual(model.encoder(x).shape,(3,16))
        (y-x).square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        with self.assertRaises(ValueError):
            model(torch.zeros(2,20,64))
        with self.assertRaises(ValueError):
            model(torch.zeros(2,48,32))


if __name__ == '__main__':
    unittest.main()
