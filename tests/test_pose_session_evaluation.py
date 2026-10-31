"""Frozen evaluation safeguards; these are software tests, not motion accuracy."""
import ast
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
NOTEBOOK=ROOT/'archive/notebooks/pose/CourtVision_Pose_Consistency_SPL.ipynb'
NAMES=[f'{side}_{j}' for side in ('LEFT','RIGHT') for j in ('SHOULDER','ELBOW','WRIST','HIP','KNEE','ANKLE','THUMB','PINKY')]

def definitions():
    nb=json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    ns={'np':np,'torch':torch,'nn':nn,'Path':Path,'hashlib':hashlib}
    for tag in ['pose_session_setup','pose_session_definitions']:
        cell=next(c for c in nb['cells'] if tag in c.get('metadata',{}).get('tags',[]))
        tree=ast.parse(''.join(cell['source']))
        tree.body=[node for node in tree.body if isinstance(node,(ast.FunctionDef,ast.ClassDef))]
        exec(compile(tree,str(NOTEBOOK),'exec'),ns)
    return ns

class SessionEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.ns=definitions()

    @staticmethod
    def trial(fps=60):
        frames=[]
        for i in range(4*fps+1):
            t=i/fps
            player={n:[0.,0.,0.] for n in NAMES}
            for side,x in [('LEFT',-.5),('RIGHT',.5)]:
                for joint in ('SHOULDER','ELBOW','WRIST','HIP','KNEE','ANKLE','THUMB','PINKY'):
                    player[f'{side}_{joint}']=[x,0.,2. if joint=='SHOULDER' else 0.]
            player['RIGHT_WRIST']=[.5,t,3.-abs(t-2)]
            frames.append({'frame':i,'time':t*1000,'data':{'player':player}})
        return {'participant_id':'P0001','trial_date':'2025-12-18','sampling_rate':fps,
                'trial_id':'T0004','tracking':frames}

    def test_timestamp_resampling_preserves_physical_motion_across_rates(self):
        prepare=self.ns['session_prepare']
        a,ia=prepare(self.trial(60),NAMES)
        b,ib=prepare(self.trial(30),NAMES,expected_fps=30)
        self.assertEqual(a.shape,(48,64))
        self.assertEqual(ia['anchor_seconds'],ib['anchor_seconds'])
        np.testing.assert_allclose(a,b,atol=1e-6)

    def test_wrong_session_player_or_rate_is_rejected(self):
        for key,value in [('participant_id','P0002'),('trial_date','2024-08-28'),('sampling_rate',30)]:
            raw=self.trial();raw[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                self.ns['session_prepare'](raw,NAMES)

    def test_missing_hand_inside_window_is_rejected_not_invented(self):
        raw=self.trial();raw['tracking'][120]['data']['player']['LEFT_PINKY']=[None]*3
        with self.assertRaisesRegex(ValueError,'Missing coordinate'):
            self.ns['session_prepare'](raw,NAMES)
        raw=self.trial()
        for frame in raw['tracking']:del frame['data']['player']['RIGHT_THUMB']
        with self.assertRaisesRegex(ValueError,'Missing coordinate'):
            self.ns['session_prepare'](raw,NAMES)

    def test_missing_coordinates_outside_window_are_not_filled_or_used(self):
        raw=self.trial()
        original,_=self.ns['session_prepare'](raw,NAMES)
        raw['tracking'][-1]['data']['player']['LEFT_PINKY']=[None]*3
        result,_=self.ns['session_prepare'](raw,NAMES)
        np.testing.assert_array_equal(original,result)
        self.assertEqual(raw['tracking'][-1]['data']['player']['LEFT_PINKY'],[None]*3)

    def test_compatibility_files_cannot_be_scored_as_evaluation(self):
        source=json.loads((ROOT/'data/pose/spl_session_evaluation_source.json').read_text())
        compatibility,evaluation=self.ns['session_partition'](source)
        self.assertEqual((len(compatibility),len(evaluation)),(3,85))
        self.assertFalse({x['name'] for x in compatibility}&{x['name'] for x in evaluation})
        source['trials'][0]['role']='evaluation'
        with self.assertRaisesRegex(ValueError,'roles changed'):
            self.ns['session_partition'](source)

    def test_frozen_hash_mismatch_fails_instead_of_refreezing(self):
        cache=ROOT/'.cache';cache.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as folder:
            p=Path(folder)/'weights.pt';p.write_bytes(b'frozen model')
            plan={'frozen_sha256':{'weights.pt':hashlib.sha256(p.read_bytes()).hexdigest()}}
            self.ns['session_check_freeze'](folder,plan)
            p.write_bytes(b'changed model')
            with self.assertRaisesRegex(ValueError,'changed or missing'):
                self.ns['session_check_freeze'](folder,plan)

    def test_evaluation_cells_have_no_training_or_optimization_calls(self):
        nb=json.loads(NOTEBOOK.read_text(encoding='utf-8'))
        for cell in nb['cells']:
            if cell['cell_type']!='code' or not any(t.startswith('pose_session_') for t in cell.get('metadata',{}).get('tags',[])):continue
            for node in ast.walk(ast.parse(''.join(cell['source']))):
                if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute):
                    self.assertNotIn(node.func.attr,{'train','backward','step','zero_grad','fit'})

if __name__=='__main__':unittest.main()
