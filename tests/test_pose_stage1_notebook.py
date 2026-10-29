"""Stage 1 software safeguards; these tests do not measure pose accuracy."""
import ast
import json
from pathlib import Path
import tempfile
import unittest
from collections import Counter

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT/'notebooks/pose/CourtVision_Pose_Stage1_Videos.ipynb'


def definitions():
    nb = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    ns = {'np':np,'pd':pd,'Path':Path,'Counter':Counter}
    for tag in ['stage1_sources','stage1_processing','stage1_export']:
        cell = next(c for c in nb['cells'] if tag in c.get('metadata',{}).get('tags',[]))
        tree = ast.parse(''.join(cell['source']))
        tree.body = [node for node in tree.body if isinstance(node,ast.FunctionDef)]
        exec(compile(tree,str(NOTEBOOK),'exec'),ns)
    return ns


class Stage1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = definitions()

    def test_manual_manifest_is_bounded_and_balanced(self):
        data = json.loads((NOTEBOOK.parent/'stage1_shots.json').read_text())
        self.ns['validate_manifest'](data)
        data['shots'][0]['roi_xyxy'][2] = 5000
        with self.assertRaises(ValueError):
            self.ns['validate_manifest'](data)

    def test_ambiguous_people_are_not_silently_assigned(self):
        select = self.ns['select_person']
        self.assertEqual(select([],1000),(None,'no_person'))
        self.assertEqual(select([[0,0,100,700],[100,0,200,650]],1000),(None,'ambiguous_people'))
        self.assertEqual(select([[0,0,10,50],[100,0,200,650]],1000),(1,'single_person'))

    def test_invalid_joints_remain_missing_and_origin_is_restored(self):
        raw = np.tile([100.,200.,.9],(17,1)).astype(np.float32)
        raw[1,2] = .1
        raw[2,0] = np.nan
        raw[3,:2] = 0
        raw[4,0] = 700
        original = raw.copy()
        xy,valid = self.ns['prepare_keypoints'](raw,[500,700,1100,1700],.35)
        np.testing.assert_allclose(xy[0],[600,900])
        self.assertFalse(valid[1:5].any())
        self.assertTrue(np.isnan(xy[1:5]).all())
        np.testing.assert_equal(raw,original)

    def test_jump_flags_do_not_bridge_missing_observations(self):
        jump = self.ns['jump_flag']
        before=np.zeros((17,2));after=before.copy();after[9]=[300,0]
        observed=np.ones(17,dtype=bool)
        self.assertTrue(jump(before,observed,after,observed,1000))
        absent=observed.copy();absent[9]=False
        self.assertFalse(jump(before,absent,after,observed,1000))
        self.assertFalse(jump(None,None,after,observed,1000))

    def test_rerun_preserves_human_review(self):
        create = self.ns['create_review_checklist']
        shot={'shot_id':'red_01','player_id':'red_shirt','source':'video.MOV',
              'start_seconds':1,'end_seconds':4}
        cache = ROOT/'.cache'
        cache.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            p=Path(tmp)/'review.csv'
            self.assertTrue(create(p,[shot]))
            p.write_text('reviewer,notes\nuser,keep my annotation\n')
            before=p.read_bytes()
            self.assertFalse(create(p,[shot]))
            self.assertEqual(before,p.read_bytes())

    def test_all_cells_parse_and_no_package_or_training_calls(self):
        nb=json.loads(NOTEBOOK.read_text(encoding='utf-8'))
        for cell in nb['cells']:
            if cell['cell_type'] != 'code':continue
            tree=ast.parse(''.join(cell['source']))
            for node in ast.walk(tree):
                if isinstance(node,ast.ImportFrom):
                    self.assertFalse((node.module or '').startswith('courtvision'))
                if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute):
                    self.assertNotIn(node.func.attr,{'train','backward'})


if __name__ == '__main__':
    unittest.main()
