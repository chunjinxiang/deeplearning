"""Stage 1 software safeguards; these tests do not measure pose accuracy."""
import ast
import json
from pathlib import Path
import tempfile
import unittest
import warnings
from collections import Counter

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT/'archive/notebooks/pose/CourtVision_Pose_Stage1_Videos.ipynb'


def definitions():
    nb = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    ns = {'np':np,'pd':pd,'Path':Path,'Counter':Counter,'warnings':warnings}
    for tag in ['stage1_sources','stage1_processing','stage1_export','stage1_measurement_definitions']:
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
        data = json.loads((ROOT/'data/pose/stage1_shots.json').read_text())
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

    def test_angles_reject_missing_and_degenerate_limbs(self):
        angle = self.ns['angle_degrees']
        a = np.array([[1.,0.], [1.,0.], [0.,0.], [np.nan,0.]])
        b = np.zeros((4,2))
        c = np.array([[0.,1.], [-1.,0.], [0.,1.], [0.,1.]])
        result = angle(a,b,c)
        np.testing.assert_allclose(result[:2],[90.,180.])
        self.assertTrue(np.isnan(result[2:]).all())

    @staticmethod
    def synthetic_pose():
        names = ['nose','left_eye','right_eye','left_ear','right_ear',
                 'left_shoulder','right_shoulder','left_elbow','right_elbow',
                 'left_wrist','right_wrist','left_hip','right_hip',
                 'left_knee','right_knee','left_ankle','right_ankle']
        points = np.array([[30.,10.]]*17)
        points[5:17] = [[20,20],[40,20],[20,10],[40,10],[30,10],[40,0],
                        [20,60],[40,60],[20,80],[40,80],[20,100],[40,100]]
        return np.tile(points,(4,1,1)),np.ones((4,17),bool),names,np.ones(4,bool)

    def test_shooting_and_guide_arm_follow_reported_handedness(self):
        xy,valid,names,window = self.synthetic_pose()
        extract = self.ns['extract_motion_features']
        right,scale = extract(xy,valid,names,'right',window)
        left,_ = extract(xy,valid,names,'left',window)
        np.testing.assert_allclose(right[:,0],180.)
        np.testing.assert_allclose(right[:,1],90.)
        np.testing.assert_allclose(left[:,0],90.)
        np.testing.assert_allclose(left[:,1],180.)
        np.testing.assert_allclose(right[:,5],.5)  # y points down; wrist height is positive up
        np.testing.assert_allclose(left[:,4],.25)  # x is not mirrored for a left-handed player
        self.assertEqual(scale,40.)
        with self.assertRaises(ValueError):
            extract(xy,valid,names,'unknown',window)

    def test_features_ignore_translation_and_uniform_scale(self):
        xy,valid,names,window = self.synthetic_pose()
        extract = self.ns['extract_motion_features']
        original,_ = extract(xy,valid,names,'right',window)
        transformed,_ = extract(xy*3.2+np.array([1500.,900.]),valid,names,'right',window)
        np.testing.assert_allclose(original,transformed,atol=1e-6)

    def test_invalid_shooting_wrist_does_not_erase_unrelated_features(self):
        xy,valid,names,window = self.synthetic_pose()
        original = xy.copy()
        valid[1,10] = False
        features,_ = self.ns['extract_motion_features'](xy,valid,names,'right',window)
        self.assertTrue(np.isnan(features[1,[0,4,5]]).all())
        self.assertTrue(np.isfinite(features[1,[1,2,3]]).all())
        np.testing.assert_equal(xy,original)

    def test_resampling_never_bridges_missing_or_long_time_gaps(self):
        resample = self.ns['resample_observed']
        times = np.arange(5,dtype=float)
        values = np.array([[0.],[1.],[np.nan],[3.],[4.]])
        result = resample(times,values,[-1.,0.,.5,1.5,2.,2.5,3.5,5.])[:,0]
        np.testing.assert_allclose(result[[1,2,6]],[0.,.5,3.5])
        self.assertTrue(np.isnan(result[[0,3,4,5,7]]).all())
        long_gap = resample(np.array([0.,1.,4.,5.]),np.array([[0.],[1.],[4.],[5.]]),[2.])
        self.assertTrue(np.isnan(long_gap).all())
        with self.assertRaises(ValueError):
            resample(np.array([0.,1.,1.]),np.ones((3,1)),[.5])

    def test_reference_excludes_measured_shot_and_keeps_units_separate(self):
        curves = np.tile(np.array([100.,0.,2.,4.,6.])[:,None,None],(1,10,2))
        curves[:,:,1] /= 100  # different units must not be merged into a single score
        ref,difference,coverage = self.ns['leave_one_out_difference'](curves,0)
        np.testing.assert_allclose(ref[:,0],3.)
        np.testing.assert_allclose(difference,[97.,.97])
        np.testing.assert_allclose(coverage,1.)
        curves[0] = 200.
        changed,_,_ = self.ns['leave_one_out_difference'](curves,0)
        np.testing.assert_allclose(ref,changed)

    def test_low_coverage_and_insufficient_reference_are_unscored(self):
        curves = np.ones((5,10,1))
        curves[0,:2] = np.nan
        _,difference,coverage = self.ns['leave_one_out_difference'](curves,0)
        self.assertTrue(np.isnan(difference).all())
        np.testing.assert_allclose(coverage,.8)
        _,difference,coverage = self.ns['leave_one_out_difference'](curves[:3],1)
        self.assertTrue(np.isnan(difference).all())
        np.testing.assert_allclose(coverage,0.)


if __name__ == '__main__':
    unittest.main()
