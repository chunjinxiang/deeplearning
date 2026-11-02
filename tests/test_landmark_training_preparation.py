"""Contracts for dataset conversion, not model training or inference changes."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from courtvision.landmark_annotations import default_schema, training_targets
from tools.prepare_court_landmark_training import (approved_external, eligible_baskets,
    external_document, free_throw_collinearity, schema_evidence, select_representatives, verify_hashes)
from tools.validate_court_landmarks import CANONICAL_MAPPING


class LandmarkPreparationTests(unittest.TestCase):
    def row(self, side='left'):
        points = {k:dict(xy=[0.,0.],visibility=0,in_bounds=True)
                  for names in CANONICAL_MAPPING.values() for k in names}
        for name,xy in zip(CANONICAL_MAPPING[side],[[10.,10.],[100.,15.],[110.,100.],[15.,105.]]):
            points[name] = dict(xy=xy,visibility=2,in_bounds=True)
        return dict(key='train/example.jpg',origin='recording_frame001',recording_group='recording',
            all_ids=points,width=640,height=640,pixel_sha256='pixels',errors=[])

    def finding(self,row,**kwargs):
        return dict(key=row['key'],pixel_sha256=row['pixel_sha256'],decision='pixel_ready',
                    target_basket=kwargs.get('side','left'))

    def test_both_basket_mappings_can_be_converted_without_changing_inputs(self):
        for side in CANONICAL_MAPPING:
            row = self.row(side)
            snapshot = deepcopy(row)
            entry = dict(image_id='fixture',width=640,height=640)
            doc = external_document(entry,default_schema(),row,side,self.finding(row,side=side))
            self.assertEqual([p['external_id'] for p in doc['landmarks']],CANONICAL_MAPPING[side])
            self.assertEqual(row,snapshot)
            self.assertTrue(all(training_targets(doc)['coordinate_mask']))
            self.assertFalse(training_targets(doc)['geometry_compatible'])

    def test_zero_one_or_outside_visibility_cannot_become_observed_targets(self):
        for visibility,xy in ((0,[10.,10.]),(1,[10.,10.]),(2,[640.,10.]),(2,[float('nan'),10.])):
            row = self.row()
            row['all_ids']['04'].update(visibility=visibility,xy=xy)
            self.assertEqual(eligible_baskets(row),[])

    def test_second_basket_even_partly_labeled_blocks_whole_image_conversion(self):
        row = self.row()
        row['all_ids']['38']['visibility'] = 1
        self.assertEqual(eligible_baskets(row),[])

    def test_crossed_or_mirrored_quadrilaterals_are_not_released(self):
        row = self.row()
        row['all_ids']['12'],row['all_ids']['14'] = row['all_ids']['14'],row['all_ids']['12']
        self.assertEqual(eligible_baskets(row),[])

    def test_structural_eligibility_is_not_visual_approval(self):
        row = self.row()
        self.assertEqual(eligible_baskets(row),['left'])
        self.assertEqual(approved_external([row],[]),[])
        finding = self.finding(row)
        finding['decision'] = 'manual_review'
        self.assertEqual(approved_external([row],[finding]),[])

    def test_stale_pixels_are_rejected(self):
        row = self.row()
        finding = self.finding(row)
        finding['pixel_sha256'] = 'stale'
        with self.assertRaisesRegex(ValueError,'Stale'):
            approved_external([row],[finding])

    def test_augmentation_duplicates_cannot_inflate_released_origin_count(self):
        row = self.row()
        twin = dict(row,key='train/example_variant.jpg')
        with self.assertRaisesRegex(ValueError,'augmentation origin'):
            approved_external([row,twin],[self.finding(row),self.finding(twin)])
        self.assertEqual(len(select_representatives([row,twin])),1)

    def test_duplicate_review_keys_are_rejected(self):
        row = self.row()
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            approved_external([row],[self.finding(row),self.finding(row)])

    def test_missing_or_changed_source_files_stop_release(self):
        with TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError,'Inputs changed'):
                verify_hashes({'missing.json':'old'},Path(temporary))

    def test_skeleton_positions_are_not_numeric_keypoint_ids(self):
        ids = ['01','02','04','05','07','08','10','11','16','12','13','14','09','15','19',
               '25','34','21','17','23','27','41','40','32','26','35','31','37','38','30','28','29','33']
        pairs = [('04','05'),('04','12'),('05','14'),('12','13'),('13','14'),
                 ('37','38'),('38','30'),('37','28'),('28','29'),('29','30')]
        category = dict(keypoints=ids,skeleton=[[ids.index(a)+1,ids.index(b)+1] for a,b in pairs])
        evidence = schema_evidence(category)
        self.assertIn(['38','30'],evidence['named_skeleton_edges'])
        category['skeleton'].pop()
        with self.assertRaisesRegex(ValueError,'skeleton'):
            schema_evidence(category)

    def test_occluded_center_does_not_certify_independent_line_geometry(self):
        row = self.row()
        row['all_ids']['13'] = dict(xy=[105.,57.5],visibility=1,in_bounds=True)
        self.assertIsNone(free_throw_collinearity(row,'left')['observed_residual_px'])
        row['all_ids']['13']['visibility'] = 2
        self.assertAlmostEqual(free_throw_collinearity(row,'left')['observed_residual_px'],0.)


if __name__ == '__main__':
    unittest.main()
