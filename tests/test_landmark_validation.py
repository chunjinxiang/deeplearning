"""Pre-training audit contracts. No actual annotations are written or changed."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from courtvision.landmark_annotations import Dataset,default_schema,empty_annotation,read_json,write_json
from tools.validate_court_landmarks import (CANONICAL_MAPPING,check_split_leakage,
    convert_external_candidate,local_ready,origin_name,recording_name,signed_area,finalize)


class LandmarkValidationTests(unittest.TestCase):
    def test_frames_and_augmentations_share_recording_group(self):
        names = ['milan-baskonia-r26-2025-26_frame000065_jpg.rf.aaa.jpg',
                 'milan-baskonia-r26-2025-26_frame000071_jpg.rf.bbb.jpg']
        self.assertNotEqual(origin_name(names[0]),origin_name(names[1]))
        self.assertEqual(recording_name(names[0]),recording_name(names[1]))
        self.assertEqual(recording_name(names[0]),'milan-baskonia-r26-2025-26')

    def test_numbered_game_images_share_group(self):
        self.assertEqual(recording_name('milan-panathinaikos-game-image-27_JPG.rf.aaa.jpg'),
                         recording_name('milan-panathinaikos-game-image-24_JPG.rf.bbb.jpg'))

    def test_right_basket_mapping_preserves_local_handedness(self):
        points = {'37':[8,1],'38':[10,5],'28':[3,1],'30':[4,5]}
        self.assertLess(signed_area([points[k] for k in ['37','28','30','38']]),0)
        self.assertGreater(signed_area([points[k] for k in CANONICAL_MAPPING['right']]),0)
        self.assertEqual(CANONICAL_MAPPING['right'],['38','30','28','37'])

    def external_row(self):
        return dict(key='train/fixture.jpg',width=640,height=640,pixel_sha256='pixels',
            all_ids={key:dict(xy=[10.,20.],visibility=2,in_bounds=True) for key in ['04','12','14','05']})

    def test_unlabeled_coco_zero_is_not_supervised_invisibility(self):
        row = self.external_row()
        row['all_ids']['04'].update(visibility=0,xy=[-3.,-1.],in_bounds=False)
        result = convert_external_candidate(row,'left',default_schema())
        point = result['landmarks'][0]
        self.assertEqual(point['state'],'unlabeled')
        self.assertIsNone(point['xy'])
        self.assertFalse(point['coordinate_mask'])
        self.assertFalse(point['visibility_mask'])
        self.assertEqual(point['raw_coco']['xy'],[-3.,-1.])

    def test_occluded_coco_one_uses_visibility_only(self):
        row = self.external_row()
        row['all_ids']['12']['visibility'] = 1
        point = convert_external_candidate(row,'left',default_schema())['landmarks'][1]
        self.assertIsNone(point['xy'])
        self.assertFalse(point['coordinate_mask'])
        self.assertTrue(point['visibility_mask'])
        self.assertEqual(point['state'],'not_visible')

    def test_outside_point_is_never_clamped_or_promoted(self):
        row = self.external_row()
        row['all_ids']['14'].update(xy=[640.,20.],in_bounds=False)
        snapshot = deepcopy(row)
        result = convert_external_candidate(row,'left',default_schema())
        self.assertEqual(row,snapshot)
        self.assertFalse(result['landmarks'][2]['coordinate_mask'])
        self.assertFalse(result['approved_for_training'])

    def valid_local_row(self):
        return dict(saved=True,errors=[],warnings=[],newer_draft=False,review_status='reviewed',
                    supervised_points=4,geometry_review='unverified')

    def test_unknown_metric_dimensions_do_not_block_reviewed_pixel_targets(self):
        self.assertTrue(local_ready(self.valid_local_row(),dict(decision='pixel_ready')))

    def test_reviewed_all_uncertain_is_not_a_training_example(self):
        row = self.valid_local_row()
        row['supervised_points'] = 0
        self.assertFalse(local_ready(row,dict(decision='pixel_ready')))

    def test_pending_drafts_and_visual_flags_block_release(self):
        row = self.valid_local_row()
        row['newer_draft'] = True
        self.assertFalse(local_ready(row,dict(decision='pixel_ready')))
        row['newer_draft'] = False
        self.assertFalse(local_ready(row,dict(decision='manual_review')))

    def test_leakage_guard_checks_all_shared_source_relationships(self):
        for field in ('court_group','video_sha256','upstream_group','pixel_sha256','parent_image'):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError,'Split leakage'):
                    check_split_leakage([{field:'shared', 'split':'train'},{field:'shared','split':'test'}])

    def test_duplicates_inside_one_partition_are_not_cross_split_leakage(self):
        self.assertTrue(check_split_leakage([dict(court_group='same',split='train'),
            dict(court_group='same',split='train'),dict(court_group='other',split='test')])['passed'])

    def test_stale_visual_findings_are_rejected_before_release(self):
        with TemporaryDirectory() as temporary:
            dataset = Dataset(Path(temporary)/'dataset')
            entry = dataset.add_image(np.zeros((20,20,3),np.uint8),dict(kind='fixture'),'court')
            row = self.valid_local_row()
            row.update(image_id=entry['image_id'],label_sha256='current',source='fixture')
            findings = dict(external_archive_sha256='archive',court_group_assignments={'court':'train'},
                local=[dict(image_id=entry['image_id'],label_sha256='stale',decision='pixel_ready')])
            with self.assertRaisesRegex(ValueError,'Stale visual finding'):
                finalize(dataset,[row],[],dict(sha256='archive'),findings,Path(temporary))
            self.assertFalse((Path(temporary)/'ready_training_index.json').exists())


if __name__=='__main__':
    unittest.main()
