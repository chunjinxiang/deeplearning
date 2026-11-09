"""Safety and target semantics, with synthetic coordinates and zero optimizer steps."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from courtvision.court_registration_v2.core import empty_annotation, CONVENTION, write_json, digest
from courtvision.court_registration_v2.learning import targets, ROLES, decode, image_metrics
from courtvision.court_registration_v2.phase4 import (
    validate_development_index, summary, check_bundle, run_training)
from courtvision.landmark_cnn import letterbox, to_canvas, gaussian_targets, masked_losses


class Phase4Tests(unittest.TestCase):
    def fixture(self):
        doc = empty_annotation(dict(image_id='unit', path='fixture_only', sha256='fixture',
            court_id='unit_train', recording_id='unit', width=1920, height=1080))
        doc.update(review_status='reviewed', reviewer='unit', marking_convention=CONVENTION)
        doc['orientation'].update(visible_end='end_0', confirmed=True,
                                  end_0_anchor='unit basket', side_0_anchor='unit wall')
        for role, point in zip(ROLES, [[1400,700], [1450,900], [700,650], [650,880]]):
            doc['features']['end_0.'+role].update(state='visible', pixels=[point], confirmed=True)
        row = dict(image_id='unit', image_sha256='unit_digest', split='train', court_group='unit_train',
                   width=1920, height=1080, targets=targets(doc), source_video_sha256='unit_video')
        registry = dict(groups=[dict(court_group_id='unit_train', split='train', physical_aliases=[],
                                     identity_confirmed=True, usage_status='cleared', usage_evidence='fixture'),
                                dict(court_group_id='unit_val', split='validation', physical_aliases=[])])
        return doc, row, registry

    def test_all_mask_states_and_confirmation(self):
        doc, _, _ = self.fixture()
        for state in ('uncertain', 'occluded', 'not_visible', 'out_of_frame', 'unannotated', 'not_applicable'):
            with self.subTest(state=state):
                d = deepcopy(doc)
                f = d['features']['end_0.'+ROLES[0]]
                f.update(state=state, pixels=[] if state != 'uncertain' else [[400,400]])
                if state == 'not_applicable':
                    f['reason'] = 'synthetic fixture'
                result = targets(d)
                self.assertFalse(result['coordinate_mask'][0])
                self.assertIsNone(result['xy'][0])
                self.assertEqual(result['visibility_mask'][0], state in ('occluded','not_visible','out_of_frame'))
        doc['review_status'] = 'draft'
        self.assertFalse(any(targets(doc)['coordinate_mask']))

    def test_invalid_split_alias_and_recording_leakage(self):
        _, row, registry = self.fixture()
        validate_development_index(registry, [row])
        second = deepcopy(row)
        second.update(image_id='second', split='validation', court_group='unit_val', image_sha256='different')
        with self.assertRaisesRegex(ValueError, 'recording crosses'):
            validate_development_index(registry, [row, second])
        second['source_video_sha256'] = 'second_video'
        registry['groups'][1]['physical_aliases'] = ['unit_train']
        with self.assertRaisesRegex(ValueError, 'court/alias crosses'):
            validate_development_index(registry, [row, second])
        second['split'] = 'test'
        with self.assertRaisesRegex(ValueError, 'development splits'):
            validate_development_index(registry, [second])

    def test_coordinate_uncertainty_cannot_be_masked_in(self):
        _, row, registry = self.fixture()
        row['targets']['states'][0] = 'uncertain'
        with self.assertRaisesRegex(ValueError, 'confirmed visible'):
            validate_development_index(registry, [row])

    def test_roundtrip_gaussian_decode_and_masked_gradient(self):
        doc, row, _ = self.fixture()
        _, transform = letterbox(np.zeros((1080,1920,3), np.uint8), 384)
        xy = np.array(row['targets']['xy'], np.float32)
        heat = gaussian_targets(to_canvas(xy, transform), [True,True,True,False], 384, 192)
        prediction, _ = decode(torch.from_numpy(heat), transform)
        # Output lattice is 10 native px per cell; allow half-cell diagonal error.
        self.assertLessEqual(np.max(np.linalg.norm(prediction[:3]-xy[:3], axis=1)), 7.1)
        batch = dict(heatmaps=torch.tensor(heat)[None], coordinate_mask=torch.tensor([[1,1,1,0]]),
                     visibility_target=torch.tensor([[1.,1.,1.,0.]]), visibility_mask=torch.tensor([[1,1,1,0]]))
        logits = torch.zeros(1,4,192,192,requires_grad=True)
        visibility = torch.zeros(1,4,requires_grad=True)
        a,b = masked_losses(logits,visibility,batch)
        (a+.1*b).backward()  # synthetic loss check, no model or optimizer
        self.assertEqual(float(logits.grad[0,3].abs().sum()), 0.)
        self.assertEqual(float(visibility.grad[0,3]), 0.)
        metrics = image_metrics(xy,row)
        self.assertTrue(metrics['all_four_success_5pct'])
        xy[[0,1]] = xy[[1,0]]
        self.assertFalse(image_metrics(xy,row)['all_four_success_5pct'])

    def test_summary_counts_complete_not_only_partial(self):
        _, row, _ = self.fixture()
        row['targets']['coordinate_mask'][3] = False
        counts = summary([row])['train']
        self.assertEqual(counts['coordinate_targets'], 3)
        self.assertEqual(counts['complete_four_images'], 0)

    def test_bundle_tampering_rejected_before_loading_images(self):
        with TemporaryDirectory(prefix='courtvision_phase4_') as folder:
            p = Path(folder)
            write_json(p/'config.json', dict(size=384))
            write_json(p/'lock.json', dict(bundle={'config.json':digest(p/'config.json')}))
            write_json(p/'config.json', dict(size=192))
            with self.assertRaisesRegex(ValueError, 'Prepared bundle changed'):
                check_bundle(p)

    def test_blocked_readiness_never_calls_training(self):
        _, row, registry = self.fixture()
        with patch('courtvision.court_registration_v2.phase4.check_bundle', return_value=(registry,[row],{})), \
             patch('courtvision.court_registration_v2.phase4.train') as fit:
            with self.assertRaisesRegex(ValueError, 'NOT STARTED'):
                run_training('fixture_only', 'outputs/unused')
            fit.assert_not_called()


if __name__ == '__main__':
    unittest.main()
