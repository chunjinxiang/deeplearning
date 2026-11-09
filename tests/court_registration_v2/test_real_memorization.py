"""Real-Court-A diagnostic selection/identity checks; no training or source edits."""
from copy import deepcopy
import unittest
from unittest.mock import patch
import numpy as np

from tools.court_registration_v2.run_court_a_memorization import checked_court_a,ORDER,identity_diagnostics


class RealMemorizationTests(unittest.TestCase):
    def fixture(self):
        rows=[dict(image_id=k,image_sha256='image_'+str(i),annotation_sha256='ann_'+str(i)) for i,k in enumerate(ORDER)]
        audit=dict(court_group='local_court_recordings_unverified')
        registry=dict(groups=[dict(court_group_id=audit['court_group'],usage_evidence='fixture_only')])
        evidence=dict(usage_status='cleared',review_status='reviewed',court_group_id=audit['court_group'],
                      user_authorization='User requested this diagnostic',reviewed_images=deepcopy(rows))
        return rows,audit,registry,evidence

    def test_evidence_and_fixed_one_two_five_order(self):
        rows,audit,registry,evidence=self.fixture()
        with patch('tools.court_registration_v2.run_court_a_memorization.eligible_court_a',return_value=(rows[::-1],audit)), \
             patch('tools.court_registration_v2.run_court_a_memorization.read_json',return_value=evidence):
            selected,_,_=checked_court_a(registry)
        self.assertEqual([r['image_id'] for r in selected],ORDER)
        self.assertEqual([r['image_id'] for r in selected[:2]],ORDER[:2])

    def test_changed_annotation_requires_new_evidence_review(self):
        rows,audit,registry,evidence=self.fixture();rows[0]['annotation_sha256']='changed'
        with patch('tools.court_registration_v2.run_court_a_memorization.eligible_court_a',return_value=(rows,audit)), \
             patch('tools.court_registration_v2.run_court_a_memorization.read_json',return_value=evidence):
            with self.assertRaisesRegex(ValueError,'differs from reviewed provenance'):checked_court_a(registry)

    def test_missing_permission_or_extra_image_cannot_enter(self):
        rows,audit,registry,evidence=self.fixture();evidence['user_authorization']=''
        with patch('tools.court_registration_v2.run_court_a_memorization.eligible_court_a',return_value=(rows,audit)), \
             patch('tools.court_registration_v2.run_court_a_memorization.read_json',return_value=evidence):
            with self.assertRaisesRegex(ValueError,'authorization evidence'):checked_court_a(registry)
        with patch('tools.court_registration_v2.run_court_a_memorization.eligible_court_a',return_value=(rows+[rows[0]],audit)):
            with self.assertRaisesRegex(ValueError,'exactly the five'):checked_court_a(registry)

    def test_swaps_reported_without_relabeling_predictions(self):
        gt=[[10,10],[80,10],[10,80],[80,80]]
        rows=[dict(image_id='synthetic_unit',targets=dict(xy=gt))]
        pred=np.asarray(gt)[[1,0,2,3]].tolist()
        result=dict(per_image=[dict(predictions=pred)])
        original=deepcopy(result)
        checks=identity_diagnostics(result,rows)
        self.assertFalse(checks[0]['semantic_assignment_identity'])
        self.assertEqual(checks[0]['best_assignment'],[1,0,2,3])
        self.assertEqual(result,original)


if __name__=='__main__':unittest.main()
