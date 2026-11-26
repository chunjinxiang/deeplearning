"""Recorded integration: one app-facing record per shot, keeping shooting, pose and court availability separate."""
from copy import deepcopy
import unittest
from integration.combine_results import combine


class CombinedResultsTests(unittest.TestCase):
    def setUp(self):
        self.sha='a'*64
        self.shots=[dict(prediction_id='s1',predicted='made',emitted_tick=20),
                    dict(prediction_id='s2',predicted='insufficient track',emitted_tick=30)]
        self.poses=dict(source_sha256=self.sha,events=[dict(shot_id='s1',source_sha256=self.sha,status='unavailable',reason='ambiguous')])
        self.court=dict(source_sha256=self.sha,rows=[dict(shot_id='s1',outcome='made',pose_player='navy',identity_status='associated_estimate',identity_basis='user_confirmed',court_track='segment:T2',release_frame=10,mapping_status='unavailable',court_xy=None,reason='contact_uncertain')])

    def test_missing_components_do_not_erase_or_promote_predictions(self):
        before=deepcopy((self.shots,self.poses,self.court))
        result=combine(self.shots,self.poses,self.court,self.sha,30)
        a,b=result['records']
        self.assertEqual(a['shooting']['outcome'],'made')
        self.assertEqual(a['shooter']['identity_basis'],'user_confirmed')
        self.assertIsNone(a['pose']['consistency_score']);self.assertIsNone(a['court']['xy'])
        self.assertEqual(b['shooting']['outcome'],'unknown')
        self.assertEqual(b['pose']['status'],'not_processed')
        self.assertEqual(result['summary']['attempts'],2)
        self.assertEqual(result['summary']['shooters_matched'],1)
        self.assertEqual((self.shots,self.poses,self.court),before)

    def test_wrong_source_duplicate_or_orphan_refused(self):
        with self.assertRaises(ValueError):combine(self.shots,dict(self.poses,source_sha256='b'*64),self.court,self.sha,30)
        with self.assertRaises(ValueError):combine(self.shots+self.shots,self.poses,self.court,self.sha,30)
        bad=deepcopy(self.court);bad['rows'][0]['shot_id']='unknown'
        with self.assertRaises(ValueError):combine(self.shots,self.poses,bad,self.sha,30)

    def test_outcome_release_and_suppression_cannot_be_overridden(self):
        for change in [dict(outcome='missed'),dict(court_xy=[.2,.3]),dict(mapping_status='mapped')]:
            bad=deepcopy(self.court);bad['rows'][0].update(change)
            with self.subTest(change=change),self.assertRaises(ValueError):combine(self.shots,self.poses,bad,self.sha,30)
        self.poses['events'][0]['release_frame']=9
        with self.assertRaises(ValueError):combine(self.shots,self.poses,self.court,self.sha,30)


if __name__=='__main__':unittest.main()
