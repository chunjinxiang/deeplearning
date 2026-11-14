"""Pre-release position estimates must remain causal, scoped and conservative."""
from copy import deepcopy
import unittest
from integration.pre_release_location import stable_pre_release, ROOT, read


def example():
    record=dict(source_sha256='source',court=dict(xy=None),
        shooter=dict(release_frame=100,track_id='track'),pose=dict(status='scored_provisional_profile'))
    frames={}; boxes={}
    for f in range(80,102):
        person=dict(xyxy=[100,100,200,300],footpoint=[150,300],confidence=.9,
            association=dict(id='track',reliable=True),court_xy=[.5,.7],mapping_status='mapped',
            position_estimate=dict(status='estimated',court_xy=[.5,.7],reasons=[]))
        frames[f]=dict(frame_index=f,source_sha256='source',session_id='session',run_id='run',
            calibration_id='calibration',registration=dict(valid=True),players=[person])
        boxes[f]=[100,100,200,300]
    frames[100]['players'][0]['position_estimate']=dict(status='suppressed',court_xy=None,
        reasons=['abrupt_footpoint_change','possible_airborne_or_box_change'])
    return record,frames,boxes


class PreReleaseTests(unittest.TestCase):
    def test_selects_observed_earlier_position_without_mutation(self):
        record,frames,boxes=example(); original=deepcopy((record,frames,boxes))
        result=stable_pre_release(record,frames,boxes,80,30)
        self.assertEqual(result['status'],'recovered')
        self.assertLess(result['position_frame'],100)
        self.assertLessEqual(result['seconds_before_release'],.5)
        self.assertEqual(result['xy'],frames[result['position_frame']]['players'][0]['position_estimate']['court_xy'])
        self.assertFalse(result['release_observation_replaced'])
        self.assertEqual((record,frames,boxes),original)

    def test_existing_location_is_never_replaced(self):
        record,frames,boxes=example(); record['court']['xy']=[.2,.4]
        self.assertEqual(stable_pre_release(record,frames,boxes,80,30)['status'],'unchanged')

    def test_cannot_cross_missing_frame_or_registration_failure(self):
        for change in ['missing','registration','run','id','pose']:
            with self.subTest(change=change):
                record,frames,boxes=example()
                if change=='missing':del frames[98]
                if change=='registration':frames[98]['registration']['valid']=False
                if change=='run':frames[98]['run_id']='another-run'
                if change=='id':frames[98]['players'][0]['association']['id']='other-player'
                if change=='pose':boxes[98]=[500,500,600,700]
                self.assertEqual(stable_pre_release(record,frames,boxes,80,30)['status'],'withheld')

    def test_ambiguous_rival_rejected(self):
        record,frames,boxes=example()
        rival=deepcopy(frames[98]['players'][0]); rival['association']['id']='rival'
        frames[98]['players'].append(rival)
        self.assertEqual(stable_pre_release(record,frames,boxes,80,30)['status'],'withheld')

    def test_stale_or_future_landing_is_not_used(self):
        record,frames,boxes=example()
        for f in range(85,100):
            frames[f]['players'][0]['position_estimate'].update(status='suppressed',court_xy=None)
        # Frame 101 is a perfect position, but occurs after release.
        self.assertEqual(stable_pre_release(record,frames,boxes,80,30)['status'],'withheld')

    def test_moving_position_is_not_stable(self):
        record,frames,boxes=example()
        for f in range(80,100):
            frames[f]['players'][0]['footpoint']=[150+20*(f%2),300]
        self.assertEqual(stable_pre_release(record,frames,boxes,80,30)['status'],'withheld')

    def test_no_previous_attempt_or_unreliable_pose(self):
        record,frames,boxes=example()
        self.assertEqual(stable_pre_release(record,frames,boxes,98,30)['status'],'withheld')
        record['pose']['status']='unavailable'
        self.assertEqual(stable_pre_release(record,frames,boxes,80,30)['status'],'withheld')

    def test_rejects_wrong_source_and_unsupported_court(self):
        record,frames,boxes=example(); record['source_sha256']='another-video'
        with self.assertRaises(AssertionError):stable_pre_release(record,frames,boxes,80,30)
        record,frames,boxes=example()
        frames[100]['players'][0]['position_estimate'].update(status='unavailable',reasons=['outside_local_support'])
        self.assertEqual(stable_pre_release(record,frames,boxes,80,30)['reason'],'not_a_release_contact_suppression')

    def test_saved_milestone_preserves_all_other_results(self):
        old=read(ROOT/'integration/results/combined_recorded_v3.json')
        new=read(ROOT/'integration/results/combined_recorded_v4.json')
        changes=[]
        for before,after in zip(old['records'],new['records']):
            for key in ['shooting','pose','shooter']:self.assertEqual(before[key],after[key])
            if before['court']!=after['court']:changes.append(after['shot_id'])
            if before['court']['xy'] is not None:self.assertEqual(before['court'],after['court'])
        self.assertEqual(changes,['all_frames_044'])
        self.assertEqual(new['records'][43]['court']['position_frame'],9697)
        self.assertEqual(new['summary']['court_locations_available'],28)


if __name__=='__main__':unittest.main()
