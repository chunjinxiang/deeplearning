"""Visual reviews must not become automatic results or bypass mapping checks."""
from copy import deepcopy
import unittest
from integration.batch_location_review import reviewed_position, ROOT, read


def example():
    record=dict(shot_id='shot',source_sha256='source',court=dict(xy=None))
    review=dict(shot_id='shot',source_sha256='source',selected_pose_track='primary',
                identity_basis='assistant_visual_review',player='red',release_frame=100,
                position_frame=96,position_review='visually_grounded_estimate',
                position_reviewer='assistant_visual_review')
    frames={};boxes={}
    for f in range(90,102):
        person=dict(xyxy=[100,100,200,300],confidence=.9,
                    association=dict(id='track',reliable=True),mapping_status='mapped',
                    position_estimate=dict(status='estimated',court_xy=[.5,.7]))
        frames[f]=dict(frame_index=f,source_sha256='source',session_id='session',run_id='run',
                       calibration_id='cal',registration=dict(valid=True),players=[person])
        boxes[f]=[100,100,200,300]
    return record,review,frames,boxes,30,90


class BatchReviewTests(unittest.TestCase):
    def test_copy_observed_earlier_estimate_with_explicit_assistance(self):
        args=example();before=deepcopy(args)
        result=reviewed_position(*args)
        self.assertEqual(result['status'],'recovered')
        self.assertEqual(result['xy'],[.5,.7])
        self.assertFalse(result['automatic_recovery'])
        self.assertFalse(result['measured_floor_contact'])
        self.assertEqual(args,before)

    def test_existing_position_unchanged(self):
        args=example();args[0]['court']['xy']=[.2,.4]
        self.assertEqual(reviewed_position(*args)['status'],'unchanged')

    def test_wrong_source_or_shot_rejected(self):
        for k in ['shot_id','source_sha256']:
            args=example();args[1][k]='wrong'
            with self.assertRaises(ValueError):reviewed_position(*args)

    def test_review_does_not_overrule_suppression_or_support(self):
        for change in ['suppressed','outside']:
            args=example();p=args[2][96]['players'][0]
            if change=='suppressed':p['position_estimate']['status']='suppressed'
            else:p['mapping_status']='rejected'
            self.assertEqual(reviewed_position(*args)['status'],'withheld')

    def test_review_does_not_bridge_id_or_calibration_changes(self):
        for change in ['id','run','missing','registration','ambiguous']:
            args=example()
            if change=='id':args[2][97]['players'][0]['association']['id']='another'
            if change=='run':args[2][97]['run_id']='another'
            if change=='missing':del args[2][97]
            if change=='registration':args[2][97]['registration']['valid']=False
            if change=='ambiguous':args[2][97]['players'].append(deepcopy(args[2][97]['players'][0]))
            self.assertEqual(reviewed_position(*args)['status'],'withheld')

    def test_release_must_still_have_reliable_adjacent_match(self):
        args=example()
        for f in [98,99]:args[2][f]['players'][0]['association']['reliable']=False
        self.assertEqual(reviewed_position(*args)['status'],'withheld')

    def test_no_future_stale_or_pre_attempt_position(self):
        for position in [101,80,89]:
            args=example();args[1]['position_frame']=position
            self.assertEqual(reviewed_position(*args)['status'],'withheld')

    def test_identity_only_confirmation_does_not_create_location(self):
        args=example();args[1]['position_frame']=None
        result=reviewed_position(*args)
        self.assertEqual(result['status'],'withheld')
        self.assertEqual(result['association']['shooter_track_id'],'track')
        args=example();args[1]['position_review']='not_selected'
        self.assertEqual(reviewed_position(*args)['status'],'withheld')

    def test_batch_covers_all_15_and_preserves_all_prior_results(self):
        before=read(ROOT/'integration/results/combined_recorded_v5.json')
        after=read(ROOT/'integration/results/combined_recorded_v6.json')
        review=read(ROOT/'integration/reviews/unmapped_batch_v1.json')
        expected={r['shot_id'] for r in before['records'] if r['court']['xy'] is None}
        self.assertEqual({r['shot_id'] for r in review['entries']},expected)
        self.assertEqual(len(expected),15)
        for a,b in zip(before['records'],after['records']):
            self.assertEqual(a['shooting'],b['shooting']);self.assertEqual(a['pose'],b['pose'])
            if a['court']['xy'] is not None:self.assertEqual(a,b)
        self.assertEqual(after['summary']['court_locations_available'],39)
        self.assertEqual(after['summary']['shooters_matched'],43)
        self.assertEqual(after['coverage_breakdown']['automatic_locations_added'],0)
        self.assertEqual([i+1 for i,r in enumerate(after['records']) if r['court']['xy'] is None],[3,24,28,36,40])
        for n in [28,40]:self.assertEqual(after['records'][n-1]['shooter']['identity_basis'],'user_confirmed')


if __name__=='__main__':unittest.main()
