"""A valid release may locate a shot without inventing a form score."""
from copy import deepcopy
import unittest

from integration.location_without_form import location_from_release, ROOT, read


def example():
    record=dict(shot_id='shot', source_sha256='source', court=dict(xy=None),
                shooter=dict(release_frame=100))
    pose=dict(shot_id='shot', source_sha256='source', status='unavailable',
              reason='27% of window frames incomplete', player='red',
              identity_basis='annotation_assisted', release_frame=100,
              shooter_box=[100,100,200,300])
    quality=dict(status='ok', ambiguous=False)
    frames={}; boxes={}
    for f in [98,99,100]:
        person=dict(xyxy=[100,100,200,300],confidence=.9,
                    association=dict(id='track',reliable=True),mapping_status='mapped',
                    position_estimate=dict(status='estimated',court_xy=[.5,.7]))
        frames[f]=dict(frame_index=f,source_sha256='source',session_id='session',
                       run_id='run',calibration_id='cal',registration=dict(valid=True),players=[person])
        boxes[f]=[100,100,200,300]
    return record,pose,quality,boxes,frames,30


class LocationWithoutFormTests(unittest.TestCase):
    def test_valid_release_does_not_promote_pose(self):
        args=example(); original=deepcopy(args)
        result=location_from_release(*args)
        self.assertEqual(result['status'],'recovered')
        self.assertEqual(result['xy'],[.5,.7])
        self.assertEqual(args,original)
        self.assertTrue(result['pose_status_preserved'])

    def test_preserves_existing_location(self):
        args=example();args[0]['court']['xy']=[.2,.4]
        self.assertEqual(location_from_release(*args)['status'],'unchanged')

    def test_other_pose_failures_stay_withheld(self):
        for reason in ['runner-up within 0.15 box heights','reviewed_player_identity_missing','']:
            args=example();args[1]['reason']=reason
            self.assertEqual(location_from_release(*args)['status'],'withheld')

    def test_ambiguous_or_bad_extraction_stays_withheld(self):
        for key,value in [('ambiguous',True),('status','unavailable')]:
            args=example();args[2][key]=value
            self.assertEqual(location_from_release(*args)['status'],'withheld')

    def test_registration_gaps_or_scope_changes_stay_withheld(self):
        for change in ['missing','invalid','scope']:
            args=example();frames=args[4]
            if change=='missing':del frames[99]
            if change=='invalid':frames[99]['registration']['valid']=False
            if change=='scope':frames[99]['run_id']='other'
            self.assertEqual(location_from_release(*args)['status'],'withheld')

    def test_requires_reliable_adjacent_identity_and_unique_box(self):
        for change in ['tentative','different_id','rival']:
            args=example()
            for f in [98,99]:
                p=args[4][f]['players'][0]
                if change=='tentative':p['association']['reliable']=False
                if change=='different_id':p['association']['id']='other'
            if change=='rival':args[4][100]['players'].append(deepcopy(args[4][100]['players'][0]))
            self.assertEqual(location_from_release(*args)['status'],'withheld')

    def test_suppressed_position_not_replaced_with_raw_projection(self):
        args=example();p=args[4][100]['players'][0]
        p['court_xy']=[.5,.7];p['position_estimate']=dict(status='suppressed',court_xy=None)
        self.assertEqual(location_from_release(*args)['status'],'withheld')

    def test_mismatched_source_or_release_fails(self):
        for change in ['pose_source','court_source','release','box']:
            args=example()
            if change=='pose_source':args[1]['source_sha256']='other'
            if change=='court_source':args[4][100]['source_sha256']='other'
            if change=='release':args[0]['shooter']['release_frame']=99
            if change=='box':args[1]['shooter_box']=[0,0,1,1]
            with self.assertRaises(ValueError):location_from_release(*args)

    def test_saved_milestone_preserves_all_prior_locations_and_predictions(self):
        old=read(ROOT/'integration/results/combined_recorded_v4.json')
        new=read(ROOT/'integration/results/combined_recorded_v5.json')
        changed=[]
        for a,b in zip(old['records'],new['records']):
            self.assertEqual(a['shooting'],b['shooting']);self.assertEqual(a['pose'],b['pose'])
            if a!=b:changed.append(a['shot_id'])
            if a['court']['xy'] is not None:self.assertEqual(a,b)
        self.assertEqual(changed,['all_frames_037'])
        self.assertEqual(new['summary']['court_locations_available'],29)
        self.assertEqual(new['summary']['shooters_matched'],34)
        self.assertEqual(new['records'][36]['pose']['status'],'unavailable')


if __name__=='__main__':unittest.main()
