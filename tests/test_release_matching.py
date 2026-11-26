"""Integration: conservative release matching between pose boxes and court observations."""
from types import SimpleNamespace
import unittest
from integration.release_matching import match_box,match_release
from integration.bridge import join_recorded
from courtvision.backend.shots import ShotContext


def person(pid='court:T1',box=None,reliable=True,suppressed=False):
    return dict(xyxy=box or [10,10,50,100],confidence=.9,court_xy=[.4,.5],mapping_status='mapped',
        association=dict(id=pid,reliable=reliable,label='Player 1'),uncertainty={},
        position_estimate=dict(status='suppressed' if suppressed else 'estimated',
            court_xy=None if suppressed else [.4,.5],reasons=['floor_contact_uncertain'] if suppressed else []))


class ReleaseMatchingTests(unittest.TestCase):
    def setUp(self):
        self.sha='a'*64
        self.rows={f:dict(frame_index=f,registration=dict(valid=True),players=[person()]) for f in range(4,7)}
        self.ctx=ShotContext(SimpleNamespace(sha256=self.sha,fps=30),0,100,lambda f:self.rows[f],session_id='s',run_id='r')
        self.pose=dict(shot_id='s1',source_sha256=self.sha,status='ready',release_frame=6,release_timestamp=.2)
        self.boxes={f:[10,10,50,100] for f in range(4,7)}

    def test_unique_release_and_adjacent_match(self):
        r=match_release(self.pose,self.ctx,self.boxes)
        self.assertEqual(r['shooter_track_id'],'court:T1');self.assertEqual(r['mapping_status'],'mapped')

    def test_other_person_and_ambiguous_overlap_withheld(self):
        self.assertEqual(match_box([500,100,550,200],[person()])['reason'],'box_overlap_too_low')
        self.assertEqual(match_box(self.boxes[6],[person(),person('rival',reliable=False)])['reason'],'competing_player_boxes')

    def test_native_coordinates_must_not_be_preview_coordinates(self):
        self.assertEqual(match_box([x*3 for x in self.boxes[6]],[person()])['status'],'unassociated')

    def test_no_stale_nearest_frame_fallback(self):
        del self.boxes[6]
        self.assertIsNone(match_release(self.pose,self.ctx,self.boxes)['shooter_track_id'])

    def test_no_tentative_or_single_frame_identity(self):
        self.rows[6]['players'][0]['association']['reliable']=False
        self.assertIsNone(match_release(self.pose,self.ctx,self.boxes)['shooter_track_id'])
        self.rows[6]['players'][0]['association']['reliable']=True
        self.assertIsNone(match_release(self.pose,self.ctx,{6:self.boxes[6]})['shooter_track_id'])

    def test_switching_tracks_does_not_confirm_identity(self):
        for f in [4,5]:self.rows[f]['players'][0]['association']['id']='other'
        self.assertIsNone(match_release(self.pose,self.ctx,self.boxes)['shooter_track_id'])

    def test_unconfirmed_pose_and_wrong_source(self):
        self.pose['status']='unavailable'
        self.assertIsNone(match_release(self.pose,self.ctx,self.boxes)['shooter_track_id'])
        self.pose['source_sha256']='b'*64
        with self.assertRaises(ValueError):match_release(self.pose,self.ctx,self.boxes)

    def test_suppressed_contact_keeps_identity_but_never_plots_raw_location(self):
        self.rows[6]['players'][0]=person(suppressed=True)
        match=match_release(self.pose,self.ctx,self.boxes)
        self.assertEqual(match['shooter_track_id'],'court:T1');self.assertEqual(match['mapping_status'],'unavailable')
        events=[dict(prediction_id='s1',predicted='made',start_tick=0,end_tick=10,emitted_tick=10)]
        result=join_recorded(events,self.ctx,self.sha,dict(source_sha256=self.sha,events=[self.pose]),release_associations={'s1':match})
        self.assertEqual(result['events'][0]['outcome'],'made')
        self.assertIsNone(result['events'][0]['release_court_xy'])


class ReviewedIdentityTests(unittest.TestCase):
    def setUp(self):
        ReleaseMatchingTests.setUp(self)
        self.pose.update(status='unavailable',reason='ambiguous pose selection')
        self.review=dict(confirmed=True,review_id='review1',shot_id='s1',source_sha256=self.sha,
                         confirmed_player='navy',selected_pose_track='primary',reviewer='Justin')

    def test_review_resolves_identity_without_promoting_form_score(self):
        from copy import deepcopy
        from integration.review_shooter import reviewed_association
        before=deepcopy(self.pose)
        assisted,match=reviewed_association(self.review,self.pose,self.ctx,self.boxes,6)
        self.assertEqual(self.pose,before)
        self.assertEqual(assisted['status'],'unavailable')
        self.assertNotIn('card',assisted)
        self.assertEqual(match['identity_basis'],'user_confirmed')
        self.assertEqual(match['shooter_track_id'],'court:T1')

    def test_confirmation_does_not_override_contact_suppression_or_outcome(self):
        from integration.review_shooter import reviewed_association
        self.rows[6]['players'][0]=person(suppressed=True)
        assisted,match=reviewed_association(self.review,self.pose,self.ctx,self.boxes,6)
        event=dict(prediction_id='s1',predicted='made',start_tick=0,end_tick=10,emitted_tick=10)
        result=join_recorded([event],self.ctx,self.sha,dict(source_sha256=self.sha,events=[assisted]),
                             release_associations={'s1':match})
        self.assertEqual(result['events'][0]['shooter_track_id'],'court:T1')
        self.assertIsNone(result['events'][0]['release_court_xy'])
        self.assertEqual(result['events'][0]['outcome'],'made')
        self.assertEqual(result['pose_by_shot']['s1']['status'],'unavailable')

    def test_wrong_or_unconfirmed_review_rejected(self):
        from integration.review_shooter import reviewed_association
        for changes in [dict(confirmed=False),dict(shot_id='other'),dict(source_sha256='b'*64),
                        dict(selected_pose_track='unverified_other')]:
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                reviewed_association(dict(self.review,**changes),self.pose,self.ctx,self.boxes,6)
        with self.assertRaises(ValueError):
            reviewed_association(self.review,self.pose,self.ctx,self.boxes,7)


if __name__=='__main__':unittest.main()
