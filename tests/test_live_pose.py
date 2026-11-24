"""Selected-person preview: explicit selection, current-frame evidence and fail-closed tracking."""
import unittest
from types import SimpleNamespace
from app.live.pose import SelectedPersonPreview
from test_dashboard_live import DashboardLiveTests

BOX=[10,10,60,110]
def people(*boxes):return [['player',*b] for b in boxes]
def points():return [[20+i,30+i,.9] for i in range(17)]

class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.calls=0
        def predict(image):self.calls+=1;return [{'box':BOX,'keypoints':points()}]
        self.preview=SelectedPersonPreview(SimpleNamespace(predict=predict),True)
    def select(self):
        view=self.preview.update(None,0,people(BOX));self.preview.select(view['frame_id'],1)
    def test_no_automatic_selection_or_pose_inference(self):
        self.preview.update(None,0,people(BOX))
        self.assertEqual(self.calls,0);self.assertIsNone(self.preview.selected)
    def test_selection_draws_only_current_frame_then_missing_track_clears(self):
        self.select();v=self.preview.update(None,.1,people(BOX));self.assertEqual(len(v['keypoints']),17)
        v=self.preview.update(None,.2,[]);self.assertEqual(v['keypoints'],[]);self.assertIsNone(v['selected_box'])
        self.preview.update(None,.3,people(BOX));self.assertIsNone(self.preview.selected)
    def test_duplicate_box_around_one_skeleton_keeps_the_selection(self):
        # The demo11 cause: a second, nested player box around the same person. One skeleton explains both, so they are one person.
        self.select();v=self.preview.update(None,.1,people(BOX,[15,40,65,110]))
        self.assertIsNotNone(v['selected_box']);self.assertEqual(len(v['keypoints']),17);self.assertEqual(v['merged_duplicates'],1)
    def test_two_skeletons_overlapping_clear_the_skeleton_and_say_identity_is_unclear(self):
        other=[[45+i,35+i,.9] for i in range(17)]                       # a second person, half a body to the side
        self.select()
        self.preview.detector.predict=lambda _:[{'box':BOX,'keypoints':points()},{'box':[40,10,90,110],'keypoints':other}]
        v=self.preview.update(None,.1,people(BOX,[40,10,90,110]))
        self.assertIsNone(v['selected_box']);self.assertEqual(v['keypoints'],[]);self.assertEqual(v['status'],SelectedPersonPreview.UNCLEAR)
    def test_gap_requires_reselection(self):
        self.select();v=self.preview.update(None,.1,people(BOX));v=self.preview.update(None,1,people(BOX))
        self.assertIsNone(v['selected_box']);self.assertEqual(v['status'],SelectedPersonPreview.GAP)
    def test_stale_frame_and_ambiguous_selection_rejected(self):
        self.preview.update(None,0,people(BOX))
        with self.assertRaises(ValueError):self.preview.select(0,1)
        other=[[45+i,35+i,.9] for i in range(17)]
        self.preview.detector.predict=lambda _:[{'box':BOX,'keypoints':points()},{'box':[40,10,90,110],'keypoints':other}]
        self.preview.update(None,.1,people(BOX,[40,10,90,110]))
        with self.assertRaises(ValueError):self.preview.select(2,1)                 # two people overlap
    def test_a_duplicate_pair_around_one_person_can_be_picked(self):
        v=self.preview.update(None,0,people(BOX,[15,40,65,110]));view=self.preview.select(v['frame_id'],2)
        self.assertEqual(view['selected_box'],[10.0,10.0,60.0,110.0])                   # the one skeleton's own box
    def test_a_pick_without_a_body_pose_is_refused(self):
        self.preview.detector.predict=lambda _:[]
        v=self.preview.update(None,0,people(BOX))
        with self.assertRaises(ValueError):self.preview.select(v['frame_id'],1)
    def test_bad_joints_and_other_person_pose_not_drawn(self):
        self.select();p=points();p[0]=[20,30,.1];p[1]=[float('nan'),30,.9]
        self.preview.detector.predict=lambda _: [{'box':BOX,'keypoints':p}]
        v=self.preview.update(None,.1,people(BOX));self.assertIsNone(v['keypoints'][0]);self.assertIsNone(v['keypoints'][1])
        self.preview.detector.predict=lambda _: [{'box':[200,20,250,120],'keypoints':points()}]
        self.assertEqual(self.preview.update(None,.2,people(BOX))['keypoints'],[])
    def test_failure_is_local_and_final_view_has_no_stale_skeleton(self):
        self.select()
        def fail(_):raise RuntimeError('device error')
        self.preview.detector.predict=fail
        v=self.preview.update(None,.1,people(BOX));self.assertFalse(v['available']);self.assertEqual(v['keypoints'],[])
        self.assertEqual(self.preview.snapshot(closed=True)['people'],[])

class PoseApiTests(DashboardLiveTests):
    # Reuse the engine fixtures, with only additional pose-specific tests collected below.
    def test_pose_api_opt_in_selection_clear_and_new_session(self):
        self.service.pose_loader=lambda device:SimpleNamespace(predict=lambda image:[{'box':BOX,'keypoints':points()}])
        self.models.detector.predict=lambda image:[SimpleNamespace(label='player',xyxy=BOX,conf=.9)]
        response=self.start_request(headers={'X-Pose':'on'});self.assertEqual(response.status_code,200)
        token=response.json()['token'];v=self.frame(token).json()
        self.assertTrue(v['pose']['available']);self.assertIsNone(v['pose']['selected_box'])
        h={'X-Session':token,'X-Pose-Frame':str(v['pose']['frame_id']),'X-Person':'1'}
        self.assertEqual(self.client.post('/api/live/shooter',headers=h).status_code,200)
        v=self.frame(token,.1).json();self.assertTrue(v['pose']['keypoints'])
        self.assertEqual(self.client.post('/api/live/shooter',headers=h).status_code,409)
        h['X-Pose-Frame']=str(v['pose']['frame_id']);h['X-Person']='clear'
        self.assertIsNone(self.client.post('/api/live/shooter',headers=h).json()['selected_box'])
        final=self.stop(token).json();self.assertEqual(final['pose']['keypoints'],[])
        self.assertEqual(self.client.post('/api/live/shooter',headers=h).status_code,409)
        new=self.start();self.assertFalse(self.frame(new).json()['pose']['enabled'])
    def test_missing_pose_weights_keeps_shooting_available(self):
        def fail(device):raise ValueError('missing pose weights')
        self.service.pose_loader=fail
        response=self.start_request(headers={'X-Pose':'on'})
        self.assertEqual(response.status_code,200);self.assertFalse(response.json()['pose']['available'])
        token=response.json()['token'];self.assertEqual(self.frame(token).status_code,200)
        self.assertTrue(self.stop(token).json()['closed'])

# Avoid rerunning inherited tests already exercised by test_dashboard_live.py.
for name in list(DashboardLiveTests.__dict__):
    if name.startswith('test_'):setattr(PoseApiTests,name,None)
# Keep imported fixture class out of unittest discovery in this module.
del DashboardLiveTests
if __name__=='__main__':unittest.main()
