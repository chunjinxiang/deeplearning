"""Association must follow historical selection and preserve abstention boundaries."""
import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from app.live.form import ReferenceStore,LiveFormFeedback,sequence_for_event
from app.live.service import LiveError
from test_dashboard_live import DashboardLiveTests

def fixture():
    p=np.ones((17,3));p[:,:2]=[60,40];p[:,2]=.9
    p[[5,6],:2]=[[40,40],[60,40]];p[[11,12],:2]=[[40,100],[60,100]]
    p[9,:2]=[50,15];p[7,:2]=[50,30];p[10,2]=.1
    rows=[dict(time=i/30,selection=1,raw=p.copy()) for i in range(100)]
    event=dict(id=7,start_seconds=1.,end_seconds=3.)
    positions=[[44,50,15],[45,50,15],[46,50,15]]
    return rows,event,positions

class AssociationTests(unittest.TestCase):
    def setUp(self):
        self.rows,self.event,self.positions=fixture()
        self.patch=patch('courtvision.pose.release.own_shot_release',return_value=SimpleNamespace(found=True,time=1.5,reason=''))
        self.patch.start();self.addCleanup(self.patch.stop)
    def run_match(self):return sequence_for_event(self.rows,self.event,self.positions,'left')
    def test_left_hand_is_checked_after_right_hand_normalisation(self):
        result=self.run_match();self.assertIsNotNone(result['window']);self.assertEqual(result['selection_id'],1)
    def test_microsecond_timestamp_rounding_does_not_discard_complete_window(self):
        for row in self.rows:row['time']=round(row['time'],6)
        self.rows=[r for r in self.rows if r['time']!=.633333]
        self.positions=[[49,50,15],[50,50,15],[51,50,15]]
        with patch('courtvision.pose.release.own_shot_release',return_value=SimpleNamespace(found=True,time=1.666667,reason='')):
            self.assertIsNotNone(self.run_match()['window'])
    def test_later_selected_person_does_not_take_earlier_shot(self):
        for row in self.rows:
            if row['time']>2.5:row['selection']=2
        self.assertEqual(self.run_match()['selection_id'],1)
    def test_one_ball_detection_cannot_be_counted_twice(self):
        self.positions=self.positions[:1];self.assertEqual(self.run_match()['status'],'unmatched')
    def test_unselected_and_distant_ball_do_not_get_scores(self):
        self.positions=[[44,900,900],[45,900,900]]
        self.assertIsNone(self.run_match()['window'])
        for row in self.rows:row['selection']=None
        self.assertEqual(self.run_match()['status'],'unmatched')
    def test_selection_change_missing_pose_and_sparse_action_withhold_feedback(self):
        self.rows[30]['selection']=2;self.assertIsNone(self.run_match()['window'])
        self.rows[30]['selection']=1;self.rows[30]['raw']=None;self.assertIsNone(self.run_match()['window'])
        self.rows,_,_=fixture();self.rows=[r for r in self.rows if not .6<r['time']<1.0]
        self.assertIsNone(self.run_match()['window'])
    def test_stop_cannot_invent_missing_ending(self):
        self.rows=[r for r in self.rows if r['time']<1.7];self.assertIsNone(self.run_match()['window'])
    def test_authoritative_replacement_removes_old_pose_row(self):
        f=LiveFormFeedback(True);f.history.extend(self.rows)
        v=f.snapshot([self.event],[dict(event_id=7,positions=self.positions)])
        self.assertEqual(len(v['events']),1);self.assertEqual(f.snapshot([])['events'],[])

class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.store=ReferenceStore(self.tmp.name);self.refs=np.ones((10,48,17,3))
    def test_saved_profile_is_immutable_and_sample_cannot_be_used_on_camera(self):
        info=self.store.save('Navy','left',self.refs,{},sample_only=True,key='sample')
        self.assertEqual(self.store.load('sample','sample')[0]['count'],10)
        with self.assertRaises(ValueError):self.store.load('sample','camera')
        with self.assertRaises(ValueError):self.store.save('Navy','left',self.refs,{},key='sample')
        with self.assertRaises(ValueError):self.store.path('../outside')
        self.store.path('sample').with_suffix('.npz').write_bytes(b'changed')
        with self.assertRaises(ValueError):self.store.load('sample','sample')
    def test_invalid_reference_shape_count_or_values_rejected(self):
        for refs in [self.refs[:4],np.zeros((5,4,17,3)),self.refs*np.nan]:
            with self.assertRaises(ValueError):self.store.save('Player','right',refs,{})
    def test_reviewed_profile_saves_once_without_fitting_weights(self):
        runtime=SimpleNamespace(build=lambda refs:object())
        f=LiveFormFeedback(True,'Player','right',runtime=runtime)
        for i,w in enumerate(self.refs):
            f.current.append(dict(event_id=i,start_seconds=i*4,release_seconds=i*4+1,eligible_reference=True))
            f.windows[(i,i*4,i*4+3)]=w
        info=f.save_profile(self.store,list(range(10)));self.assertEqual(info['count'],10)
        with self.assertRaises(ValueError):f.save_profile(self.store,list(range(10)))
    def test_overlapping_reference_actions_rejected(self):
        f=LiveFormFeedback(True,runtime=SimpleNamespace(build=lambda refs:object()))
        for i,w in enumerate(self.refs):
            f.current.append(dict(event_id=i,start_seconds=i,release_seconds=1,eligible_reference=True));f.windows[(i,i,i+3)]=w
        with self.assertRaises(ValueError):f.save_profile(self.store,list(range(10)))

class FormApiTests(DashboardLiveTests):
    def test_feedback_load_failure_refuses_enrolment_but_allows_shooting_only(self):
        self.service.form_loader=lambda _: (_ for _ in ()).throw(ValueError('missing frozen asset'))
        self.service.pose_loader=lambda _:SimpleNamespace(predict=lambda image:[])
        response=self.start_request(headers={'X-Model':'cnn'},json={'enabled':True,'name':'Player','hand':'left'})
        self.assertEqual(response.status_code,503)
        self.assertIn('could not start',response.text)
        self.assertTrue(self.service.closed)
        response=self.start_request(headers={'X-Model':'cnn'},json={'enabled':False})
        self.assertEqual(response.status_code,200);token=response.json()['token']
        self.assertEqual(self.frame(token).status_code,200)
        self.assertEqual(self.client.post('/api/live/profile',headers={'X-Session':token},json=[1,2,3,4,5]).status_code,409)
        final=self.stop(token);self.assertEqual(final.status_code,200);self.assertEqual(final.json()['pending'],0)
        self.assertEqual(self.stop(token).json(),final.json())
    def test_failed_form_start_preserves_existing_shooting_session(self):
        started=self.start_request(headers={'X-Model':'cnn'},json={'enabled':False}).json()
        token=started['token'];self.assertEqual(self.frame(token).status_code,200)
        previous=self.service.session
        self.service.form_loader=lambda _: (_ for _ in ()).throw(ModuleNotFoundError('imageio_ffmpeg'))
        response=self.start_request(headers={'X-Model':'cnn'},json={'enabled':True})
        self.assertEqual(response.status_code,503)
        self.assertIs(self.service.session,previous)
        self.assertEqual(self.service.token,token)
        self.assertFalse(self.service.closed)
        self.assertEqual(self.frame(token).status_code,200)
    def test_bad_feedback_settings_and_profile_source_are_rejected(self):
        self.assertEqual(self.start_request(json={'enabled':'true'}).status_code,400)
        self.assertEqual(self.start_request(json={'enabled':True,'hand':'unknown'}).status_code,400)
        self.assertEqual(self.start_request(content=b'{bad').status_code,400)
        self.assertEqual(self.start_request(content=b'x'*4100).status_code,413)

# Inherited shooting tests are collected in their own module.
for name in list(DashboardLiveTests.__dict__):
    if name.startswith('test_'):setattr(FormApiTests,name,None)
del DashboardLiveTests
if __name__=='__main__':unittest.main()
