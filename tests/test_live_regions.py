import unittest
from types import SimpleNamespace
import numpy as np
from app.live.regions import ShootingRegions
from courtvision.core import Detection
from test_dashboard_live import DashboardLiveTests


def configured():
    r=ShootingRegions(True);r.observe(np.zeros((100,200,3),np.uint8))
    r.configure(dict(frame_id=1,basket=[70,20,110,50],shooting=[10,5,150,95],confirmed=True));return r

class RegionTests(unittest.TestCase):
    def test_off_preserves_exact_input(self):
        d=[Detection('ball',.5,(170,30,180,40))];self.assertIs(ShootingRegions().filter(d),d)
    def test_filters_actual_detections_without_moving_coordinates(self):
        r=configured();ball=Detection('ball',.4,(50,30,60,40));hoop=Detection('hoop',.4,(72,22,108,48))
        distractors=[Detection('ball',.9,(170,30,180,40)),Detection('hoop',.99,(76,23,85,29)),Detection('hoop',.9,(170,20,190,40)),Detection('player',.8,(170,10,195,90))]
        got=r.filter([ball,hoop,*distractors]);self.assertEqual(got,[ball,hoop]);self.assertIs(got[1],hoop)
        self.assertEqual(r.snapshot()['rejected'],dict(ball=1,hoop=2,player=1))
    def test_no_hoop_is_never_synthesised(self):self.assertEqual(configured().filter([]),[])
    def test_inside_false_ball_is_retained_known_limit(self):
        d=Detection('ball',.9,(80,60,90,70));self.assertEqual(configured().filter([d]),[d])
    def test_border_ball_requires_at_least_half_box_inside(self):
        self.assertEqual(configured().filter([Detection('ball',.5,(145,40,160,50))]),[])
    def test_bad_stale_or_unconfirmed_selection_and_locked_regions(self):
        r=ShootingRegions(True);r.observe(np.zeros((100,200,3),np.uint8))
        base=dict(frame_id=1,basket=[70,20,110,50],shooting=[10,5,150,95],confirmed=True)
        for patch in [dict(frame_id=0),dict(frame_id=True),dict(confirmed=False),dict(basket=[0,0,float('nan'),30]),dict(basket=[70,20,70,50]),dict(shooting=[80,30,100,40]),dict(basket=[-1,20,110,50])]:
            with self.assertRaises(ValueError):r.configure({**base,**patch})
            self.assertTrue(r.pending)
        r.configure(base)
        with self.assertRaises(ValueError):r.configure(base)

class RegionApiTests(DashboardLiveTests):
    def test_start_acknowledges_mode_and_profile_before_camera_frames(self):
        for model in ['cnn','gru']:
            for room in [True,False]:
                response=self.client.post('/api/live/start',headers={'X-Model':model},
                    json={'room_recovery':room,'regions_enabled':room})
                self.assertEqual(response.status_code,200,response.text)
                start=response.json();self.assertIs(start['room_recovery'],room)
                expected=('miniature_observation_window_v2' if model=='cnn' else 'miniature_half_time_v1') if room else None
                self.assertEqual(start['room_input_profile'],expected)
                first=self.frame(start['token']).json()
                self.assertEqual(bool(first.get('room_recovery')),room)
                self.stop(start['token'])
        for path in ['/', '/static/live-regions.js']:
            self.assertEqual(self.client.get(path).headers['cache-control'],'no-store')
    def test_setup_never_enters_tracker_or_detector(self):
        calls=[];self.models.detector.predict=lambda im:calls.append(1) or []
        response=self.client.post('/api/live/start',json={'regions_enabled':True});token=response.json()['token']
        for t in [0,1,10]:
            v=self.frame(token,t).json();self.assertTrue(v['regions']['pending']);self.assertEqual(v['events'],[])
        self.assertEqual(calls,[])
        self.assertEqual(self.stop(token).json()['counts'],dict(made=0,missed=0,unknown=0))
    def test_selection_authentication_lock_orientation_and_restart(self):
        token=self.client.post('/api/live/start',json={'regions_enabled':True}).json()['token'];self.frame(token)
        body=dict(frame_id=1,basket=[12,8,20,16],shooting=[0,0,32,32],confirmed=True)
        self.assertEqual(self.client.post('/api/live/regions',headers={'X-Session':'old'},json=body).status_code,409)
        response=self.client.post('/api/live/regions',headers={'X-Session':token},json=body);self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(self.client.post('/api/live/regions',headers={'X-Session':token},json=body).status_code,400)
        self.assertFalse(self.frame(token,1).json()['regions']['pending'])
        import cv2
        bigger=cv2.imencode('.jpg',np.zeros((64,64,3),np.uint8))[1].tobytes();self.assertEqual(self.frame(token,2,bigger).status_code,400)
        final=self.stop(token).json();self.assertTrue(final['regions']['enabled']);self.assertEqual(final['pending'],0)
        self.assertEqual(self.client.post('/api/live/regions',headers={'X-Session':token},json=body).status_code,409)
        new=self.start();self.assertFalse(self.frame(new).json()['regions']['enabled'])
    def test_invalid_option_and_origin(self):
        self.assertEqual(self.client.post('/api/live/start',json={'regions_enabled':'true'}).status_code,400)
        self.assertEqual(self.client.post('/api/live/regions',headers={'Origin':'https://other.example'},json={}).status_code,403)

del DashboardLiveTests
if __name__=='__main__':unittest.main()
