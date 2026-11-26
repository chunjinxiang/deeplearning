"""Live court adapter: shot location from stable ground contact, recalibration and withheld locations."""
import unittest,copy
from types import SimpleNamespace
import numpy as np
from app.live.court import LiveCourt,locate_shot
from test_dashboard_live import DashboardLiveTests


def history():
    result=[];raw=np.ones((17,3));raw[:,2]=.9;raw[[15,16],:2]=[[145,195],[155,195]]
    for i in range(16):
        p=dict(xyxy=[100,20,200,200],confidence=.9,footpoint=[150,200],court_xy=[.5,.5],mapping_status='mapped',
               association=dict(reliable=True,id='track1'),position_estimate=dict(status='estimated',court_xy=[.5,.5]))
        result.append(dict(time=.5+i/30,selection=1,raw=raw.tolist(),box=[100,20,200,200],
            result=dict(calibration_id='cal1',registration=dict(valid=True),players=[p])))
    return result

class CourtTests(unittest.TestCase):
    def test_off_has_no_calibration_or_locations(self):
        c=LiveCourt();c.record(None,0,None,[]);self.assertIsNone(c.image);self.assertEqual(c.snapshot([dict(id=1)],[])['events'],[])
    def test_preview_requires_current_frame_and_explicit_confirmation(self):
        c=LiveCourt(True);c.record(np.random.default_rng(1).integers(0,256,(240,320,3),dtype=np.uint8),0,SimpleNamespace(frame_id=1),[])
        points=[[60,210],[60,60],[250,60],[250,210]]
        with self.assertRaises(ValueError):c.preview(0,points)
        v=c.preview(1,points)
        with self.assertRaises(ValueError):c.confirm(v['preview_id'],False)
        c.confirm(v['preview_id'],True);self.assertTrue(c.snapshot([],[])['valid'])
        c.record(c.image.copy(),.033,SimpleNamespace(frame_id=2,selection_id=1,selected=None,raw_keypoints=None),[])
        c.record(np.zeros((240,320,3),np.uint8),.5,SimpleNamespace(frame_id=2,selection_id=1,selected=None,raw_keypoints=None),[])
        self.assertFalse(c.snapshot([],[])['valid'])
        self.assertIn('recalibrate',c.snapshot([],[])['status'])
    def test_crossed_or_outside_corners_rejected(self):
        c=LiveCourt(True);c.record(np.zeros((240,320,3),np.uint8),0,SimpleNamespace(frame_id=1),[])
        for points in [[[60,210],[250,60],[60,60],[250,210]],[[-1,210],[60,60],[250,60],[250,210]]]:
            with self.assertRaises(ValueError):c.preview(1,points)
    def test_stable_observation_is_reused_not_invented(self):
        r=history();a=dict(status='associated_estimate',selection_id=1,release_seconds=1.)
        out=locate_shot(r,a);self.assertEqual(out['xy'],[.5,.5]);self.assertFalse(out['measured_floor_contact']);self.assertLessEqual(out['position_seconds'],1.)
    def test_suppressed_or_obscured_contact_is_withheld(self):
        a=dict(status='associated_estimate',selection_id=1,release_seconds=1.)
        for case in ['suppressed','ankles','moving','calibration','identity','gap','ambiguous']:
            rows=history()
            if case=='gap':rows=rows[::8]
            for row in rows:
                p=row['result']['players'][0]
                if case=='suppressed':p['position_estimate']['status']='suppressed'
                if case=='ankles':row['raw'][15][2]=.1
                if case=='moving':p['footpoint'][0]+=row['time']*200
                if case=='calibration':row['result']['registration']['valid']=False
                if case=='identity':row['selection']=2
                if case=='ambiguous':row['result']['players'].append(copy.deepcopy(p))
            self.assertIsNone(locate_shot(rows,a)['xy'],case)
    def test_unmatched_release_never_gets_location(self):self.assertIsNone(locate_shot(history(),{'status':'unmatched'})['xy'])
    def test_revised_events_replace_and_stop_preserves_records(self):
        c=LiveCourt(True);c.history.extend(history());events=[dict(id=1,start_seconds=.5,end_seconds=1.3,predicted='made')]
        a=[dict(event_id=1,status='associated_estimate',selection_id=1,release_seconds=1.)]
        first=c.snapshot(events,a);self.assertEqual(first['mapped'],1)
        self.assertEqual(first['events'],c.snapshot(events,a,True)['events']);self.assertEqual(c.snapshot([],[])['events'],[])

class CourtApiTests(DashboardLiveTests):
    def test_room_mode_and_invalid_calibration_do_not_affect_shooting(self):
        token=self.start();view=self.frame(token).json();self.assertFalse(view['court']['enabled'])
        response=self.client.post('/api/live/court',headers={'X-Session':token},json={'action':'preview','frame_id':1,'points':[[1,1]]*4})
        self.assertEqual(response.status_code,400);self.assertEqual(self.stop(token).json()['counts'],view['counts'])
    def test_room_mode_has_no_court_or_pose_model_loading(self):
        token=self.start();self.frame(token);self.assertIsNone(self.service.pose_detector);self.assertIsNone(self.service.court.processor);self.stop(token)
    def test_invalid_option_and_missing_hand_rejected(self):
        for body in [{'court_enabled':'yes'},{'court_enabled':True}]:self.assertEqual(self.start_request(json=body).status_code,400)
    def test_controls_default_to_room_mode(self):
        html=self.client.get('/').text;self.assertIn('id="live-court-enabled"',html);self.assertNotIn('id="live-court-enabled" checked',html)
        self.assertIn('miniature hoop in a room',html)
        self.assertEqual(self.client.get('/static/live-court.js').status_code,200)
        self.assertEqual(self.client.get('/api/live/court-sample').status_code,200)
# Imported fixture only, not another copy of its tests.
del DashboardLiveTests
if __name__=='__main__':unittest.main()
