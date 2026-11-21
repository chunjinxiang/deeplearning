"""Room-only tracking regressions; outcomes are still chosen by frozen models."""
import json
from pathlib import Path
from copy import deepcopy
import unittest
from courtvision.room_tracking import has_flight_evidence
from test_dashboard_live import DashboardLiveTests, fixture, LiveSession

class FlightEvidenceTests(unittest.TestCase):
    def test_reviewed_flights_and_distractor_tracks(self):
        cases=json.loads((Path(__file__).parent/'fixtures/room_flight_evidence.json').read_text())
        for i,row in enumerate(cases):
            with self.subTest(case=row['case'],index=i):
                self.assertEqual(has_flight_evidence(row['event']),row['expected'])

    def test_rim_bounce_arc_is_not_required_to_descend_towards_basket(self):
        e=dict(hoop=[100,100,140,120],positions=[
            [0,40,110],[1,60,90],[2,80,70],[3,100,50],
            [4,90,55],[5,80,65],[6,70,80]])
        self.assertTrue(has_flight_evidence(e))
        e['positions']=[[t,x,y] for t,x,y in e['positions'][:4]]
        self.assertFalse(has_flight_evidence(e))  # Upward-only retrieval/body motion.

    def test_sparse_or_disconnected_points_do_not_invent_flight(self):
        self.assertFalse(has_flight_evidence(dict(hoop=[100,100,140,120],
            positions=[[0,120,50],[20,120,70],[40,120,90]])))

    def test_cutoff_is_unknown_not_hidden_and_stop_is_idempotent(self):
        s=LiveSession(fixture(),1280,'cnn',room_recovery=True)
        r=s.recovery;r.last_tick=30
        r.primary.pending.append((0,100,(100,100,140,140)))
        r.primary.history.extend((t,120,50+2*t) for t in range(31))
        final=s.finish()
        self.assertEqual(final,s.finish());self.assertEqual(final['pending'],0)
        self.assertEqual(final['counts'],dict(made=0,missed=0,unknown=1))
        self.assertEqual(final['events'][0]['reason'],'incomplete_recording_end')
        self.assertEqual(r.events[0]['end_tick'],30)

class RoomApiTests(DashboardLiveTests):
    def test_room_option_requires_regions_and_strict_boolean(self):
        for options in [dict(room_recovery='true'),dict(room_recovery=True)]:
            response=self.client.post('/api/live/start',json=options)
            self.assertEqual(response.status_code,400,response.text)
        self.assertEqual(self.loads,[])

    def test_room_selection_pending_stop_and_restart_into_court(self):
        token=self.client.post('/api/live/start',json=dict(room_recovery=True,regions_enabled=True)).json()['token']
        view=self.frame(token).json()
        self.assertTrue(view['room_recovery']);self.assertTrue(view['regions']['pending'])
        self.assertEqual(view['room_input_profile'],'miniature_half_time_v1')
        self.assertTrue(self.service.session.recovery.secondary.room_recovery)
        self.assertFalse(self.service.session.recovery.primary.room_recovery)
        self.assertEqual(self.stop(token).json()['events'],[])
        token=self.start()
        self.assertNotIn('room_recovery',self.frame(token).json())
        self.assertNotIn('room_input_profile',self.frame(token).json())
        self.assertFalse(self.service.session.recovery.room_recovery)

    def test_empty_room_stop_uses_selected_mode(self):
        token=self.client.post('/api/live/start',json=dict(room_recovery=True,regions_enabled=True)).json()['token']
        final=self.stop(token).json()
        self.assertTrue(final['room_recovery']);self.assertEqual(final['pending'],0)
        self.assertEqual(final,self.stop(token).json())

del DashboardLiveTests
if __name__=='__main__':unittest.main()
