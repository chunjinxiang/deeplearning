"""Multi-person stage accounting and conservative identity regressions."""
from copy import deepcopy
import unittest
import importlib.util
import numpy as np
from courtvision.backend.temporal import TemporalPositions
from courtvision.backend.diagnostics import frame_counts
from courtvision.backend.rendering import render_frame
from tests.test_backend_experience import result, observation, IMAGE
from courtvision.backend.shots import ShotContext,LocalShotBaseline,validate_events,associated_event
from courtvision.backend.contracts import BackendError
from types import SimpleNamespace
from unittest.mock import patch


class MultiPlayerTests(unittest.TestCase):
    def test_four_observations_and_one_rejection_remain_independent(self):
        t=TemporalPositions()
        for f in range(6):
            people=[observation(u) for u in [.2,.7,1.2,1.8]]
            people[-1].update(court_xy=None,mapping_status='rejected',reasons=['outside_local_support'])
            r=result(f,people);before=deepcopy(r['players']);t.update(r,IMAGE)
            self.assertEqual(len(r['players']),4)
            for a,b in zip(r['players'],before):
                self.assertTrue(all(a[k]==v for k,v in b.items()))
        c=frame_counts(r)
        self.assertEqual([c[k] for k in ['detector_post_nms','source_boxes','mapped','rejected','court_markers']],[4,4,3,1,3])
        ids=[p['association']['id'] for p in r['players']]
        self.assertEqual(len(set(ids)),4)
        self.assertIsNone(r['players'][-1]['position_estimate']['court_xy'])
        self.assertEqual(render_frame(IMAGE,r).shape,(650,1500,3))

    def test_short_occlusion_recovers_id_but_never_outputs_hidden_location(self):
        t=TemporalPositions()
        for f in range(5):r=t.update(result(f,[observation(.3),observation(1.3)]),IMAGE)
        ids=[p['association']['id'] for p in r['players']]
        for f in [5,6]:
            r=t.update(result(f,[observation(1.3)]),IMAGE)
            self.assertEqual(len(r['players']),1)
            self.assertEqual(frame_counts(r)['lost_tracks'],1)
            self.assertEqual(r['players'][0]['association']['id'],ids[1])
        r=t.update(result(7,[observation(.3),observation(1.3)]),IMAGE)
        self.assertEqual(r['players'][0]['association']['status'],'reacquiring')
        self.assertIsNone(r['players'][0]['position_estimate']['court_xy'])
        r=t.update(result(8,[observation(.3),observation(1.3)]),IMAGE)
        self.assertEqual([p['association']['id'] for p in r['players']],ids)
        self.assertEqual(len(r['players'][0]['position_estimate']['trail']),1)

    def test_outside_template_is_reported_without_clamping_or_counting_as_shown(self):
        r=result(0,[observation(.3),observation(12)])
        c=frame_counts(r)
        self.assertEqual((c['mapped'],c['display_positions'],c['court_markers'],c['outside_display']),(2,2,1,1))
        self.assertEqual(r['players'][1]['court_xy'][0],12)

    def test_long_gap_expires_id(self):
        t=TemporalPositions()
        for f in range(4):r=t.update(result(f),IMAGE)
        pid=r['players'][0]['association']['id']
        for f in range(4,17):t.update(result(f,[]),IMAGE)
        for f in range(17,21):r=t.update(result(f),IMAGE)
        self.assertNotEqual(pid,r['players'][0]['association']['id'])

    def test_identical_crossing_abstains_then_starts_fresh_ids(self):
        t=TemporalPositions()
        for f in range(4):r=t.update(result(f,[observation(.5),observation(.7)]),IMAGE)
        old={p['association']['id'] for p in r['players']}
        r=t.update(result(4,[observation(.59),observation(.61)]),IMAGE)
        self.assertTrue(all(p['association']['status']=='ambiguous' for p in r['players']))
        for f in range(5,9):r=t.update(result(f,[observation(.5),observation(.7)]),IMAGE)
        self.assertFalse(old & {p['association']['id'] for p in r['players']})

    def test_camera_cut_resets_all_four_identities(self):
        t=TemporalPositions()
        def people():return [observation(u) for u in [.3,.9,1.5,2.1]]
        for f in range(4):r=t.update(result(f,people()),IMAGE)
        old={p['association']['id'] for p in r['players']}
        cut=result(4,people());cut['registration']['valid']=False
        for p in cut['players']:p.update(court_xy=None,mapping_status='rejected',reasons=['camera_cut'])
        t.update(cut,IMAGE)
        self.assertEqual(cut['tracks'],[])
        self.assertEqual(frame_counts(cut)['court_markers'],0)
        for p in cut['players']:
            self.assertIsNone(p['association']['id']);self.assertIsNone(p['position_estimate']['court_xy'])
        for f in range(5,9):r=t.update(result(f,people()),IMAGE)
        self.assertEqual(len({p['association']['id'] for p in r['players']}),4)
        self.assertFalse(old & {p['association']['id'] for p in r['players']})

    def test_one_jump_does_not_suppress_or_smooth_into_other_players(self):
        t=TemporalPositions()
        for f in range(5):r=t.update(result(f,[observation(u) for u in [.3,.9,1.5,2.1]]),IMAGE)
        others=deepcopy(r['players'][1:])
        r=t.update(result(5,[observation(.3,.60)]+[observation(u) for u in [.9,1.5,2.1]]),IMAGE)
        self.assertEqual(r['players'][0]['position_estimate']['status'],'suppressed')
        self.assertEqual(frame_counts(r)['court_markers'],3)
        for p,old in zip(r['players'][1:],others):
            self.assertEqual(p['association']['id'],old['association']['id'])
            self.assertEqual(p['position_estimate']['court_xy'],old['position_estimate']['court_xy'])


def event(**kwargs):
    return dict(dict(schema_version='1.0',shot_id='external_1',release_frame=None,release_timestamp=None,
        outcome_frame=4,outcome_timestamp=4/30,outcome='unknown',confidence=None,evidence={'reason':'observed attempt, insufficient crossing'},
        outcome_source='fake_teammate_v1',shooter_track_id=None,release_court_xy=None,
        association_status='unassociated',mapping_status='unavailable'),**kwargs)


class ShotContractTests(unittest.TestCase):
    def setUp(self):
        t=TemporalPositions();self.rows={}
        for f in range(5):self.rows[f]=t.update(result(f,[observation(.3+.01*f),observation(1.3)]),IMAGE)
        self.context=ShotContext(SimpleNamespace(fps=30),0,4,self.rows.__getitem__)

    def test_missing_hoop_has_no_fabricated_misses_or_events(self):
        answer=LocalShotBaseline().analyze(self.context)
        self.assertEqual(answer['events'],[])
        self.assertEqual(answer['diagnostics']['outcome_coverage'],'unknown')

    def test_version_timestamps_and_null_shooter_constraints(self):
        validate_events([event()],self.context)
        for bad in [event(outcome='miss'),event(outcome_timestamp=0),event(release_court_xy=[.5,.5]),
                    event(shooter_track_id='Player 1'),event(confidence=float('nan'))]:
            with self.assertRaises(BackendError):validate_events([bad],self.context)

    def test_release_location_not_outcome_location_and_player2_supported(self):
        # A teammate can name Player 2; never substitute Player 1.
        p=self.rows[2]['players'][1]
        e=event(release_frame=2,release_timestamp=2/30,shooter_track_id=p['association']['id'],
            release_court_xy=p['position_estimate']['court_xy'],association_status='associated_estimate',mapping_status='mapped')
        validate_events([e],self.context)
        # The moving first player has a different estimate at decision time.
        release=self.rows[2]['players'][0];later=self.rows[4]['players'][0]
        e.update(shooter_track_id=release['association']['id'],release_court_xy=release['position_estimate']['court_xy'])
        validate_events([e],self.context)
        self.assertNotEqual(release['position_estimate']['court_xy'],later['position_estimate']['court_xy'])
        e['release_court_xy']=later['position_estimate']['court_xy']
        with self.assertRaises(BackendError):validate_events([e],self.context)

    def test_existing_scorer_made_miss_unknown_and_adapter_does_not_force_miss(self):
        from courtvision.core import TrackPoint,ShotConfig
        from courtvision.pipeline import AttemptDetector
        from courtvision.scoring import ReboundReviewAnalyzer
        def score(xs):
            s=AttemptDetector(ShotConfig(max_gap=1,lost_timeout_frames=3));s.geometry=ReboundReviewAnalyzer(s.geometry.config)
            for f,(x,y) in enumerate(zip(xs,[140,120,95,65,55,80,130])):s.update(TrackPoint(f,x,y),[100,100,140,110])
            s.flush(7);return s.events
        made=score([120]*7);miss=score([160]*7)
        self.assertEqual(made[-1]['outcome'],'made');self.assertEqual(miss[-1]['outcome'],'miss')
        s=AttemptDetector(ShotConfig());s.geometry=ReboundReviewAnalyzer(s.geometry.config)
        for f,y in enumerate([140,120,95,65,55]):s.update(TrackPoint(f,120,y),[100,100,140,110])
        s.flush(6);self.assertEqual(s.events[-1]['outcome'],'unknown')

    def test_interpolated_outcome_abstains_and_shooter_is_not_assumed(self):
        shot=dict(shot_id='1',start_frame=0,end_frame=4,outcome='made',used_interpolation=True,release_frame=None)
        unknown=dict(estimated_release_frame=None,shooter_id=None,ground_contact_reason=None)
        with patch('courtvision.shot_chart.associate_shooter',return_value=unknown):
            e=associated_event(shot,[],self.context)
        self.assertEqual(e['outcome'],'unknown');self.assertIsNone(e['shooter_track_id'])

    def test_replace_provider_through_service_without_changing_player_results(self):
        import tempfile,json
        from pathlib import Path
        from courtvision.backend.service import CourtVisionService
        from tests.test_backend_mvp import video_file,POINTS,BOX
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'fixture.avi';frame=np.random.default_rng(5).integers(30,220,(240,320,3),dtype=np.uint8)
            video_file(path,[frame]*5)
            s=CourtVisionService(Path(d)/'service')
            try:
                sid=s.create_session(path,rights_confirmed=True)['session_id']
                p=s.preview_calibration(sid,0,POINTS)
                s.confirm_calibration(sid,preview_id=p['preview_id'],orientation_confirmed=True)
                s.process_video(sid,end_frame=4,external_detections={f:[BOX] for f in range(5)})
                before=[s.get_frame_results(sid,f) for f in range(5)]
                class Teammate:
                    def analyze(self,ctx):return dict(events=[event(outcome_timestamp=4/ctx.video.fps)],diagnostics={'fake_provider_test':True})
                answer=s.analyze_shots(sid,provider=Teammate())
                self.assertEqual(answer['events'][0]['outcome_source'],'fake_teammate_v1')
                self.assertEqual(s.get_shots(sid),answer)
                self.assertEqual(before,[s.get_frame_results(sid,f) for f in range(5)])
            finally:s.close()

    @unittest.skipUnless(importlib.util.find_spec('fastapi'),'Optional HTTP dependencies unavailable')
    def test_http_shot_schema_provider_injection_and_retrieval(self):
        from fastapi.testclient import TestClient
        from courtvision.backend.http_api import create_app
        class Service:
            storage=__import__('pathlib').Path(__import__('tempfile').gettempdir())
            def analyze_shots(self,sid,**kwargs):
                self.args=kwargs
                return dict(events=[event()],schema_version='1.0')
            def get_shots(self,sid):return dict(events=[event()],schema_version='1.0')
        service=Service();provider=object()
        with TestClient(create_app(service,shot_provider=provider)) as client:
            self.assertEqual(client.get('/schemas/shot-event').json()['properties']['schema_version']['const'],'1.1')
            self.assertEqual(client.get('/schemas/shot-event?version=1.0').json()['properties']['schema_version']['const'],'1.0')
            response=client.post('/sessions/example/shots',json={})
            self.assertEqual(response.status_code,200)
            self.assertIs(service.args['provider'],provider)
            self.assertEqual(client.get('/sessions/example/shots').json()['events'][0]['outcome'],'unknown')

    def test_shot_chart_does_not_reveal_future_events_or_unassociated_locations(self):
        r=self.rows[3]
        e=event()
        np.testing.assert_array_equal(render_frame(IMAGE,r,shot_events=[e]),render_frame(IMAGE,r,shot_events=[]))
        e['outcome_frame']=3;e['outcome_timestamp']=3/30
        a=render_frame(IMAGE,r,shot_events=[e]);b=render_frame(IMAGE,r,shot_events=[])
        # Outcome counter changes, but an unassociated event adds no court dot.
        np.testing.assert_array_equal(a[50:590,960:],b[50:590,960:])
