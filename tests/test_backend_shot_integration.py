"""Synthetic integration evidence only. No real shot accuracy claims."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import cv2
import jsonschema
import numpy as np

from courtvision.backend.service import CourtVisionService
from courtvision.backend.contracts import BackendError, COORDINATES
from courtvision.backend.shot_events import (normalize_events, SHOT_EVENT_SCHEMA, JsonShotProvider,
    player_style, shot_summary, merge_events)
from courtvision.backend.shot_chart_rendering import chart_data, ARTIFACT_TYPES
from tests.test_backend_mvp import video_file, POINTS


class ShotIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.folder=Path(self.tmp.name)
        self.path=self.folder/'SYNTHETIC_only.avi'
        image=np.random.default_rng(9).integers(30,220,(240,320,3),dtype=np.uint8)
        video_file(self.path,[image]*12)
        self.service=CourtVisionService(self.folder/'s',shot_data_kind='synthetic_demo')
        s=self.service.create_session(self.path);self.sid=s['session_id']
        preview=self.service.preview_calibration(self.sid,0,POINTS)
        self.service.confirm_calibration(self.sid,preview_id=preview['preview_id'],orientation_confirmed=True)
        boxes={f:[dict(xyxy=[x+f-8,80,x+f+8,120],confidence=.95) for x in [100,140,180,220]] for f in range(12)}
        run=self.service.process_video(self.sid,end_frame=11,external_detections=boxes)
        self.assertEqual(run['status'],'completed')
        self.rows=[self.service.get_frame_results(self.sid,f) for f in range(12)]
        self.ids=[p['association']['id'] for p in self.rows[2]['players']]
        self.assertTrue(all(self.ids));self.source=s['video']['video_sha256'];self.run=run['run_id']

    def tearDown(self):self.service.close();self.tmp.cleanup()

    def event(self,shot_id='s1',**overrides):
        return dict(dict(schema_version='1.1',shot_id=shot_id,outcome='made',outcome_source='synthetic_fixture_v1',
            release_frame=3,outcome_frame=10,shooter_track_id=self.ids[0]),**overrides)

    def payload(self,events):return dict(schema_version='1.1',source_sha256=self.source,
        session_id=self.sid,run_id=self.run,data_kind='synthetic_demo',events=events)

    def add(self,*events):return self.service.import_shots(self.sid,self.payload(list(events)))

    def test_minimal_outcome_only_and_normalization(self):
        minimal=dict(shot_id='minimal',outcome='MISSED',outcome_source='synthetic_fixture_v1',outcome_timestamp=10/25)
        a=self.add(minimal)['events'][0]
        self.assertEqual(a['outcome'],'missed');self.assertIsNone(a['shooter_track_id'])
        self.assertIsNone(a['release_frame']);self.assertIsNone(a['release_court_xy'])
        self.assertEqual(a['outcome_frame'],10);self.assertIsNone(a['confidence'])
        jsonschema.validate(a,SHOT_EVENT_SCHEMA)
        b=self.add(self.event('legacy_miss',outcome='miss'))['events'][-1]
        self.assertEqual(b['outcome'],'missed')

    def test_release_position_is_not_later_outcome_position(self):
        a=self.add(self.event())['events'][0]
        self.assertEqual(a['release_court_xy'],self.rows[3]['players'][0]['position_estimate']['court_xy'])
        self.assertNotEqual(a['release_court_xy'],self.rows[10]['players'][0]['position_estimate']['court_xy'])
        self.assertEqual(a['position_provenance']['kind'],'release_frame_estimate')

    def test_supplied_validated_coordinates_retained_but_wrong_locations_not_plotted(self):
        xy=self.rows[3]['players'][1]['court_xy']
        a=self.add(self.event(shooter_track_id=self.ids[1],release_court_xy=xy,coordinate_system=COORDINATES))['events'][0]
        self.assertEqual(a['release_court_xy'],xy);self.assertEqual(a['position_provenance']['kind'],'supplied_validated')
        b=self.add(self.event('bad_xy',release_court_xy=[999,999],coordinate_system=COORDINATES))['events'][-1]
        self.assertIsNone(b['release_court_xy']);self.assertIn('supplied_position_not_validated_at_release',b['mapping_reasons'])
        self.assertEqual(self.service.get_shot_summary(self.sid)['overall']['made'],2)

    def test_unknown_release_keeps_validated_identity_for_counts_but_never_outcome_location(self):
        a=self.add(self.event(release_frame=None))['events'][0]
        self.assertEqual(a['shooter_track_id'],self.ids[0]);self.assertIsNone(a['release_court_xy'])
        self.assertEqual(a['mapping_reasons'],['release_time_unknown'])

    def test_unreliable_identity_and_observation_indices_abstain(self):
        a=self.add(self.event(release_frame=0))['events'][0]
        self.assertIsNone(a['shooter_track_id']);self.assertIsNone(a['release_court_xy'])
        for i,identity in enumerate(['d0','Obs 1','not_this_run:T1']):
            e=self.add(self.event('bad'+str(i),shooter_track_id=identity))['events'][-1]
            self.assertIsNone(e['shooter_track_id'])
        e=self.add(self.event('provider_abstains',association_status='unassociated'))['events'][-1]
        self.assertIsNone(e['shooter_track_id']);self.assertIsNone(e['release_court_xy'])
        self.assertEqual(e['association_reasons'],['provider_withheld_shooter'])

    def test_rejected_contact_uncertain_and_provider_withheld_positions_remain_null(self):
        context=self.service._shot_context(self.service._session(self.sid))
        for rejected in [False,True]:
            row=deepcopy(self.rows[3]);p=row['players'][0]
            if rejected:p.update(court_xy=None,mapping_status='rejected',reasons=['unstable_projection'])
            else:p['position_estimate'].update(court_xy=None,status='suppressed',reasons=['floor_contact_uncertain'])
            with patch.object(self.service,'get_frame_results',return_value=row):
                a=normalize_events([self.event()],context)[0]
            self.assertIsNone(a['release_court_xy'])
        a=self.add(self.event(mapping_status='unavailable'))['events'][0]
        self.assertEqual(a['mapping_reasons'],['provider_withheld_location'])

    def test_validation_errors_and_source_run_session_mismatch(self):
        for bad in [self.event(outcome='probably'),self.event(confidence=1.1),self.event(shot_attempt_confidence=-1),
            self.event(release_frame=True),self.event(release_frame=11,outcome_frame=10),
            self.event(outcome_frame=12),self.event(release_court_xy=[float('nan'),0]),
            self.event(coordinate_system={'id':'metres','units':'m'}),self.event(release_timestamp=0)]:
            with self.subTest(bad=bad),self.assertRaises(BackendError):self.add(bad)
        for key,value in [('source_sha256','0'*64),('run_id','wrong_run'),('session_id','wrong_session')]:
            p=self.payload([self.event()]);p[key]=value
            with self.subTest(key=key),self.assertRaises(BackendError) as caught:self.service.import_shots(self.sid,p)
            self.assertEqual(caught.exception.code,'shot_identity_mismatch')
        self.assertEqual(self.service.get_shots(self.sid)['events'],[])

    def test_duplicate_retries_and_conflicts_are_atomic(self):
        a=self.add(self.event(),self.event());self.assertEqual(a['import_result'],dict(added=1,duplicates=1,total=1))
        b=self.add(self.event());self.assertEqual(b['analysis_id'],a['analysis_id']);self.assertEqual(b['import_result']['added'],0)
        # Reimport our normalized export too, not only the original payload.
        b=self.service.import_shots(self.sid,a);self.assertEqual(b['analysis_id'],a['analysis_id'])
        with self.assertRaises(BackendError) as caught:self.add(self.event('new'),self.event(outcome='missed'))
        self.assertEqual(caught.exception.code,'shot_conflict')
        self.assertEqual(len(self.service.get_shots(self.sid)['events']),1)

    def test_missing_times_failed_registration_and_synthetic_separation(self):
        with self.assertRaises(BackendError):self.add(self.event(release_frame=None,outcome_frame=None))
        document=self.payload([self.event()]);document['data_kind']='model_predictions'
        with self.assertRaises(BackendError) as caught:self.service.import_shots(self.sid,document)
        self.assertEqual(caught.exception.code,'shot_data_kind_mismatch')
        context=self.service._shot_context(self.service._session(self.sid))
        row=deepcopy(self.rows[3]);row['registration']['valid']=False
        with patch.object(self.service,'get_frame_results',return_value=row):
            event=normalize_events([self.event()],context)[0]
        self.assertIsNone(event['shooter_track_id']);self.assertIsNone(event['release_court_xy'])
        self.assertEqual(event['outcome'],'made')

    def test_empty_and_unknown_only_charts_have_no_invented_markers(self):
        with self.assertRaises(BackendError):self.service.render_shot_chart(self.sid)
        for events in [[],[self.event(outcome='unknown',release_frame=None,shooter_track_id=None)]]:
            answer=self.service.analyze_shots(self.sid,provider=JsonShotProvider(self.payload(events)))
            self.assertEqual(chart_data(answer)['markers'],[])
            self.assertIsNone(answer['summary']['overall']['shooting_percentage'])
            manifest=self.service.render_shot_chart(self.sid)
            self.assertEqual(manifest['status'],'ready')
            self.assertTrue(self.service.shot_artifact_file(self.sid,manifest['artifact_id'],'shot_chart.png').is_file())
        with self.assertRaises(BackendError):self.service.render_shot_chart(self.sid,analysis_id='old_analysis')

    def test_multiple_players_global_counts_unknowns_and_null_percentages(self):
        self.add(self.event(),self.event('s2',outcome='missed'),
            self.event('s3',outcome='made',shooter_track_id=self.ids[1]),
            self.event('s4',outcome='unknown',shooter_track_id=self.ids[2]),
            self.event('s5',outcome='made',shooter_track_id=None),
            self.event('s6',outcome='missed',release_frame=None))
        summary=self.service.get_shot_summary(self.sid);total=summary['overall']
        self.assertEqual((total['made'],total['missed'],total['classified_attempts'],total['unknown']),(3,2,5,1))
        self.assertEqual(total['shooting_percentage'],60);self.assertEqual(total['unassociated_events'],1)
        self.assertEqual(total['unlocalized_events'],2)
        players={p['shooter_track_id']:p for p in summary['players']}
        self.assertEqual(players[self.ids[0]]['shooting_percentage'],33.3)
        self.assertEqual(players[self.ids[1]]['made'],1)
        self.assertIsNone(players[self.ids[2]]['shooting_percentage'])

    def test_provider_swap_preserves_all_raw_player_results(self):
        outer=self
        class Teammate:
            def analyze(self,ctx):return dict(events=[outer.event()],diagnostics={'synthetic_test':True})
        a=self.service.analyze_shots(self.sid,provider=Teammate())
        self.assertEqual(a['schema_version'],'1.1')
        self.assertEqual(self.rows,[self.service.get_frame_results(self.sid,f) for f in range(12)])
        provider=JsonShotProvider(self.payload([self.event('json')]))
        a=self.service.analyze_shots(self.sid,provider=provider)
        self.assertEqual(a['events'][0]['shot_id'],'json')

    def test_standalone_png_svg_overlap_and_consistent_colors(self):
        collection=self.add(self.event(),self.event('s2',outcome='missed'),
            self.event('s3',shooter_track_id=self.ids[1]),self.event('unknown',outcome='unknown'))
        before=deepcopy(self.rows)
        manifest=self.service.render_shot_chart(self.sid)
        self.assertEqual(set(f['name'] for f in manifest['files']),set(ARTIFACT_TYPES))
        path=self.service.shot_artifact_file(self.sid,manifest['artifact_id'],'shot_chart.png')
        im=cv2.imread(str(path));self.assertGreater(im.shape[0],1500);self.assertGreater(im.shape[1],1500)
        svg=self.service.shot_artifact_file(self.sid,manifest['artifact_id'],'shot_chart.svg')
        self.assertTrue(ET.parse(svg).getroot().tag.endswith('svg'))
        data=chart_data(collection);self.assertEqual(len(data['markers']),3)
        self.assertTrue(any(set(g)=={'s1','s2'} for g in data['overlap_groups']))
        self.assertEqual(data['markers'][0]['release_court_xy'],data['markers'][1]['release_court_xy'])
        self.assertEqual(data['markers'][0]['color'],'#007A52');self.assertEqual(data['markers'][2]['color'],'#1964B3')
        for e in collection['events']:
            if e['shooter_track_id']:self.assertEqual(e['player_color'],player_style(e['shooter_track_id'])['player_color'])
        self.assertEqual(before,[self.service.get_frame_results(self.sid,f) for f in range(12)])

    @unittest.skipUnless(importlib.util.find_spec('fastapi'),'Optional HTTP dependencies unavailable')
    def test_http_import_summary_render_artifacts_and_openapi(self):
        from fastapi.testclient import TestClient
        from courtvision.backend.http_api import create_app
        with TestClient(create_app(self.service)) as client:
            base=f'/sessions/{self.sid}/shots'
            a=client.post(base+'/import',json=self.payload([self.event()]))
            self.assertEqual(a.status_code,200,a.text)
            self.assertEqual(client.post(base+'/import',json=self.payload([self.event()])).json()['import_result']['duplicates'],1)
            self.assertEqual(client.get(base+'/summary').json()['overall']['made'],1)
            m=client.post(base+'/render',json={'analysis_id':a.json()['analysis_id']})
            self.assertEqual(m.status_code,200,m.text)
            self.assertEqual(client.get(base+'/artifacts').json(),m.json())
            for f in m.json()['files']:
                response=client.get(f['url']);self.assertEqual(response.status_code,200)
                self.assertEqual(len(response.content),f['bytes'])
                self.assertNotIn('path',f)
            other=self.service.create_session(self.path)['session_id']
            self.assertEqual(client.get(m.json()['files'][0]['url'].replace(self.sid,other)).status_code,404)
            spec=client.get('/openapi.json').json()
            self.assertIn('source_sha256',spec['components']['schemas']['ShotImportRequest']['required'])
            self.assertIn('events',spec['components']['schemas']['ShotCollectionResponse']['properties'])
            p=self.payload([self.event()]);p['source_sha256']='0'*64
            self.assertEqual(client.post(base+'/import',json=p).status_code,409)


class ShotPickerTests(unittest.TestCase):
    def test_json_selection_cancel_corruption_and_executable_rejection(self):
        from tools.backend_walkthrough import choose_shot_json
        with tempfile.TemporaryDirectory() as folder, patch('tkinter.Tk'):
            path=Path(folder)/'events.json';path.write_text('{"events": []}',encoding='utf-8')
            with patch('tkinter.filedialog.askopenfilename',return_value=str(path)):
                self.assertEqual(choose_shot_json(),{'events':[]})
                path.write_text('{bad json',encoding='utf-8')
                with self.assertRaises(ValueError):choose_shot_json()
            with patch('tkinter.filedialog.askopenfilename',return_value=''):
                self.assertIsNone(choose_shot_json())
            code=Path(folder)/'model.py';code.write_text('raise AssertionError("Never execute")',encoding='utf-8')
            with patch('tkinter.filedialog.askopenfilename',return_value=str(code)):
                with self.assertRaisesRegex(ValueError,'JSON'):choose_shot_json()

    def test_demo_is_isolated_and_duplicate_imports_do_not_change_totals(self):
        from tools.demo_shot_event_integration import build_demo
        with tempfile.TemporaryDirectory() as folder:
            result=build_demo(Path(folder)/'demo')
            self.assertEqual(result['data_kind'],'synthetic_demo')
            total=result['summary']['overall']
            self.assertEqual((total['made'],total['missed'],total['unknown']),(8,4,2))
            self.assertEqual(result['duplicate_import']['duplicates'],14)
            self.assertEqual(total['unassociated_events'],1);self.assertEqual(total['unlocalized_events'],2)
            self.assertEqual([p['player_label'] for p in result['summary']['players']],['Player 1','Player 2','Player 3','Player 4'])
            self.assertTrue(result['raw_player_results_unchanged'])


if __name__=='__main__':unittest.main()
