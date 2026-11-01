"""Controlled viewer fixtures test provenance/timing, not real scoring accuracy."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from courtvision import demo_viewer as viewer,shot_chart as chart,camera_alignment as camera
from courtvision.demo_ui import DemoSession,compatible_analyses


class ViewerTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.root=Path(self.temp.name)
        self.video=chart.VideoInfo(self.root/'fixture.avi',30.,40,320,240,'fixture_hash')
        self.doc=viewer.empty_reviews(self.video)
        self.review=dict(review_id='manual1',release_frame=5,decision_frame=15,location_frame=4,
            foot_x=100.,foot_y=150.,outcome='missed',confirmed=True,shooter_label='fixture player')
        self.H=[[.04,0,0],[0,.04,0],[0,0,1]]
        self.alignments={4:dict(valid=True,H=self.H)}

    def tearDown(self):self.temp.cleanup()

    def analysis(self):
        shot=dict(shot_id='model1',start_frame=5,end_frame=15,release_frame=None,
                  outcome='unknown',partial_arc=True,attempt_evidence='partial_descending_arc')
        return chart.Analysis([shot],[],dict(config={},frames=40),self.root)

    def test_review_requires_matching_video_explicit_confirmation_and_release_contact(self):
        for key,value in [('confirmed',False),('outcome','fabricated'),('release_frame',20),('foot_x',400),('location_frame',39)]:
            doc=copy.deepcopy(self.doc);doc['events']=[{**self.review,key:value}]
            with self.subTest(key=key),self.assertRaises(ValueError):viewer.validate_reviews(doc,self.video)
        with self.assertRaises(ValueError):viewer.validate_reviews({**self.doc,'video_sha256':'other'},self.video)
        self.doc['events']=[self.review];viewer.validate_reviews(self.doc,self.video)

    def test_review_never_overwrites_model_and_requires_matching_fingerprint(self):
        analysis=self.analysis();before=copy.deepcopy(analysis.shots)
        self.doc['events']=[{**self.review,'prediction_id':'model1','prediction_fingerprint':viewer.prediction_key(analysis.shots[0])}]
        rows=viewer.map_events(self.video,analysis,self.doc,self.alignments)
        self.assertEqual(analysis.shots,before)
        self.assertTrue(rows[0]['superseded']);self.assertEqual(rows[0]['model_outcome'],'unknown')
        self.assertEqual(rows[1]['reviewed_outcome'],'missed');self.assertEqual(rows[1]['predicted_outcome'],'unknown')
        self.doc['events'][0]['prediction_fingerprint']='wrong_prediction'
        rows=viewer.map_events(self.video,analysis,self.doc,self.alignments)
        self.assertFalse(rows[0]['superseded']);self.assertIsNone(rows[1]['predicted_outcome'])

    def test_duplicate_review_link_rejected(self):
        r={**self.review,'prediction_id':'model1','prediction_fingerprint':'fingerprint'}
        self.doc['events']=[r,{**r,'review_id':'manual2'}]
        with self.assertRaises(ValueError):viewer.validate_reviews(self.doc,self.video)

    def test_missing_calibration_or_location_never_creates_coordinates(self):
        self.doc['events']=[self.review]
        row=viewer.map_events(self.video,None,self.doc,{})[0]
        self.assertEqual(row['mapping_status'],'excluded');self.assertIsNone(row['court_x'])
        self.doc['events'][0]={**self.review,'foot_x':None,'foot_y':None,'location_frame':None}
        row=viewer.map_events(self.video,None,self.doc,self.alignments)[0]
        self.assertEqual(row['exclusion_reason'],'missing_reviewed_shooter_location')

    def test_cumulative_markers_wait_for_release_and_result(self):
        self.doc['events']=[self.review]
        rows=viewer.map_events(self.video,None,self.doc,self.alignments)
        canvas=viewer.CourtCanvas()
        before=canvas.render(4,{},rows);pending=canvas.render(5,{},rows);result=canvas.render(15,{},rows)
        np.testing.assert_array_equal(before,canvas.image)
        self.assertTrue(np.any(pending!=before));self.assertTrue(np.any(result!=pending))
        self.assertEqual(len(viewer.active_events(rows,39)),1)
        np.testing.assert_array_equal(canvas.render(4,{},rows),before)

    def test_review_save_load_is_separate_and_video_bound(self):
        self.doc['events']=[self.review];saved=viewer.save_reviews(self.root,self.video,self.doc)
        self.assertEqual(viewer.load_reviews(self.root,self.video),self.doc)
        self.assertIn('reviews',saved.parts);self.assertFalse((self.root/'shots.json').exists())

    def test_no_calibration_no_analysis_viewer_and_h264_export(self):
        writer=cv2.VideoWriter(str(self.video.path),cv2.VideoWriter_fourcc(*'MJPG'),30.,(320,240))
        for i in range(4):writer.write(np.full((240,320,3),i*50,np.uint8))
        writer.release();video=chart.inspect_video(self.video.path)
        bundle=viewer.prepare_bundle(self.root,video,None,[],viewer.empty_reviews(video),frame_count=4,progress=lambda _:None)
        self.assertTrue(all(not r['players'] for r in bundle.data['timeline']))
        self.assertIn('calibration',bundle.data['timeline'][0]['status'])
        folder,summary=viewer.export_bundle(bundle,progress=lambda _:None)
        cap=cv2.VideoCapture(str(folder/'video_and_court.mp4'))
        self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),154)
        self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),1500)
        cap.set(cv2.CAP_PROP_POS_FRAMES,4);ok,first=cap.read();self.assertTrue(ok)
        cap.set(cv2.CAP_PROP_POS_FRAMES,153);ok,last=cap.read();self.assertTrue(ok);cap.release()
        self.assertLess(np.abs(first.astype(float)-last.astype(float)).mean(),1)
        self.assertEqual(summary['playback_frames'],4)
        self.assertEqual(summary['static_summary_frames'],150)
        self.assertEqual(summary['static_summary_duration_seconds'],5)
        self.assertEqual(summary['player_mapping_frames'],0)
        self.assertFalse(summary['live_inference']);self.assertEqual(summary['displayed_outcomes'],{})
        with self.assertRaises(ValueError):viewer.prepare_bundle(self.root,video,None,[],viewer.empty_reviews(video),frame_count=0)

    def test_saved_outputs_for_another_video_are_never_loaded(self):
        p=self.root/'outputs/integration/run';p.mkdir(parents=True)
        (p/'metadata.json').write_text(json.dumps(dict(hashes={'video':'different'},frames=40)))
        self.assertEqual(list(compatible_analyses(self.root,self.video)),[])

    def test_reloaded_anchor_order_reuses_alignment_cache(self):
        writer=cv2.VideoWriter(str(self.video.path),cv2.VideoWriter_fourcc(*'MJPG'),30.,(320,240))
        for _ in range(4):writer.write(np.zeros((240,320,3),np.uint8))
        writer.release();video=chart.inspect_video(self.video.path)
        anchors=[camera.make_calibration(video,[[70,210],[90,70],[230,70],[250,210]],f) for f in (0,3)]
        for cal in anchors:cal.metadata['verified']=True
        first=viewer.prepare_bundle(self.root,video,None,anchors,viewer.empty_reviews(video),frame_count=4,
                                    mode='fixed',fixed_confirmed=True,progress=lambda _:None)
        with patch.object(camera,'align_video',side_effect=AssertionError('Unexpected recomputation')):
            second=viewer.prepare_bundle(self.root,video,None,list(reversed(anchors)),viewer.empty_reviews(video),
                                         frame_count=4,mode='fixed',fixed_confirmed=True,progress=lambda _:None)
        self.assertEqual(first.data['timeline'],second.data['timeline'])

    def test_widget_initialization_does_not_analyze(self):
        app=DemoSession(self.root)
        with patch.object(chart,'run_analysis',side_effect=AssertionError('unexpected inference')):
            self.assertIsNotNone(app.dashboard())
        self.assertEqual(app._controls['detector_mode'].value,'basic_demo')

    def test_player_extension_reuses_prefix_preserves_scoring_and_checks_cache(self):
        from courtvision import basic_detector as basic
        from courtvision.core import Detection
        writer=cv2.VideoWriter(str(self.video.path),cv2.VideoWriter_fourcc(*'MJPG'),30.,(320,240))
        for _ in range(4):writer.write(np.zeros((240,320,3),np.uint8))
        writer.release();video=chart.inspect_video(self.video.path)
        model=self.root/'fixture.pt';model.write_bytes(b'controlled detector fixture')
        analysis=self.analysis();analysis.observations=[dict(frame=f,players=[],ball_x=20.,ball_y=30.) for f in range(2)]
        analysis.metadata.update(frames=2,model=str(model),hashes=dict(video=video.sha256,model=chart.pipeline.sha256(model)),
            config=dict(inference=dict(confidence=.1,image_size=1280)),basic_demo={})
        original=copy.deepcopy(analysis.observations);shots=copy.deepcopy(analysis.shots)
        with self.assertRaisesRegex(ValueError,'Click Run Analysis'):
            viewer.complete_player_observations(self.root,video,analysis,4)
        with patch.object(basic,'BasicDetector') as detector,patch.object(chart.pipeline,'analyze_video',side_effect=AssertionError('Unexpected scoring')):
            detector.return_value.predict.return_value=[Detection('player',.9,(40,50,80,170)),Detection('ball',.8,(10,20,20,30))]
            rows=viewer.complete_player_observations(self.root,video,analysis,4,infer_missing=True,progress=lambda _:None)
            self.assertEqual(detector.return_value.predict.call_count,2)
            self.assertEqual(rows[:2],original)
            self.assertEqual(rows[3]['players'][0]['xyxy'],[40,50,80,170])
            self.assertIsNone(rows[3]['ball_x'])
        self.assertEqual(analysis.observations,original);self.assertEqual(analysis.shots,shots)
        with patch.object(basic,'BasicDetector',side_effect=AssertionError('Unexpected inference')):
            self.assertEqual(viewer.complete_player_observations(self.root,video,analysis,4,progress=lambda _:None),rows)
        path=next((self.root/'outputs/integration/player_observations').rglob('observations.json'))
        path.write_text('[]')
        with self.assertRaisesRegex(ValueError,'Click Run Analysis'):
            viewer.complete_player_observations(self.root,video,analysis,4)

    def test_static_end_card_preserves_both_reviewed_markers(self):
        self.doc['events']=[self.review,{**self.review,'review_id':'manual2','outcome':'made','foot_x':200.}]
        rows=viewer.map_events(self.video,None,self.doc,self.alignments)
        data=dict(frame_count=40,analyzed_frames=40,video=self.video.record(),timeline=[])
        canvas=viewer.CourtCanvas();end=viewer.final_summary_frame(data,rows,canvas)
        np.testing.assert_array_equal(end[60:,480:1020],canvas.render(39,{},rows))
        self.assertTrue(np.any(np.all(end==[35,127,8],axis=2)))
        self.assertTrue(np.any(np.all(end==[29,24,203],axis=2)))


if __name__=='__main__':unittest.main()
