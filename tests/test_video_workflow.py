"""Scope/prerequisite/long-run regressions; fixtures are not accuracy evidence."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from copy import deepcopy
import json
import unittest

import cv2
import numpy as np

from courtvision import shot_chart as chart, camera_alignment as camera
from courtvision import basic_detector as basic, player_mapping as players
from courtvision import video_rendering as rendering, video_workflow as workflow


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.video=chart.VideoInfo(self.root/'fixture.avi',30.,20,320,240,'fixture')

    def tearDown(self):
        self.tmp.cleanup()

    def make_video(self,count=20):
        writer=cv2.VideoWriter(str(self.video.path),cv2.VideoWriter_fourcc(*'MJPG'),30.,(320,240))
        for f in range(count):writer.write(np.full((240,320,3),(f*5)%256,np.uint8))
        writer.release()
        self.video=chart.inspect_video(self.video.path)

    def references(self,end=19):
        cal=camera.make_calibration(self.video,[[60,220],[80,60],[220,60],[240,220]],0,end_frame=end)
        checks=[]
        for kind,point in [('free_throw_arc',[7.5,7.6]),('three_point_arc',[7.5,8.325]),('no_charge_arc',[7.5,2.875])]:
            pixel=camera._project([point],np.linalg.inv(cal.H))[0]
            checks.append(dict(kind=kind,image_xy=pixel.tolist()))
        cal.metadata.update(court_checks=checks,geometry_reviewed=True)
        saved=camera.save_reviewed_calibration(self.root,self.video,cal,confirmed=True)
        ref=basic.make_hoop_reference(self.video,[100,60,140,75],end_frame=end,tracking_box=[90,20,160,60])
        hoop=basic.save_hoop_reference(self.root,self.video,ref,confirmed=True)
        return saved,hoop

    def test_default_scope_is_entire_container_not_300_or_1800(self):
        video=replace(self.video,frames=44311)
        self.assertEqual(workflow.selected_frame_count(video),44311)
        self.assertEqual(workflow.selected_frame_count(video,1800),1800)
        self.assertEqual(workflow.selected_frame_count(video,50000),44311)
        for bad in [0,-1,True,2.5,'300']:
            with self.assertRaises(ValueError):workflow.selected_frame_count(video,bad)

    def test_metadata_is_read_from_actual_complete_video(self):
        self.make_video(7)
        self.assertEqual((self.video.frames,self.video.width,self.video.height),(7,320,240))
        self.assertAlmostEqual(self.video.fps,30.)
        self.assertEqual(workflow.selected_frame_count(self.video),7)

    def test_missing_reference_ranges_and_custom_hoop_capability(self):
        basic_report=workflow.reference_readiness(self.root,self.video,20)
        self.assertEqual(basic_report['court_missing_ranges'],[[0,19]])
        self.assertEqual(basic_report['hoop_missing_ranges'],[[0,19]])
        custom=workflow.reference_readiness(self.root,self.video,20,detector_mode='custom')
        self.assertEqual(custom['hoop_missing_ranges'],[])
        self.assertFalse(custom['ready'])
        self.assertFalse(custom['automatic_court_initialization'])
        with self.assertRaisesRegex(ValueError,'has not been reduced'):
            workflow.require_references(self.root,self.video,20)

    def test_reference_bounds_are_not_extended_to_complete_video(self):
        self.make_video()
        self.references(end=9)
        report=workflow.reference_readiness(self.root,self.video,20)
        self.assertEqual(report['court_missing_ranges'],[[10,19]])
        self.assertEqual(report['hoop_missing_ranges'],[[10,19]])
        self.assertTrue(workflow.require_references(self.root,self.video,10)['ready'])

    def test_foreign_reference_discovery_and_explicit_paths_are_rejected(self):
        self.make_video()
        cal,hoop=self.references()
        foreign=replace(self.video,sha256='different_content')
        report=workflow.reference_readiness(self.root,foreign,20)
        self.assertFalse(report['ready'])
        self.assertEqual(report['court_anchors'],0)
        self.assertEqual(report['hoop_references'],0)
        with self.assertRaises(ValueError):
            workflow.reference_readiness(self.root,foreign,20,hoop_paths=[hoop['path']])
        with self.assertRaises(ValueError):camera.validate_for_video(cal,foreign)

    def test_interval_union_handles_overlaps_and_gaps(self):
        self.assertEqual(workflow.uncovered_ranges(20,[(0,5),(4,10),(12,30)]),[[11,11]])
        self.assertEqual(workflow.uncovered_ranges(20,[]),[[0,19]])

    def test_court_gate_does_not_require_hoops(self):
        self.make_video()
        cal,hoop = self.references()
        Path(hoop['path']).unlink()  # Only this temporary fixture, not project references.
        with patch.object(basic,'discover_hoops',side_effect=AssertionError('Court gate must not read hoops')):
            self.assertTrue(workflow.require_court_references(self.root,self.video,20,calibrations=[cal])['ready'])
        readiness = workflow.reference_readiness(self.root,self.video,20)
        self.assertTrue(readiness['court_ready'])
        self.assertFalse(readiness['hoop_ready'])
        with self.assertRaisesRegex(ValueError,'Q11.*hoop setup required'):
            workflow.require_hoop_references(self.root,self.video,20)

    def test_hoop_gate_does_not_require_court_calibration(self):
        self.make_video()
        reference = basic.make_hoop_reference(self.video,[100,60,140,75],end_frame=19,tracking_box=[90,20,160,60])
        hoop = basic.save_hoop_reference(self.root,self.video,reference,confirmed=True)
        with patch.object(camera,'geometry_checked_calibrations',side_effect=AssertionError('Hoop gate must not read court')):
            selected = workflow.require_hoop_references(self.root,self.video,20)
        self.assertEqual([r['reference_id'] for r in selected],[hoop['reference_id']])
        with self.assertRaisesRegex(ValueError,'Q9-Q10 court setup required'):
            workflow.require_court_references(self.root,self.video,20)

    def test_stage_gates_keep_strict_selected_range_coverage(self):
        self.make_video()
        cal,_ = self.references(end=9)
        with self.assertRaisesRegex(ValueError,r'Court gaps: \[\[10, 19\]\]'):
            workflow.require_court_references(self.root,self.video,20,calibrations=[cal])
        with self.assertRaisesRegex(ValueError,'No confirmed hoop reference covers frame 10'):
            workflow.require_hoop_references(self.root,self.video,20)

    def test_pending_foreign_and_invalid_geometry_cannot_use_other_saved_anchors(self):
        self.make_video()
        saved,_ = self.references()
        for changes in [dict(verified=False),dict(geometry_reviewed=False),dict(court_checks=[]),dict(video_sha256='foreign')]:
            candidate = deepcopy(saved)
            candidate.metadata.update(changes)
            with self.assertRaisesRegex(ValueError,'Q9-Q10 court setup required'):
                workflow.require_court_references(self.root,self.video,20,calibrations=[candidate])

    def test_invalid_reference_advice_does_not_block_player_stage(self):
        self.make_video()
        _,hoop = self.references()
        foreign = replace(self.video,sha256='another-video')
        readiness = workflow.reference_readiness(self.root,foreign,20,hoop_paths=[hoop['path']],strict=False)
        self.assertTrue(readiness['player_detection_ready'])
        self.assertFalse(readiness['court_ready'])
        self.assertFalse(readiness['hoop_ready'])
        self.assertIsNotNone(readiness['hoop_reference_error'])
        with self.assertRaisesRegex(ValueError,'Q11.*hoop setup required'):
            workflow.require_hoop_references(self.root,foreign,20,paths=[hoop['path']])

    def test_mapping_needs_complete_q9_output_and_matching_anchors(self):
        self.make_video()
        cal,_ = self.references()
        with self.assertRaisesRegex(ValueError,'Run Q9'):
            workflow.require_alignments({},20,[cal])
        rows = {f:dict(valid=False,reason='tracking_failed') for f in range(20)}
        workflow.require_alignments(rows,20,[cal])  # Explicit failed frames stay unmapped.
        rows[0] = dict(valid=True,calibration_id='unrelated_anchor',H=cal.H.tolist())
        with self.assertRaisesRegex(ValueError,'different court anchors'):
            workflow.require_alignments(rows,20,[cal])
        rows[0]['calibration_id'] = cal.identifier
        workflow.require_alignments(rows,20,[cal])

    def notebook_source(self,number):
        path = Path(__file__).resolve().parents[1]/'notebooks/integration/11_Video_to_2D_Shot_Chart_Prototype.ipynb'
        return ''.join(json.loads(path.read_text(encoding='utf-8'))['cells'][number*2]['source'])

    def test_q4_q5_execute_without_any_reference_inputs(self):
        from courtvision import player_identity
        import pandas as pd
        rows = [dict(frame=f,players=[dict(xyxy=[10,20,30,40],confidence=.9,player_id='P1')]) for f in range(20)]
        run = workflow.WorkflowRun(self.root,self.video,20,emit=lambda _:None)
        context = dict(project_root=self.root,video=self.video,FRAME_COUNT=20,workflow=workflow,workflow_run=run,
            player_mapping=players,player_identity=player_identity,MODEL_PATH=self.root/'fixture.pt',
            DEVICE='cpu',analysis_cache=None,model=object(),pd=pd)
        # No calibration, hoop, or scoring-mode variables are supplied to these cells.
        with patch.object(players,'detect_players',return_value=rows), \
             patch.object(player_identity,'cached_track_players',return_value=rows), \
             patch.object(workflow,'require_references',side_effect=AssertionError('Player stages must be independent')):
            exec(self.notebook_source(4).split('print("Observation frames:",')[0],context)
            exec(self.notebook_source(5).split('display(feet_df.head')[0],context)
        self.assertEqual(len(context['foot_records']),20)
        self.assertEqual(context['foot_records'][0]['foot_x'],20)
        self.assertEqual(context['foot_records'][0]['foot_y'],40)

    def test_notebook_downstream_gates_precede_mapping_and_scoring(self):
        run = workflow.WorkflowRun(self.root,self.video,20,emit=lambda _:None)
        context = dict(project_root=self.root,video=self.video,FRAME_COUNT=20,workflow=workflow,workflow_run=run,
            camera=camera,player_mapping=players,chart=chart,calibrations=[],DETECTOR_MODE='basic_demo',HOOP_REFERENCE_PATHS=None)
        with patch.object(camera,'cached_align_video',side_effect=AssertionError('No alignment without court setup')), \
             patch.object(players,'map_players',side_effect=AssertionError('No mapping without court setup')), \
             patch.object(chart,'run_analysis',side_effect=AssertionError('No Basic scoring without hoop setup')), \
             patch('builtins.print'):
            for number in [9,10,11]:
                with self.assertRaisesRegex(ValueError,'setup required'):
                    exec(self.notebook_source(number),context)

    def test_q7_q8_can_review_and_save_hoop_only_without_fabricating_court(self):
        import matplotlib.pyplot as plt
        import pandas as pd
        self.make_video()
        context = dict(project_root=self.root,video=self.video,FRAME_COUNT=20,workflow=workflow,
            workflow_run=workflow.WorkflowRun(self.root,self.video,20,emit=lambda _:None),
            camera=camera,chart=chart,basic_detector=basic,DETECTOR_MODE='basic_demo',HOOP_REFERENCE_PATHS=None,
            np=np,cv2=cv2,pd=pd,plt=plt,display=lambda *args:None)
        q7 = self.notebook_source(7).replace('NEW_HOOP_RIM_BOX = None','NEW_HOOP_RIM_BOX = [100,60,140,75]')
        q7 = q7.replace('NEW_HOOP_TRACKING_BOX = None','NEW_HOOP_TRACKING_BOX = [90,20,160,60]')
        q8 = self.notebook_source(8).replace('CONFIRM_NEW_HOOP_REFERENCE = False','CONFIRM_NEW_HOOP_REFERENCE = True')
        with patch.object(plt,'show'),patch('builtins.print'):
            exec(q7,context)
            exec(q8,context)
        plt.close('all')
        self.assertIsNone(context['calibration'])
        self.assertIsNone(context['H_court'])
        self.assertEqual(camera.geometry_checked_calibrations(self.root,self.video)[0],[])
        self.assertTrue(context['readiness']['hoop_ready'])
        self.assertFalse(context['readiness']['court_ready'])
        self.assertEqual(len(workflow.require_hoop_references(self.root,self.video,20)),1)

    def test_shorter_reordered_and_falsely_enlarged_cache_rejected(self):
        with self.assertRaises(ValueError):workflow.require_frame_rows([dict(frame=f) for f in range(3)],20)
        with self.assertRaises(ValueError):workflow.require_frame_rows([dict(frame=1),dict(frame=0)],2)
        analysis=chart.Analysis([], [dict(frame=f,players=[]) for f in range(3)],
            dict(frames=20,hashes={'video':self.video.sha256}),self.root)
        with self.assertRaisesRegex(ValueError,'Cached player observations'):
            players.complete_player_observations(self.root,self.video,analysis,20,infer_missing=True)

    def test_analysis_requires_exact_count_and_selected_video(self):
        rows=[dict(frame=f,time_seconds=f/30,players=[],ball_x=None,ball_y=None,
                   confidence=0.,interpolated=False,hoop=None) for f in range(20)]
        metadata=dict(frames=20,hashes={'video':'fixture','model':'model'},
                      config={},image_size=[320,240],fps=30.)
        analysis=chart.Analysis([],rows,metadata,self.root)
        workflow.require_analysis(analysis,self.video,20)
        with self.assertRaises(ValueError):workflow.require_analysis(analysis,replace(self.video,sha256='foreign'),20)
        with self.assertRaises(ValueError):workflow.require_analysis(analysis,replace(self.video,frames=40),40)

    def test_analysis_default_processes_more_than_old_300_frame_cache(self):
        from courtvision.core import Detection
        self.make_video(350)
        model=self.root/'fixture.pt';model.write_bytes(b'controlled detector fixture')
        config=Path(__file__).resolve().parents[1]/'configs/pipeline.json'
        class Detector:
            def __init__(self,*args,**kwargs):pass
            def predict(self,image):return [Detection('player',.9,(80,50,120,150)),Detection('hoop',.9,(100,20,130,30))]
        with patch.object(chart,'check_model',return_value={}),patch.object(chart.pipeline,'YOLODetector',Detector):
            short=chart.run_analysis(self.root,self.video,model,config,max_frames=300,progress=lambda _:None)
            full=chart.run_analysis(self.root,self.video,model,config,progress=lambda _:None)
        self.assertEqual(short.metadata['frames'],300)
        self.assertEqual(full.metadata['frames'],350)
        self.assertEqual(full.observations[-1]['frame'],349)
        self.assertFalse(full.reused)

    def test_workflow_rejects_scope_changes_and_records_interruption(self):
        run=workflow.WorkflowRun(self.root,self.video,20,emit=lambda message:None)
        with self.assertRaisesRegex(ValueError,'stale'):
            with run.stage('test',self.video,10):pass
        with self.assertRaises(KeyboardInterrupt):
            with run.stage('test',self.video,20):raise KeyboardInterrupt()
        saved=json.loads((run.directory/'run.json').read_text())
        self.assertEqual(saved['status'],'interrupted')
        self.assertEqual(saved['selected_frames'],20)

    def test_resource_failure_never_reduces_scope_or_runs_stage(self):
        run=workflow.WorkflowRun(self.root,self.video,20,emit=lambda message:None)
        with patch.object(workflow,'storage_status',return_value={'enough':False}):
            with self.assertRaisesRegex(OSError,'no automatic truncation'):
                with run.stage('long_video',self.video,20):self.fail('Body must not run')
        self.assertEqual(run.state['selected_frames'],20)
        self.assertEqual(run.state['stages']['long_video']['status'],'failed')

    def test_atomic_metadata_keeps_previous_complete_file_on_failure(self):
        path=self.root/'metadata.json'
        chart.json_write(path,dict(complete=True))
        with self.assertRaises(ValueError):chart.json_write(path,dict(value=float('nan')))
        self.assertEqual(json.loads(path.read_text()),{'complete':True})
        self.assertEqual(list(self.root.glob('*.tmp')),[])

    def test_renderer_rejects_short_timeline_and_foreign_video(self):
        self.make_video()
        timeline,_=players.map_players(self.video,[],{},10)
        with self.assertRaisesRegex(ValueError,'shorter playback'):
            rendering.prepare_export(self.root,self.video,timeline,[],frame_count=20)
        timeline[0]['video_sha256']='foreign'
        with self.assertRaisesRegex(ValueError,'another video'):
            rendering.prepare_export(self.root,self.video,timeline,[])

    def test_short_proxy_cannot_masquerade_as_complete(self):
        self.make_video(4)
        short=rendering.ensure_proxy(self.root,self.video,2,progress=lambda message:None)
        target=short.with_name('frames_0_3.mp4')
        target.write_bytes(short.read_bytes())
        # Even mutually consistent sidecar hashes cannot hide the actual 2-frame container.
        chart.json_write(target.with_suffix('.json'),dict(source_sha256=self.video.sha256,
            sha256=chart.pipeline.sha256(target),frames=4,fps=self.video.fps))
        complete=rendering.ensure_proxy(self.root,self.video,4,progress=lambda message:None)
        rendering.validate_rendered_video(complete,4,30.,960,540)


if __name__=='__main__':unittest.main()
