"""Controlled adapter fixtures; these are not detector accuracy measurements."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch, Mock
from types import SimpleNamespace
import json
import unittest

import cv2
import numpy as np

from courtvision import basic_detector as basic, shot_chart as chart, camera_alignment as camera
from courtvision.core import Detection, ALIASES, BallTracker

ROOT = Path(__file__).resolve().parents[1]


class FixtureDetector:
    original_names = {0: "person", 32: "sports ball"}

    def __init__(self, model, confidence, image_size, device):
        self.frame = 0
        self.retry = image_size == 1280

    def predict(self, image):
        if self.retry:
            return [Detection("ball", .9, (118,88,122,92))]
        f = self.frame
        self.frame += 1
        y = [180,170,160,150,140,130,120,110,90,80,90,100,115,130,145,160,170,180,190,200][f]
        players = [Detection("player", .9, (80,130,120,230))]
        return players if f == 10 else players + [Detection("ball", .9, (118,y-2,122,y+2))]


class BasicDetectorTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.model = self.root/"fixture.pt"
        self.model.write_bytes(b"controlled fixture, not a trained checkpoint")
        self.path = self.root/"fixture.avi"
        self.config = ROOT/"configs/scoring_candidate_v1.json"

    def tearDown(self):
        self.temp.cleanup()

    def video(self, count=20, motion=False, cut=None):
        rng = np.random.default_rng(12)
        base = rng.integers(0,256,(240,320,3),dtype=np.uint8)
        writer = cv2.VideoWriter(str(self.path),cv2.VideoWriter_fourcc(*"MJPG"),30.,(320,240))
        self.assertTrue(writer.isOpened())
        for f in range(count):
            image = cv2.warpAffine(base,np.float32([[1,0,f],[0,1,0]]),(320,240)) if motion else base
            if cut is not None and f >= cut:
                image = np.zeros_like(base)
            writer.write(image)
        writer.release()
        return chart.inspect_video(self.path)

    def reference(self, video, **kwargs):
        ref = basic.make_hoop_reference(video,[100,100,140,110], **kwargs)
        return {**ref,"confirmed":True,"fixed_confirmed":True}

    def run_fixture(self, video, reference, **kwargs):
        kwargs.setdefault("basic_ball_crops",False)
        with patch.object(basic,"BasicDetector",FixtureDetector):
            return chart.run_analysis(self.root,video,self.model,self.config,detector_mode="basic_demo",
                hoop_references=[reference],max_frames=20,progress=lambda _:None,**kwargs)

    def test_coco_aliases_are_local_and_custom_validation_stays_strict(self):
        class FakeYOLO:
            names = {0:"person",32:"sports ball"}
            task = "detect"
            def __init__(self,*args):
                pass
        config = chart.load_config(self.config)
        with patch("ultralytics.YOLO",FakeYOLO):
            detector = basic.BasicDetector(self.model)
            self.assertEqual(detector.names,{0:"player",32:"ball"})
            self.assertEqual(detector.options["classes"],[0,32])
            with self.assertRaisesRegex(ValueError,"missing classes"):
                chart.check_model(self.model,config)
        self.assertNotIn("sports ball",ALIASES)

    def test_reference_confirmation_bounds_identity_persistence(self):
        video = self.video()
        ref = basic.make_hoop_reference(video,[100,100,140,110],0,mode="fixed")
        with self.assertRaisesRegex(ValueError,"confirmation"):
            basic.save_hoop_reference(self.root,video,ref,confirmed=True)
        saved = basic.save_hoop_reference(self.root,video,ref,confirmed=True,fixed_confirmed=True)
        self.assertEqual(basic.load_hoop_reference(saved["path"],video),saved)
        self.assertEqual(len(basic.discover_hoops(self.root,video)),1)
        self.assertTrue((Path(saved["path"]).parent/"reference.png").is_file())
        with self.assertRaisesRegex(ValueError,"different video"):
            basic.load_hoop_reference(saved["path"],replace(video,sha256="wrong"))
        for box in ([100,100,99,110],[0,0,400,200],[0,float('nan'),20,30]):
            with self.assertRaises(ValueError):
                basic.make_hoop_reference(video,box)
        with self.assertRaises(ValueError):
            basic.make_hoop_reference(video,[0,0,30,20],3,start_frame=4)

    def test_scaled_desktop_roi_returns_original_coordinates(self):
        video = replace(self.video(),width=3200,height=2400)
        with patch.object(chart,"read_frame",return_value=np.zeros((2400,3200,3),np.uint8)), \
             patch.object(cv2,"selectROI",return_value=(100,100,60,20)), \
             patch.object(cv2,"destroyWindow"):
            box = basic.select_hoop(video,0)
        np.testing.assert_allclose(box,[100*3200/1133,100*2400/850,160*3200/1133,120*2400/850])

    def test_tracking_both_directions_frame_zero_and_segment_coverage(self):
        video = self.video(motion=True)
        ref = basic.make_hoop_reference(video,[110,100,150,110],10)
        ref["confirmed"] = True
        tracks = basic.track_hoops(video,[ref],20,progress=lambda _:None)
        self.assertTrue(all(r["valid"] for r in tracks.values()),tracks)
        np.testing.assert_allclose(tracks[0]["box"],[100,100,140,110],atol=1)
        np.testing.assert_allclose(tracks[19]["box"],[119,100,159,110],atol=1)
        limited = {**ref,"start_frame":5,"end_frame":15}
        tracks = basic.track_hoops(video,[limited],20,progress=lambda _:None)
        self.assertFalse(tracks[0]["valid"])
        self.assertFalse(tracks[19]["valid"])

    def test_camera_cut_stops_and_new_reference_segment_can_resume(self):
        video = self.video(cut=8)
        ref = self.reference(video)
        tracks = basic.track_hoops(video,[ref],20,progress=lambda _:None)
        self.assertTrue(tracks[7]["valid"])
        self.assertFalse(tracks[8]["valid"])
        self.assertNotIn("box",tracks[19])
        later = self.reference(video,reference_frame=8,start_frame=8,mode="fixed")
        tracks = basic.track_hoops(video,[{**ref,"end_frame":7},later],20,progress=lambda _:None)
        self.assertTrue(all(r["valid"] for r in tracks.values()))

    def test_invalid_hoop_prevents_scoring_and_stale_hoop_hold(self):
        video = self.video(cut=8)
        with patch.object(chart.pipeline,"analyze_video") as replay:
            with self.assertRaisesRegex(ValueError,"No reliable hoop"):
                self.run_fixture(video,self.reference(video))
            replay.assert_not_called()

    def test_abrupt_reference_jump_is_not_smoothed_into_a_valid_hoop(self):
        video = self.video()
        early = self.reference(video,mode="fixed",end_frame=9)
        later = self.reference(video,mode="fixed",reference_frame=10,start_frame=10)
        later["box"] = [200,100,240,110]
        tracks = basic.track_hoops(video,[early,later],20,progress=lambda _:None)
        self.assertFalse(tracks[10]["valid"])
        self.assertIn("discontinuous",tracks[10]["reason"])

    def test_custom_backboard_patch_validation_and_overlay(self):
        import matplotlib.pyplot as plt
        video = self.video()
        ref = basic.make_hoop_reference(video,[100,100,140,110],tracking_box=[90,30,160,90])
        self.assertEqual(ref["tracking_box"],[90,30,160,90])
        fig = basic.hoop_figure(video,ref)
        self.assertEqual(len(fig.axes[0].patches),2)
        plt.close(fig)
        with self.assertRaisesRegex(ValueError,"tracking box"):
            basic.make_hoop_reference(video,[100,100,140,110],tracking_box=[0,0,1000,50])

    def test_real_pipeline_retry_schema_mapping_and_exports_with_mock_detections(self):
        video = self.video()
        ref = self.reference(video,mode="fixed")
        result = self.run_fixture(video,ref)
        self.assertEqual(result.metadata["detector_mode"],"basic_demo")
        self.assertEqual(result.metadata["config"],chart.load_config(self.config))
        self.assertEqual(result.metadata["scoring_mode"],"rebound_review")
        self.assertGreater(result.metadata["retry_frames"],0)
        self.assertEqual(result.metadata["retry_new_inference_frames"],0)
        self.assertFalse(result.observations[10]["interpolated"])
        self.assertGreater(result.observations[10]["confidence"],0)
        self.assertGreater(len(result.shots),0)
        self.assertTrue(all(s["outcome_source"] == "geometric_prediction" for s in result.shots))
        self.assertEqual(result.observations[0]["frame"],0)
        cached = self.run_fixture(video,ref)
        self.assertTrue(cached.reused)
        self.assertEqual(cached.shots,result.shots)
        cal = camera.make_calibration(video,[[70,239],[90,70],[230,70],[250,239]],0)
        cal.metadata["verified"] = True
        associated = chart.associate_shots(result)
        targets = {r["location_frame"] for r in associated if r["location_frame"] is not None}
        alignments = camera.align_video(video,[cal],targets,result.observations,progress=lambda _:None)
        rows = chart.map_shots(associated,video,alignments)
        # This retry fixture has an abrupt, piecewise-linear ball reversal.
        # Scoring still runs, but the stricter release check must not force a
        # shooter from mere proximity to that inconsistent flight.
        self.assertTrue(all(r["mapping_status"] == "excluded" for r in rows),rows)
        self.assertEqual(rows[0]["exclusion_reason"], "release_flight_inconsistent")
        folder,summary = chart.export_results(self.root,video,result,rows,alignments)
        self.assertEqual(summary["shots_mapped"],0)
        for name in ("shot_chart.png","mapped_shots.csv","run_summary.json"):
            self.assertTrue((folder/name).is_file())
        self.assertEqual(summary["pipeline_metadata"]["detector_mode"],"basic_demo")
        with self.assertRaisesRegex(ValueError,"detector mode"):
            chart.load_analysis(result.directory,video,chart.pipeline.sha256(self.model),result.metadata["config"],20)
        with self.assertRaisesRegex(ValueError,"hoop references"):
            self.run_fixture(video,{**ref,"box":[90,100,140,110]},cache_directory=result.directory)
        with (result.directory/f"{video.path.stem}_detections.csv").open("a") as handle:
            handle.write("\n")
        with self.assertRaisesRegex(ValueError,"artifacts changed"):
            self.run_fixture(video,ref,cache_directory=result.directory)

    def test_partial_scope_is_explicit_and_full_reuse_is_rejected(self):
        video = self.video(count=30)
        ref = self.reference(video,mode="fixed")
        result = self.run_fixture(video,ref)
        sidecar = json.loads((result.directory.parent/f"{video.path.stem}_summary.json").read_text())
        self.assertEqual(sidecar["frames"],30)
        self.assertEqual(sidecar["processed_frames"],20)
        self.assertFalse(sidecar["complete_video"])
        self.assertEqual(result.metadata["frames"],20)
        with patch.object(basic,"BasicDetector",FixtureDetector), self.assertRaisesRegex(ValueError,"frame scope"):
            chart.run_analysis(self.root,video,self.model,self.config,detector_mode="basic_demo",
                hoop_references=[ref],max_frames=None,cache_directory=result.directory,progress=lambda _:None)

    def test_cache_only_mode_rejects_shorter_cache_without_running_scoring(self):
        video = self.video(count=30)
        ref = self.reference(video, mode="fixed")
        original = self.run_fixture(video, ref)
        with patch.object(FixtureDetector, "predict", side_effect=AssertionError("Unexpected inference")):
            reused = self.run_fixture(video, ref, run_if_missing=False)
            self.assertTrue(reused.reused)
            self.assertEqual(reused.directory, original.directory)
            with patch.object(basic, "BasicDetector", FixtureDetector), \
                    patch.object(basic.pipeline, "analyze_video") as scorer:
                with self.assertRaisesRegex(ValueError, "No verified complete scoring cache.*0-29"):
                    chart.run_analysis(self.root, video, self.model, self.config,
                        detector_mode="basic_demo", hoop_references=[ref], max_frames=30,
                        basic_ball_crops=False, run_if_missing=False, progress=lambda _: None)
                scorer.assert_not_called()

    def test_reference_selection_does_not_extend_300_frames_to_1800(self):
        video = chart.VideoInfo(self.path, 30., 2000, 320, 240, "fixture_hash")
        old = self.reference(video, mode="fixed", end_frame=299)
        first = self.reference(video, mode="tracked", end_frame=1499)
        second = self.reference(video, mode="tracked", reference_frame=1500,
                                start_frame=1500, end_frame=1799)
        folder = self.root / "outputs/integration/hoops" / video.sha256[:16]
        for index, ref in enumerate([old, first, second]):
            path = folder / str(index) / "hoop.json"
            path.parent.mkdir(parents=True)
            chart.json_write(path, ref)
        with self.assertRaisesRegex(ValueError, "frame 300 of 0-1799"):
            basic.select_hoop_references(self.root, video, 1800, paths=[folder/"0/hoop.json"])
        selected = basic.select_hoop_references(self.root, video, 1800)
        self.assertEqual({r["reference_id"] for r in selected},
                         {first["reference_id"], second["reference_id"]})
        self.assertEqual(old["end_frame"], 299)
        with self.assertRaisesRegex(ValueError, "frame 1800"):
            basic.select_hoop_references(self.root, video, 1801)

    def test_zero_ball_is_reported_without_fabricated_events(self):
        video = self.video()
        with patch.object(FixtureDetector,"predict",return_value=[Detection("player",.9,(80,130,120,230))]):
            result = self.run_fixture(video,self.reference(video,mode="fixed"))
        self.assertEqual(result.shots,[])
        diagnostics = json.loads((result.directory/"basic_diagnostics.json").read_text())
        self.assertEqual(diagnostics["zero_event_reason"],"no_sports_ball_detections")
        self.assertEqual(diagnostics["base_detection_counts"],{"player":20})


    def test_crop_native_coordinates_are_offset_once_without_changing_full_frame_options(self):
        class Tensor:
            def __init__(self,value): self.value=value
            def cpu(self): return self
            def tolist(self): return self.value
        detector = basic.BasicDetector.__new__(basic.BasicDetector)
        detector.names = {0:"player",32:"ball"}
        detector.options = dict(conf=.1,imgsz=960,classes=[0,32],device="cpu",verbose=False)
        boxes = SimpleNamespace(xyxy=Tensor([[10,5,30,25]]),conf=Tensor([.8]),cls=Tensor([32]))
        detector.model = Mock()
        detector.model.predict.return_value = [SimpleNamespace(boxes=boxes)]
        ds = detector.predict_crop(np.zeros((200,300,3),np.uint8),[80,50,160,110],confidence=.25,image_size=1280)
        self.assertEqual(ds[0].xyxy,(90,55,110,75))
        call = detector.model.predict.call_args.kwargs
        self.assertEqual(call["source"].shape,(60,80,3))
        self.assertEqual(call["imgsz"],1280)
        self.assertEqual(detector.options["conf"],.1)
        self.assertEqual(detector.options["imgsz"],960)

    def test_crop_regions_are_clipped_and_include_hoop_player_and_recent_ball(self):
        recovery = basic.BallCropRecovery(Mock())
        image = np.zeros((600,800,3),np.uint8)
        players = [Detection("player",.9,(400,250,500,590))]
        last = SimpleNamespace(frame=9,x=650,y=200)
        regions = recovery.regions(image,[20,30,120,60],players,last,10,6)
        self.assertEqual({r["source"] for r in regions},{"hoop","recent_ball","player_0"})
        for r in regions:
            x1,y1,x2,y2 = r["box"]
            self.assertTrue(0<=x1<x2<=800 and 0<=y1<y2<=600)

    def test_crop_deduplication_and_tracker_state_preservation(self):
        detector = Mock()
        ball = Detection("ball",.8,(430,150,465,185))
        detector.predict_crop.return_value = [ball]
        recovery = basic.BallCropRecovery(detector)
        player = Detection("player",.9,(600,350,750,850))
        tracker = BallTracker(max_gap=6)
        image = np.zeros((1000,1000,3),np.uint8)
        output = recovery.apply(0,image,[player],[400,200,500,230],tracker)
        self.assertEqual(sum(d.label=="ball" for d in output),1)
        self.assertTrue(any(c["rejection"]=="duplicate" for c in recovery.log[-1]["candidates"]))
        self.assertEqual(tracker.frame,-1)
        self.assertIsNone(tracker.last)
        original = Detection("ball",.15,ball.xyxy)
        output = recovery.apply(0,image,[player,original],[400,200,500,230],tracker)
        self.assertEqual([d for d in output if d.label=="ball"],[original])

    def test_crop_filters_rim_player_and_truncated_boxes_but_allows_ball_over_rim(self):
        recovery = basic.BallCropRecovery(Mock())
        region = dict(box=[0,0,1000,1000])
        hoop = [400,200,600,240]
        player = Detection("player",.9,(700,400,900,650))
        for box,reason in [([400,200,600,240],"noncompact_box"),
                           ([700,400,900,650],"player_sized_box"),
                           ([0,300,40,340],"crop_boundary_truncation")]:
            self.assertEqual(recovery._rejection(Detection("ball",.9,tuple(box)),region,hoop,[player],(1000,1000,3)),reason)
        ball = Detection("ball",.8,(405,180,465,240))
        self.assertEqual(recovery._rejection(ball,region,hoop,[player],(1000,1000,3)),"")

    def test_crop_skip_and_empty_inference_never_manufacture_ball(self):
        detector = Mock();detector.predict_crop.return_value=[]
        recovery = basic.BallCropRecovery(detector)
        image = np.zeros((500,600,3),np.uint8);tracker=BallTracker(max_gap=6)
        ball = Detection("ball",.9,(200,100,220,120))
        self.assertEqual(recovery.apply(0,image,[ball],[180,200,280,230],tracker),[ball])
        detector.predict_crop.assert_not_called()
        self.assertEqual(recovery.apply(0,image,[],[180,200,280,230],tracker),[])
        self.assertEqual(recovery.log[-1]["added"],[])

    def test_continuity_counts_real_observations_and_inclusive_missing_ranges(self):
        result = basic.ball_continuity([0,1,5,6,7,9],12)
        self.assertEqual(result["observed_frames"],6)
        self.assertEqual(result["longest_observed_run"],3)
        self.assertEqual(result["longest_missing_run"],3)
        self.assertEqual(result["missing_ranges"],[[2,4],[8,8],[10,11]])

    def test_enabled_crops_are_replayed_through_original_pipeline_and_cache_checked(self):
        video = self.video()
        ref = self.reference(video,mode="fixed")
        with patch.object(FixtureDetector,"predict_crop",return_value=[],create=True):
            result = self.run_fixture(video,ref,basic_ball_crops=True)
            self.assertGreater(result.metadata["basic_demo"]["adapter_crop_inference_calls"],0)
            self.assertTrue((result.directory/"ball_crop_detections.json").is_file())
            cached = self.run_fixture(video,ref,basic_ball_crops=True,cache_directory=result.directory)
            self.assertTrue(cached.reused)
            with self.assertRaisesRegex(ValueError,"adapter version"):
                self.run_fixture(video,ref,basic_ball_crops=False,cache_directory=result.directory)
            with (result.directory/"ball_crop_detections.json").open("a") as handle:
                handle.write("\n")
            with self.assertRaisesRegex(ValueError,"artifacts changed"):
                self.run_fixture(video,ref,basic_ball_crops=True,cache_directory=result.directory)

    def test_positive_crop_observation_reaches_original_tracker_and_scorer(self):
        video = self.video()
        recovered = Detection("ball",.9,(118,88,122,92))
        with patch.object(FixtureDetector,"predict_crop",return_value=[recovered],create=True):
            result = self.run_fixture(video,self.reference(video,mode="fixed"),basic_ball_crops=True)
        diagnostics = json.loads((result.directory/"basic_diagnostics.json").read_text())
        self.assertEqual(diagnostics["crop_added_ball_frames"],[10])
        self.assertEqual(result.observations[10]["ball_y"],90)
        self.assertFalse(result.observations[10]["interpolated"])
        self.assertEqual(result.metadata["retry_frames"],0)
        self.assertGreater(len(result.shots),0)
        self.assertEqual(result.metadata["config"],chart.load_config(self.config))


if __name__ == "__main__":
    unittest.main()
