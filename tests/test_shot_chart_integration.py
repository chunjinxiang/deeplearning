"""Controlled fixtures test integration behavior, not model or basketball accuracy."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import unittest

import cv2
import numpy as np

from courtvision import camera_alignment as camera
from courtvision import shot_chart as chart
from courtvision.core import Detection

ROOT = Path(__file__).resolve().parents[1]


def observation(frame, players=None, ball="flight"):
    # A held ball alone is deliberately insufficient association evidence.
    if ball == "flight":
        t = frame-5
        ball = (100, 70 if t < 0 else 50-8*t+.3*t*t)
    return dict(frame=frame, time_seconds=frame/30, ball_x=ball[0], ball_y=ball[1],
                confidence=.9, interpolated=False, hoop=[90, 20, 110, 30],
                players=players if players is not None else [dict(xyxy=[80, 50, 120, 150], confidence=.9)])


def shot(outcome="made"):
    return dict(shot_id="fixture_001", start_frame=5, end_frame=15, release_frame=5,
                geometric_start_frame=12,
                attempt_evidence="observed_ascent", partial_arc=False,
                outcome=outcome, outcome_source="geometric_prediction")


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.video = chart.VideoInfo(self.root / "test.avi", 30., 40, 320, 240, "video_hash")

    def tearDown(self):
        self.temp.cleanup()

    def make_video(self, count=40, motion=False):
        writer = cv2.VideoWriter(str(self.video.path), cv2.VideoWriter_fourcc(*"MJPG"), 30., (320,240))
        self.assertTrue(writer.isOpened())
        rng = np.random.default_rng(8)
        base = rng.integers(0, 256, (240,320,3), dtype=np.uint8)
        try:
            for i in range(count):
                frame = cv2.warpAffine(base, np.float32([[1,0,i*.2],[0,1,i*.1]]), (320,240)) if motion else base
                writer.write(frame)
        finally:
            writer.release()
        self.video = chart.inspect_video(self.video.path)
        return self.video

    def analysis(self, shots=None):
        config = chart.load_config(ROOT / "configs/pipeline.json")
        rows = [observation(i) for i in range(40)]
        metadata = dict(hashes={"video": self.video.sha256, "model": "model_hash"},
                        config=config, image_size=[320,240], fps=30., frames=40)
        return chart.Analysis([shot()] if shots is None else shots, rows, metadata, self.root)

    def calibration(self, reference=10, **kwargs):
        points = [[70,210],[90,70],[230,70],[250,210]]
        return camera.make_calibration(self.video, points, reference, **kwargs)

    def test_video_decode_metadata_and_bad_files(self):
        self.make_video()
        self.assertEqual(self.video.frames, 40)
        self.assertEqual(chart.read_frame(self.video, 0).shape, (240,320,3))
        self.assertEqual(chart.read_frame(self.video, 39).shape, (240,320,3))
        with self.assertRaises(ValueError):
            chart.read_frame(self.video, 40)
        with self.assertRaises(FileNotFoundError):
            chart.inspect_video(self.root / "missing.mp4")
        bad = self.root / "bad.mp4"
        bad.write_bytes(b"not a video")
        with self.assertRaises(ValueError):
            chart.inspect_video(bad)


    def test_config_and_missing_model(self):
        config = chart.load_config(ROOT / "configs/scoring_candidate_v1.json")
        self.assertEqual(config["scoring"], "rebound_review")
        with self.assertRaisesRegex(FileNotFoundError, "checkpoint"):
            chart.check_model(self.root / "missing.pt", config)
        with self.assertRaisesRegex(ValueError, "direct analyze_video"):
            chart.load_config(ROOT / "configs/practice_candidate_v2.json")

    def test_incompatible_model_error_propagates(self):
        model = self.root / "generic.pt"
        model.write_bytes(b"test fixture; not a checkpoint")
        with patch.object(chart, "YOLODetector", side_effect=ValueError("missing classes ball hoop")):
            with self.assertRaisesRegex(ValueError, "ball hoop"):
                chart.check_model(model, chart.load_config(ROOT / "configs/pipeline.json"))

    def test_actual_pipeline_schema_validation(self):
        analysis = self.analysis()
        chart.validate_outputs(analysis.shots, analysis.observations, analysis.metadata, self.video,
                               "model_hash", analysis.metadata["config"], None)
        for change in [dict(frames=20), dict(image_size=[640,480]), dict(hashes={"video":"wrong","model":"model_hash"})]:
            with self.assertRaises(ValueError):
                chart.validate_outputs(analysis.shots, analysis.observations, {**analysis.metadata, **change},
                                       self.video, "model_hash", analysis.metadata["config"], None)
        with self.assertRaises(ValueError):
            chart.validate_outputs(analysis.shots, analysis.observations[1:], analysis.metadata,
                                   self.video, "model_hash", analysis.metadata["config"], None)
        with self.assertRaisesRegex(ValueError, "human"):
            chart.validate_outputs([{**shot(), "outcome_source":"human"}], analysis.observations,
                                   analysis.metadata, self.video, "model_hash", analysis.metadata["config"], None)

    def test_cache_roundtrip_scope_config_and_missing_files(self):
        analysis = self.analysis()
        for name, value in [("shots", analysis.shots), ("observations", analysis.observations), ("metadata", analysis.metadata)]:
            chart.json_write(self.root / (name+".json"), value)
        loaded = chart.load_analysis(self.root, self.video, "model_hash", analysis.metadata["config"])
        self.assertTrue(loaded.reused)
        with self.assertRaises(ValueError):
            chart.load_analysis(self.root, self.video, "model_hash", analysis.metadata["config"], 20)
        with self.assertRaises(ValueError):
            chart.load_analysis(self.root, self.video, "model_hash", {**analysis.metadata["config"], "scoring":"rebound_review"})
        with self.assertRaises(FileNotFoundError):
            chart.load_analysis(self.root / "absent", self.video, "model_hash", analysis.metadata["config"])

    def test_1800_frame_cache_cannot_be_faked_by_updating_300_frame_metadata(self):
        video = replace(self.video, frames=2000)
        analysis = self.analysis()
        analysis.observations = [observation(i) for i in range(300)]
        analysis.metadata["frames"] = 1800
        with self.assertRaisesRegex(ValueError, "every processed frame"):
            chart.validate_outputs(analysis.shots, analysis.observations, analysis.metadata,
                                   video, "model_hash", analysis.metadata["config"], 1800)

    def test_custom_cache_only_mode_does_not_start_inference(self):
        self.make_video()
        model = self.root / "model.pt"
        model.write_bytes(b"controlled fixture, not a checkpoint")
        with patch.object(chart, "check_model", return_value={}), \
                patch.object(chart.pipeline, "analyze_video") as scorer:
            with self.assertRaisesRegex(ValueError, "No verified complete scoring cache.*0-39"):
                chart.run_analysis(self.root, self.video, model, ROOT/"configs/pipeline.json",
                                   max_frames=40, run_if_missing=False, progress=lambda _: None)
            scorer.assert_not_called()

    def test_homography_roundtrip_and_confirmation(self):
        self.make_video()
        cal = self.calibration()
        mapped = np.array([chart.image_to_court(x,y,cal.H) for x,y in cal.metadata["source_points"]])
        np.testing.assert_allclose(mapped, camera.canonical_paint(), atol=1e-5)
        with self.assertRaisesRegex(ValueError, "confirmation"):
            camera.save_reviewed_calibration(self.root, self.video, cal)
        saved = camera.save_reviewed_calibration(self.root, self.video, cal, confirmed=True)
        loaded = camera.load_reviewed_calibration(saved.metadata["matrix_path"], self.video)
        np.testing.assert_array_equal(saved.H, loaded.H)
        with self.assertRaises(ValueError):
            camera.load_reviewed_calibration(saved.metadata["matrix_path"], replace(self.video, sha256="other"))
        with self.assertRaises(ValueError):
            camera.make_calibration(self.video, [[0,0]]*4, 10)
        with self.assertRaisesRegex(ValueError, "one verified"):
            camera.make_calibration(self.video, cal.metadata["source_points"], 10, court_view="full_court")

    def test_legacy_is_not_automatically_verified(self):
        self.make_video()
        cal = self.calibration()
        old_path = self.root / "old.npy"
        camera.save_calibration(old_path, cal.H, cal.metadata)
        imported = camera.legacy_candidate(self.root, old_path, self.video)
        self.assertFalse(imported.metadata["verified"])
        with self.assertRaises(ValueError):
            camera.validate_for_video(imported, self.video)
        with self.assertRaises(ValueError):
            camera.legacy_candidate(self.root, old_path, replace(self.video, path=self.root/"other.avi"))

    def test_single_shooter_needs_multiple_observed_frames(self):
        rows = [observation(i) for i in range(20)]
        result = chart.associate_shooter(shot(), rows)
        self.assertEqual(result["shooter_status"], "associated_estimate")
        self.assertEqual((result["foot_x"], result["foot_y"]), (100,150))
        self.assertEqual(result["location_frame"], 5)
        result = chart.associate_shooter(shot(), [observation(5)])
        self.assertEqual(result["shooter_status"], "unknown_shooter")
        for row in rows:
            row["interpolated"] = True
        self.assertEqual(chart.associate_shooter(shot(), rows)["shooter_status"], "unknown_shooter")

    def test_multiple_players_ambiguity_and_missing_ball(self):
        ambiguous = [dict(xyxy=[80,50,120,150],confidence=.9), dict(xyxy=[85,50,125,150],confidence=.9)]
        rows = [observation(i, ambiguous) for i in range(20)]
        self.assertEqual(chart.associate_shooter(shot(), rows)["shooter_status"], "unknown_shooter")
        separated = [dict(xyxy=[80,50,120,150],confidence=.9), dict(xyxy=[230,50,270,150],confidence=.9)]
        rows = [observation(i, separated) for i in range(20)]
        self.assertEqual(chart.associate_shooter(shot(), rows)["shooter_status"], "associated_estimate")
        rows = [observation(i, ball=(None,None)) for i in range(20)]
        self.assertEqual(chart.associate_shooter(shot(), rows)["shooter_status"], "unknown_shooter")
        self.assertEqual(chart.associate_shooter({**shot(), "partial_arc": True, "release_frame":None}, rows)["shooter_status"], "unknown_shooter")

    def test_manual_location_keeps_prediction(self):
        analysis = self.analysis([{**shot("miss"), "partial_arc":True}])
        rows = chart.associate_shots(analysis, {"fixture_001":dict(frame=5,x=100,y=150,confirmed=True)})
        self.assertEqual(rows[0]["outcome"], "miss")
        self.assertEqual(rows[0]["shooter_status"], "manual_confirmed")
        with self.assertRaises(ValueError):
            chart.associate_shots(analysis, {"fixture_001":dict(frame=5,x=100,y=150,confirmed=False)})

    def test_mapping_exclusions_normalization_and_unknown_outcome(self):
        analysis = self.analysis([shot("miss")])
        associations = chart.associate_shots(analysis)
        associations.append({**associations[0], "outcome":"unknown", "shot_id":"fixture_002"})
        cal = self.calibration()
        aligned = {5:dict(H=cal.H.tolist(),valid=True,status="fixture",calibration_id="test")}
        mapped = chart.map_shots(associations, self.video, aligned)
        self.assertEqual([r["predicted_outcome"] for r in mapped], ["missed","unknown"])
        self.assertTrue(all(r["mapping_status"] == "mapped" for r in mapped))
        missing = chart.map_shots(associations, self.video, {})
        self.assertEqual(missing[0]["exclusion_reason"], "no_verified_homography")
        self.assertIsNone(missing[0]["court_x"])
        outside = chart.map_shots([{**associations[0], "foot_x":-1}], self.video, aligned)
        self.assertEqual(outside[0]["mapping_status"], "excluded")

    def test_empty_shots_chart_and_exports(self):
        self.make_video()
        analysis = self.analysis([])
        folder, summary = chart.export_results(self.root, self.video, analysis, [], {})
        self.assertEqual(summary["shots_predicted"], 0)
        self.assertTrue((folder/"shot_chart.png").stat().st_size > 1000)
        self.assertEqual((folder/"mapped_shots.csv").read_text().strip().split(","), chart.CSV_FIELDS)
        again, _ = chart.export_results(self.root, self.video, analysis, [], {})
        self.assertNotEqual(folder, again)

    def test_made_missed_unknown_chart_has_separate_markers(self):
        import matplotlib.pyplot as plt
        rows = [dict(shot_id=str(i), predicted_outcome=outcome, mapping_status="mapped", court_x=3+i, court_y=4)
                for i,outcome in enumerate(["made","missed","unknown"])]
        fig = chart.draw_shot_chart(rows)
        labels = [x.get_text() for x in fig.axes[0].get_legend().texts]
        self.assertEqual(labels, ["Made (1)","Missed (1)","Unknown (1)"])
        self.assertEqual(len(fig.axes[0].collections), 4)
        plt.close(fig)

    def test_bidirectional_dynamic_alignment_including_frame_zero(self):
        self.make_video(count=40, motion=True)
        cal = self.calibration(reference=20)
        cal.metadata["verified"] = True
        records = camera.align_video(self.video, [cal], [0,20,39], step=5, refresh_every=2, progress=lambda _:None)
        self.assertTrue(all(r["valid"] for r in records.values()), records)
        S = np.array([[1,0,-4],[0,1,-2],[0,0,1.]])
        expected = cal.H @ np.linalg.inv(S)
        source = np.array(cal.metadata["source_points"])
        np.testing.assert_allclose(camera._project(source, np.array(records[0]["H"])),
                                   camera._project(source, expected), atol=.15)

    def test_blank_alignment_and_cut_are_rejected(self):
        blank = np.zeros((240,320),np.uint8)
        mask = np.full_like(blank,255)
        with self.assertRaises(ValueError):
            camera.estimate_motion(blank,blank,mask,mask)
        rng = np.random.default_rng(12)
        a,b = [rng.integers(0,256,(240,320),dtype=np.uint8) for _ in range(2)]
        with self.assertRaises(ValueError):
            camera.estimate_motion(a,b,mask,mask)

    def test_failure_never_becomes_identity_and_fixed_requires_confirmation(self):
        self.make_video()
        cal = self.calibration(reference=10, start_frame=5, end_frame=20)
        cal.metadata["verified"] = True
        with patch.object(camera,"estimate_motion",side_effect=ValueError("cut")):
            records = camera.align_video(self.video,[cal],[0,5,10,20],progress=lambda _:None)
        self.assertFalse(records[0]["valid"])
        self.assertFalse(records[5]["valid"])
        self.assertNotIn("H",records[5])
        self.assertTrue(records[10]["valid"])
        with self.assertRaises(ValueError):
            camera.align_video(self.video,[cal],[10],mode="fixed")
        fixed = camera.align_video(self.video,[cal],[0,10,20],mode="fixed",fixed_confirmed=True)
        self.assertFalse(fixed[0]["valid"])
        self.assertEqual(fixed[10]["status"],"fixed_user_confirmed")

    def test_actual_analyze_video_called_with_controlled_detector(self):
        self.make_video(count=20)
        model = self.root / "fixture.pt"
        model.write_bytes(b"controlled detector fixture, not a trained model")
        class FixtureDetector:
            def __init__(self, *args, **kwargs):
                self.frame = 0
            def predict(self, frame):
                self.frame += 1
                y = 80 + 1.2*(self.frame-1-9)**2
                return [Detection("ball",.9,(118,y-2,122,y+2)), Detection("hoop",.9,(100,100,140,110)),
                        Detection("player",.9,(80,130,120,230))]
        with patch.object(chart,"check_model",return_value={0:"ball",1:"hoop",2:"player"}), \
             patch.object(chart.pipeline,"YOLODetector",FixtureDetector):
            result = chart.run_analysis(self.root,self.video,model,ROOT/"configs/pipeline.json",
                                        max_frames=20,progress=lambda _:None)
            self.assertEqual(len(result.observations),20)
            self.assertEqual(result.observations[0]["frame"],0)
            self.assertGreater(len(result.shots),0)
            self.assertTrue(all(s["outcome_source"] == "geometric_prediction" for s in result.shots))
            cached = chart.run_analysis(self.root,self.video,model,ROOT/"configs/pipeline.json",
                                        max_frames=20,progress=lambda _:None)
            self.assertTrue(cached.reused)
            self.assertEqual(cached.shots,result.shots)
        cal = camera.make_calibration(self.video, [[70,239],[90,70],[230,70],[250,239]], 10)
        cal.metadata["verified"] = True
        associated = chart.associate_shots(result)
        targets = {r["location_frame"] for r in associated if r["location_frame"] is not None}
        alignments = camera.align_video(self.video,[cal],targets,mode="fixed",fixed_confirmed=True,progress=lambda _:None)
        rows = chart.map_shots(associated,self.video,alignments)
        self.assertEqual(len(rows),len(result.shots))
        self.assertTrue(all(row["mapping_status"] == "mapped" for row in rows),rows)
        folder, summary = chart.export_results(self.root,self.video,result,rows,alignments,annotated_frame=0)
        self.assertEqual(summary["shots_mapped"],len(result.shots))
        self.assertTrue((folder/"annotated_frame.png").is_file())
        self.assertTrue((result.directory/"integration_provenance.json").exists())
        # Integrity check covers changed output bytes, even if JSON is still valid.
        with (result.directory/"shots.json").open("a") as handle:
            handle.write("\n")
        with self.assertRaisesRegex(ValueError,"changed after"):
            chart.load_analysis(result.directory,self.video,chart.pipeline.sha256(model),result.metadata["config"],20)


    def test_alignment_diagnostics_can_run_without_detector_predictions(self):
        self.make_video()
        cal = self.calibration(reference=10)
        cal.metadata["verified"] = True
        results = camera.align_video(self.video,[cal],[5,10,15],progress=lambda _:None)
        self.assertTrue(all(r["valid"] for r in results.values()))
        with self.assertRaisesRegex(ValueError,"integer frame"):
            camera.align_video(self.video,[cal],[1.5])

    def test_new_segment_anchor_recovers_without_crossing_failed_segment(self):
        self.make_video()
        early = self.calibration(reference=0,start_frame=0,end_frame=4)
        later = self.calibration(reference=10,start_frame=5,end_frame=20)
        for cal in (early,later):
            cal.metadata["verified"] = True
        with patch.object(camera,"estimate_motion",side_effect=ValueError("cut")):
            records = camera.align_video(self.video,[later,early],[0,4,5,10,20],progress=lambda _:None)
        self.assertTrue(records[0]["valid"])
        self.assertEqual(records[0]["calibration_id"],early.identifier)
        self.assertTrue(records[10]["valid"])
        self.assertFalse(records[5]["valid"])
        self.assertNotIn("H",records[5])



if __name__ == "__main__":
    unittest.main()
