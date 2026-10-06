"""Analytical fixtures check behavior; they are not basketball evaluation data."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from courtvision.core import BallTracker, HoopTracker, TrackPoint
from courtvision.core import Detection
from courtvision.core import ShotAnalyzer, ShotConfig
from courtvision.evaluation import evaluate_shots


HOOP = (100, 100, 140, 110)


def ball(x, y, confidence=.9):
    return Detection("ball", confidence, (x-2, y-2, x+2, y+2))


class TrajectoryTests(unittest.TestCase):
    def test_downward_inside_is_single_make(self):
        analyzer = ShotAnalyzer()
        for f, y in enumerate([80, 90, 100, 110, 125, 140, 160]):
            analyzer.update(TrackPoint(f, 120, y), HOOP)
        self.assertEqual([e.outcome for e in analyzer.events], ["made"])

    def test_outside_is_miss(self):
        analyzer = ShotAnalyzer()
        for f, y in enumerate([80, 100, 125]):
            analyzer.update(TrackPoint(f, 160, y), HOOP)
        self.assertEqual(analyzer.events[0].outcome, "miss")

    def test_upward_only_is_not_make(self):
        analyzer = ShotAnalyzer()
        for f, y in enumerate([140, 110, 80]):
            analyzer.update(TrackPoint(f, 120, y), HOOP)
        self.assertEqual(analyzer.events, [])
        self.assertEqual(analyzer.flush(3).outcome, "unknown")

    def test_two_separated_attempts_are_counted(self):
        analyzer = ShotAnalyzer(ShotConfig(cooldown_frames=2))
        for f, x, y in [(0, 120, 80), (1, 120, 100), (2, 120, 125),
                        (6, 160, 80), (7, 160, 100), (8, 160, 125)]:
            analyzer.update(TrackPoint(f, x, y), HOOP)
        self.assertEqual([e.outcome for e in analyzer.events], ["made", "miss"])
        self.assertEqual([e.shot_id for e in analyzer.events], ["001", "002"])

    def test_candidate_timeout_is_unknown(self):
        analyzer = ShotAnalyzer(ShotConfig(timeout_frames=2))
        for f in range(4):
            analyzer.update(TrackPoint(f, 120, 80), HOOP)
        self.assertEqual(analyzer.events[0].reason, "timeout")

    def test_missing_ball_is_unknown(self):
        analyzer = ShotAnalyzer()
        analyzer.update(TrackPoint(0, 120, 80), HOOP)
        analyzer.tick(5)
        self.assertEqual(analyzer.events[0].reason, "ball_lost")

    def test_gap_interpolation_and_nearest_association(self):
        tracker = BallTracker(max_gap=2, max_speed=30)
        tracker.update(0, [ball(120, 80)])
        self.assertEqual(tracker.update(1, []), [])
        points = tracker.update(2, [ball(120, 100, .6), ball(400, 100)])
        self.assertEqual([p.y for p in points], [90, 100])
        self.assertTrue(points[0].interpolated)
        self.assertFalse(points[1].interpolated)
        points = tracker.update(10, [ball(400, 200)])
        self.assertEqual(len(points), 1)
        self.assertEqual(len(tracker.history), 1)

    def test_short_gap_can_confirm_crossing(self):
        tracker, analyzer = BallTracker(), ShotAnalyzer()
        for frame, detections in [(0, [ball(120, 80)]), (1, []), (2, [ball(120, 125)])]:
            for p in tracker.update(frame, detections):
                analyzer.update(p, HOOP)
            analyzer.tick(frame)
        self.assertEqual(analyzer.events[0].outcome, "made")
        self.assertTrue(analyzer.events[0].used_interpolation)

    def test_long_gap_cannot_confirm_crossing(self):
        analyzer = ShotAnalyzer()
        analyzer.update(TrackPoint(0, 120, 80), HOOP)
        analyzer.update(TrackPoint(8, 120, 125), HOOP)
        self.assertEqual(analyzer.events[0].outcome, "unknown")

    def test_reacquired_arc_remains_one_attempt(self):
        analyzer = ShotAnalyzer(ShotConfig(max_gap=3, lost_timeout_frames=20))
        analyzer.update(TrackPoint(0, 120, 80), HOOP)
        analyzer.tick(8)
        self.assertEqual(analyzer.events, [])
        for frame, y in [(10, 70), (11, 90), (12, 110), (13, 125)]:
            analyzer.update(TrackPoint(frame, 120, y), HOOP)
        self.assertEqual([e.outcome for e in analyzer.events], ["made"])
        self.assertEqual(analyzer.events[0].start_frame, 0)

    def test_long_hidden_crossing_stays_unknown_even_with_retention(self):
        analyzer = ShotAnalyzer(ShotConfig(max_gap=3, lost_timeout_frames=20))
        analyzer.update(TrackPoint(0, 120, 80), HOOP)
        analyzer.update(TrackPoint(10, 120, 140), HOOP)
        analyzer.update(TrackPoint(11, 120, 150), HOOP)
        self.assertEqual(analyzer.events, [])
        self.assertEqual(analyzer.flush(12).outcome, "unknown")

    def test_hoop_expires(self):
        tracker = HoopTracker(max_gap=2)
        tracker.update(0, [Detection("hoop", .9, HOOP)])
        self.assertEqual(tracker.update(2, []), HOOP)
        self.assertIsNone(tracker.update(3, []))

    def test_metrics_include_missing_unknown_extra(self):
        with tempfile.TemporaryDirectory() as directory:
            pred, gt = Path(directory)/"pred.csv", Path(directory)/"gt.csv"
            pred.write_text("shot_id,outcome\n001,made\n002,unknown\n004,made\n")
            gt.write_text("shot_id,ground_truth\n001,made\n002,miss\n003,made\n")
            metrics = evaluate_shots(pred, gt)
            self.assertAlmostEqual(metrics["accuracy"], 1/3)
            self.assertEqual(metrics["extra_prediction_ids"], ["004"])
            self.assertEqual(metrics["per_class"]["made"]["precision"], .5)
            self.assertEqual(metrics["confusion_matrix"], [[1, 0, 0, 1], [0, 0, 1, 0]])

    def test_evaluation_rejects_unlabelled_template(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"labels.csv"
            path.write_text("shot_id,ground_truth\n001,\n")
            with self.assertRaisesRegex(ValueError, "Invalid/duplicate"):
                evaluate_shots(path, path)



class AttemptTests(unittest.TestCase):
    def test_dribble_below_hoop_is_not_a_shot(self):
        from courtvision.pipeline import AttemptDetector
        analyzer = AttemptDetector()
        for f,y in enumerate([220,210,190,180,190,210,220]):
            analyzer.update(TrackPoint(f,120,y),HOOP)
        analyzer.flush(7)
        self.assertEqual(analyzer.events,[])

    def test_ascent_sets_bounded_start(self):
        from courtvision.pipeline import AttemptDetector
        analyzer = AttemptDetector()
        for f,y in enumerate([170,155,135,115,90,70,80,100,125]):
            analyzer.update(TrackPoint(f,120,y),HOOP)
        self.assertEqual(analyzer.events[0]['outcome'],'made')
        self.assertEqual(analyzer.events[0]['start_frame'],0)
        self.assertEqual(analyzer.events[0]['attempt_evidence'],'observed_ascent')


class FeatureTests(unittest.TestCase):
    @staticmethod
    def observations():
        return [dict(frame=f,ball_x=110+f,ball_y=150-5*f,hoop=list(HOOP),confidence=.9,interpolated=False)
                for f in range(10)]

    def test_shape_relative_geometry_and_velocity(self):
        import numpy as np
        from courtvision.features import trajectory_features
        rows=self.observations()
        x,_=trajectory_features(rows,0,9,sequence_length=24)
        moved=[{**r,'ball_x':2*r['ball_x']+50,'ball_y':2*r['ball_y']+30,
                'hoop':[2*r['hoop'][0]+50,2*r['hoop'][1]+30,2*r['hoop'][2]+50,2*r['hoop'][3]+30]} for r in rows]
        y,_=trajectory_features(moved,0,9,sequence_length=24)
        self.assertEqual(x.shape,(5,24))
        np.testing.assert_allclose(x,y)
        np.testing.assert_allclose(x[2,1:],np.diff(x[0]),atol=1e-7)

    def test_long_missing_interval_is_rejected(self):
        from courtvision.features import trajectory_features
        rows=self.observations()
        with self.assertRaisesRegex(ValueError,'long_unobserved_gap'):
            trajectory_features(rows[:3]+rows[7:],0,9,max_gap_frames=2)

    def test_split_leakage_is_rejected(self):
        from courtvision.features import validate_splits
        with self.assertRaisesRegex(ValueError,'Split leakage'):
            validate_splits([dict(session_id='s1',video_id='v1',split='train'),
                             dict(session_id='s1',video_id='v2',split='test')])

    def test_tuned_session_cannot_be_test(self):
        from courtvision.features import validate_against_sessions
        row=dict(session_id='s1',video_id='v1',split='test')
        with self.assertRaisesRegex(ValueError,'tuning'):
            validate_against_sessions([row],[{**row,'used_for_tuning':'true'}])

    def test_normalization_fits_training_only(self):
        import numpy as np
        from courtvision.features import fit_standardizer
        train=np.ones((3,5,8),dtype=np.float32)
        mean,std=fit_standardizer(train)
        np.testing.assert_array_equal(mean,np.ones((1,5,1)))
        self.assertTrue(np.isfinite((np.ones((1,5,8))*100-mean)/std).all())


class ModelTests(unittest.TestCase):
    def test_logits_and_backward_at_two_lengths(self):
        import torch
        from courtvision.models import make_model
        for kind in ['mlp','cnn1d']:
            for length in [24,32]:
                model=make_model(kind,length)
                logits=model(torch.randn(4,5,length))
                self.assertEqual(tuple(logits.shape),(4,2))
                torch.nn.CrossEntropyLoss()(logits,torch.tensor([0,1,0,1])).backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
