"""Release association must not guess identities, ground contacts or outcomes."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from courtvision import shot_chart as chart
from courtvision import shooter_association as association


def fixture():
    rows = []
    for f in range(30):
        t = f-5
        rows.append(dict(frame=f, ball_x=100., ball_y=70. if t < 0 else 50-8*t+.3*t*t,
            confidence=.9, interpolated=False,
            players=[dict(xyxy=[80,50,120,150], confidence=.9)]))
    shot = dict(shot_id='test', start_frame=0, end_frame=15, geometric_start_frame=12,
                release_frame=0, outcome='unknown', outcome_source='geometric_prediction')
    return shot, rows


class AssociationTests(unittest.TestCase):
    def test_early_scorer_release_is_refined_without_mutating_event(self):
        shot, rows = fixture()
        original = deepcopy((shot, rows))
        result = chart.associate_shooter(shot, rows)
        self.assertEqual(result['shooter_id'], 'P1')
        self.assertGreater(result['estimated_release_frame'], shot['release_frame'])
        self.assertEqual(result['location_frame'], 5)
        self.assertEqual((shot, rows), original)

    def test_partial_arc_can_use_independent_observed_release_evidence(self):
        shot, rows = fixture()
        result = chart.associate_shooter({**shot, 'partial_arc':True, 'release_frame':None}, rows)
        self.assertEqual(result['shooter_id'], 'P1')

    def test_possession_alone_or_interpolation_does_not_support_release(self):
        shot, rows = fixture()
        for row in rows:
            row['ball_y'] = 65.
        self.assertIsNone(chart.associate_shooter(shot, rows)['shooter_id'])
        shot, rows = fixture()
        for row in rows:
            row['interpolated'] = True
        self.assertIsNone(chart.associate_shooter(shot, rows)['shooter_id'])

    def test_long_hidden_release_remains_unassigned(self):
        shot, rows = fixture()
        for row in rows[6:14]:
            row['ball_x'] = row['ball_y'] = None
        self.assertIsNone(chart.associate_shooter(shot, rows)['shooter_id'])

    def test_competing_players_remain_unassigned(self):
        shot, rows = fixture()
        for row in rows:
            row['players'].append(dict(xyxy=[85,50,125,150],confidence=.9))
        self.assertIsNone(chart.associate_shooter(shot, rows)['shooter_id'])

    def test_unstable_feet_separate_identity_from_ground_contact_failure(self):
        shot, rows = fixture()
        for row in rows:
            row['players'][0]['xyxy'][3] += row['frame'] % 2 * 10
        result = chart.associate_shooter(shot, rows)
        self.assertEqual(result['shooter_id'], 'P1')
        self.assertIsNone(result['location_frame'])
        video = chart.VideoInfo(Path('fixture.avi'),30.,30,320,240,'fixture')
        mapped = chart.map_shots([{**shot, **result}], video, {})[0]
        self.assertEqual(mapped['failure_stage'], 'ground_contact')

    def test_failure_stages_and_unknown_outcome_are_independent(self):
        shot, rows = fixture()
        result = chart.associate_shooter(shot, rows)
        video = chart.VideoInfo(Path('fixture.avi'),30.,30,320,240,'fixture')
        mapped = chart.map_shots([{**shot, **result}], video, {})[0]
        self.assertEqual(mapped['failure_stage'], 'homography')
        valid = {result['location_frame']:dict(valid=True,H=np.diag([.04,.04,1.]).tolist())}
        mapped = chart.map_shots([{**shot, **result}], video, valid)[0]
        self.assertEqual(mapped['mapping_status'], 'mapped')
        self.assertEqual(mapped['predicted_outcome'], 'unknown')
        self.assertEqual(mapped['shot_detection_status'], 'detected')

    def test_unverified_raw_detection_sidecar_is_ignored_and_corruption_rejected(self):
        shot, rows = fixture()
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            data = directory/'fixture_detections.csv'
            data.write_text('frame,label,confidence,x1,y1,x2,y2\n5,ball,.9,1,2,3,4\n')
            analysis = chart.Analysis([shot], rows, dict(video='fixture.avi'), directory)
            evidence = association.release_observations(analysis)
            self.assertEqual(evidence[5]['release_ball_candidates'][0]['source'], 'tracked_observation')
            chart.json_write(directory/'basic_integrity.json', {data.name:'bad_hash'})
            with self.assertRaisesRegex(ValueError, 'integrity'):
                association.release_observations(analysis)


if __name__ == '__main__':
    unittest.main()
