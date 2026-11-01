"""Geometry consistency and projection tests; no fixture is a real prediction."""
from pathlib import Path
import copy
import unittest
import numpy as np
from courtvision import camera_alignment as camera, player_mapping as mapping, shot_chart as chart


class MappingTests(unittest.TestCase):
    def setUp(self):
        self.video = chart.VideoInfo(Path('fixture.avi'),30.,20,320,240,'fixture')
        self.cal = camera.make_calibration(self.video,[[60,220],[80,60],[220,60],[240,220]],0)
        self.cal.metadata['verified'] = True
        self.checks = []
        for kind, point in [('free_throw_arc',[7.5,7.6]),('three_point_arc',[7.5,8.325]),
                            ('no_charge_arc',[7.5,2.875])]:
            pixel = camera._project([point],np.linalg.inv(self.cal.H))[0]
            self.checks.append(dict(kind=kind,image_xy=pixel.tolist()))

    def test_independent_geometry_rejects_wrong_corners_even_when_fit_residual_is_zero(self):
        self.assertTrue(camera.geometry_report(self.cal,self.checks)['passed'])
        wrong = camera.make_calibration(self.video,
            np.asarray(self.cal.metadata['source_points'])+[55,0],0)
        errors = chart.image_to_court(*wrong.metadata['source_points'][0],wrong.H)
        np.testing.assert_allclose(errors,camera.canonical_paint()[0],atol=1e-5)
        self.assertFalse(camera.geometry_report(wrong,self.checks)['passed'])

    def test_fitted_corners_missing_checks_and_foreign_video_cannot_be_accepted(self):
        self.assertFalse(camera.geometry_report(self.cal,[])['passed'])
        checks = copy.deepcopy(self.checks)
        checks[0]['image_xy'] = self.cal.metadata['source_points'][0]
        with self.assertRaisesRegex(ValueError,'not an independent'):
            camera.geometry_report(self.cal,checks)
        with self.assertRaisesRegex(ValueError,'content'):
            camera.validate_for_video(self.cal,chart.VideoInfo(Path('another.avi'),30.,20,320,240,'other'))

    def test_foot_uses_native_bottom_center_and_each_frame_alignment(self):
        observations = [dict(frame=f,players=[dict(xyxy=[100,80,120,180],confidence=.9)]) for f in range(2)]
        alignments = {0:dict(valid=True,status='tracked',H=np.diag([.04,.04,1.]).tolist()),
                      1:dict(valid=False,status='alignment_failed',reason='camera_cut')}
        timeline,rows = mapping.map_players(self.video,observations,alignments,2)
        self.assertEqual([rows[0]['foot_x'],rows[0]['foot_y']],[110,180])
        np.testing.assert_allclose(timeline[0]['players'][0]['court'],[4.4,7.2])
        self.assertEqual(rows[1]['exclusion_reason'],'camera_cut')
        self.assertIsNone(rows[1]['court_x']);self.assertEqual(timeline[1]['players'],[])

    def test_clipped_and_low_confidence_contacts_are_retained_as_excluded_csv_records(self):
        observations = [dict(frame=0,players=[dict(xyxy=[100,80,120,239],confidence=.9),
                                            dict(xyxy=[100,80,120,180],confidence=.1)])]
        timeline,rows = mapping.map_players(self.video,observations,{0:dict(valid=True,H=np.diag([.04,.04,1.]).tolist())},1)
        self.assertEqual(len(rows),2);self.assertEqual(timeline[0]['players'],[])
        self.assertIn('clipped',rows[0]['exclusion_reason'])
        self.assertEqual(rows[1]['exclusion_reason'],'low_player_confidence')


if __name__ == '__main__':
    unittest.main()
