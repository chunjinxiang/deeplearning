"""Temporal, rendering and playback regressions using synthetic observations."""
from copy import deepcopy
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import jsonschema

from courtvision.backend.temporal import TemporalPositions
from courtvision.backend.rendering import render_frame, template_xy, DISPLAY_TEMPLATE
from courtvision.backend.playback import prepare_playback, inspect_export, open_external
from courtvision.backend.service import CourtVisionService
from courtvision.backend.contracts import FRAME_RESULT_SCHEMA, BackendError
from tests.test_backend_mvp import POINTS, ORIENTATION


IMAGE=np.full((240,320,3),100,np.uint8)
H=np.array([[100.,0,0],[0,-100,200],[0,0,1]])

def observation(u=.5,v=.5):
    x,y=100*u,200-100*v
    return dict(player_id=None,identity_status='unavailable',confidence=.95,
        xyxy=[x-10,y-60,x+10,y],footpoint=[x,y],court_xy=[u,v],mapping_status='mapped',
        reasons=[],uncertainty={})

def result(f, players=None, calibration='c1'):
    return dict(schema_version='1.0',calibration_id=calibration,frame_index=f,timestamp_seconds=f/30,
        registration=dict(valid=True,status='accepted',H_image_to_local=np.linalg.inv(H).tolist(),
            H_local_to_image=H.tolist(),paint_corners=[[0,200],[100,200],[0,100],[100,100]],
            reasons=[],orientation={},reinitialization_required=False),
        detection=dict(status='available',source='synthetic'),coordinate_system=dict(id='local_paint_unit_v1',units='unitless'),
        players=[observation()] if players is None else players)


class TemporalTests(unittest.TestCase):
    def test_raw_untouched_and_causal_warmup(self):
        t=TemporalPositions()
        for f in range(8):
            r=result(f);before=deepcopy(r);t.update(r,IMAGE)
            for k,v in before.items():
                if k!='players':self.assertEqual(r[k],v)
            for k,v in before['players'][0].items():self.assertEqual(r['players'][0][k],v)
            p=r['players'][0]
            self.assertEqual(p['association']['reliable'],f>=2)
            self.assertEqual(p['position_estimate']['court_xy'] is not None,f>=2)

    def test_smooth_noise_and_bounded_lag_on_known_synthetic_motion(self):
        t=TemporalPositions();raw=[];estimated=[];truth=[]
        for f in range(90):
            true=.2+.003*f;u=true+(.008 if f%2 else -.008)
            r=t.update(result(f,[observation(u)]),IMAGE);e=r['players'][0]['position_estimate']['court_xy']
            if f>10:raw.append(u);estimated.append(e[0]);truth.append(true)
        self.assertLess(np.std(np.diff(estimated)),np.std(np.diff(raw))*.5)
        # Synthetic truth only: never equate this with Court A accuracy.
        self.assertLess(np.mean(np.abs(np.array(estimated)-truth)),.012)

    def test_gap_rejection_cut_reinit_and_timestamp_discontinuity(self):
        t=TemporalPositions()
        for f in range(4):r=t.update(result(f),IMAGE)
        identity=r['players'][0]['association']['id']
        t.update(result(4,[]),IMAGE)
        r=t.update(result(5),IMAGE);self.assertIsNone(r['players'][0]['position_estimate']['court_xy'])
        for f in range(6,9):r=t.update(result(f),IMAGE)
        self.assertNotEqual(r['players'][0]['association']['id'],identity)
        bad=result(9);bad['players'][0].update(court_xy=None,mapping_status='rejected',reasons=['unstable_projection'])
        t.update(bad,IMAGE);self.assertIsNone(bad['players'][0]['position_estimate']['court_xy'])
        self.assertEqual(bad['players'][0]['position_estimate']['trail'],[])
        cut=result(10);cut['registration']['valid']=False
        cut['players'][0].update(court_xy=None,mapping_status='rejected')
        t.update(cut,IMAGE);self.assertEqual(t.tracks,[])
        self.assertIsNone(cut['players'][0]['association']['id'])
        r=t.update(result(11,calibration='new'),IMAGE);self.assertTrue(r['temporal']['state_reset'])
        r=t.update(result(15,calibration='new'),IMAGE);self.assertFalse(r['players'][0]['association']['reliable'])

    def test_nearby_people_ambiguity_never_merges_or_smooths(self):
        t=TemporalPositions()
        for f in range(4):r=t.update(result(f,[observation(.5),observation(.7)]),IMAGE)
        ids=[p['association']['id'] for p in r['players']];self.assertEqual(len(set(ids)),2)
        # Both nearly identical candidate boxes are plausible for both old tracks.
        r=t.update(result(4,[observation(.59),observation(.61)]),IMAGE)
        for p in r['players']:
            self.assertFalse(p['association']['reliable'])
            self.assertIsNone(p['position_estimate']['court_xy'])
        self.assertEqual(t.tracks,[])

    def test_detector_order_does_not_swap_identity(self):
        t=TemporalPositions()
        for f in range(4):r=t.update(result(f,[observation(.3),observation(1.3)]),IMAGE)
        ids=[p['association']['id'] for p in r['players']]
        r=t.update(result(4,[observation(1.3),observation(.3)]),IMAGE)
        self.assertEqual([p['association']['id'] for p in r['players']],ids[::-1])

    def test_jump_suppresses_instead_of_freezing_and_resets_trail(self):
        t=TemporalPositions()
        for f in range(5):t.update(result(f),IMAGE)
        for f in range(5,11):
            r=t.update(result(f,[observation(.5,.60)]),IMAGE)
            e=r['players'][0]['position_estimate'];self.assertEqual(e['status'],'suppressed')
            self.assertIsNone(e['court_xy']);self.assertEqual(e['trail'],[])
        for f in range(11,14):r=t.update(result(f),IMAGE)
        e=r['players'][0]['position_estimate'];self.assertEqual(e['status'],'estimated')
        self.assertEqual(len(e['trail']),1)

    def test_extrapolated_is_unclipped_and_renderer_is_stateless(self):
        t=TemporalPositions()
        for f in range(4):
            p=observation(1.3);p['mapping_status']='mapped_extrapolated'
            r=t.update(result(f,[p]),IMAGE)
        e=r['players'][0]['position_estimate'];self.assertGreater(e['court_xy'][0],1)
        self.assertTrue(e['extrapolated']);self.assertGreater(template_xy([1.3,0])[0],9.95)
        before=deepcopy(r);a=render_frame(IMAGE,r);b=render_frame(IMAGE,r)
        np.testing.assert_array_equal(a,b);self.assertEqual(r,before)
        self.assertEqual(a.shape,(650,1500,3));self.assertFalse(DISPLAY_TEMPLATE['physical_geometry_verified'])
        self.assertFalse(np.array_equal(a,render_frame(IMAGE,r,debug=True)))

    def test_prolonged_uncertainty_does_not_timeout_into_a_claimed_position(self):
        t=TemporalPositions()
        for f in range(5):t.update(result(f),IMAGE)
        for f in range(5,40):r=t.update(result(f,[observation(.5,.60)]),IMAGE)
        e=r['players'][0]['position_estimate']
        self.assertIsNone(e['court_xy'])
        self.assertIn('prolonged_contact_uncertainty',e['reasons'])


class PlaybackTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.path=Path(self.tmp.name)/'original.mp4'
        w=cv2.VideoWriter(str(self.path),cv2.VideoWriter_fourcc(*'mp4v'),30.,(320,240))
        assert w.isOpened()
        for i in range(5):w.write(np.full_like(IMAGE,30+i*25))
        w.release();self.bytes=self.path.read_bytes()
    def tearDown(self):self.tmp.cleanup()
    def test_encoder_absent_preserves_original_and_external_fallback(self):
        with patch('courtvision.backend.playback.find_h264_encoder',return_value=None):
            info=prepare_playback(self.path,5,30.,(320,240))
        self.assertFalse(info['browser_compatible']);self.assertEqual(self.bytes,self.path.read_bytes())
        self.assertEqual(info['original_validation']['decoded_frames'],5)
        self.assertIn('external',info['reason'])
    def test_encoder_failure_preserves_original(self):
        with patch('courtvision.backend.playback.find_h264_encoder',return_value='nonexistent_local_encoder.exe'):
            info=prepare_playback(self.path,5,30.,(320,240))
        self.assertFalse(info['browser_compatible']);self.assertEqual(self.bytes,self.path.read_bytes())
    def test_real_local_encoding_and_full_decode(self):
        from courtvision.backend.playback import find_h264_encoder
        if not find_h264_encoder():self.skipTest('Local H.264 encoder unavailable')
        info=prepare_playback(self.path,5,30.,(320,240))
        self.assertTrue(info['browser_compatible'],info)
        self.assertEqual(info['validation']['decoded_frames'],5)
        self.assertFalse(info['webview_playback_verified'])
    def test_incomplete_video_is_rejected(self):
        with self.assertRaises(ValueError):inspect_export(self.path,6,30.,(320,240))
    def test_external_open_requires_explicit_call(self):
        with patch('os.startfile',create=True) as launch:
            open_external(self.path);launch.assert_called_once_with(str(self.path.resolve()))


class ReviewerFreeTests(unittest.TestCase):
    def test_local_reinit_without_name_and_legacy_label_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'video.mp4'
            image=np.random.default_rng(19).integers(40,210,(240,320,3),dtype=np.uint8)
            w=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),30.,(320,240))
            for _ in range(4):w.write(image)
            w.release();s=CourtVisionService(Path(d)/'service')
            try:
                sid=s.create_session(path,rights_confirmed=True)['session_id']
                p=s.preview_calibration(sid,0,POINTS)
                with self.assertRaises(BackendError):s.confirm_calibration(sid,preview_id=p['preview_id'],orientation_confirmed=False)
                s.confirm_calibration(sid,preview_id=p['preview_id'],orientation_confirmed=True)
                self.assertIsNone(s._session(sid).calibration['reviewer'])
                p=s.preview_calibration(sid,2,POINTS)
                s.confirm_calibration(sid,preview_id=p['preview_id'],orientation_confirmed=True,same_corners_confirmed=True)
                saved=s.save_calibration(sid);self.assertIsNone(s._session(sid).calibration['reviewer'])
                self.assertEqual(s.process_video(sid,end_frame=3)['status'],'completed')
                other=s.create_session(path,rights_confirmed=True)['session_id']
                p=s.preview_calibration(other,0,POINTS,ORIENTATION)
                s.confirm_calibration(other,preview_id=p['preview_id'],reviewer='existing reviewer',orientation_confirmed=True)
                self.assertEqual(s._session(other).calibration['reviewer'],'existing reviewer')
                saved=s.save_calibration(other)
                third=s.create_session(path,rights_confirmed=True)['session_id']
                loaded=s.load_calibration(third,saved['calibration_id'])
                self.assertTrue(loaded['confirmation_required'])
            finally:s.close()
