"""Guided calibration contract/UI tests using generated pixels only."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from courtvision.backend import CourtVisionService, BackendError
from courtvision.backend.contracts import named_calibration, SESSION_LOCAL_ORIENTATION
from courtvision.backend.detection import DetectionBatch
from courtvision.court_registration_v2.video_tracking import NAMES
from tools.calibration_picker import PickerState, GUIDE_NAMES, pick_corners, calibration_preview
from tools.backend_walkthrough import user_error, WalkthroughRun

POINTS = {n:dict(x=x,y=y,visibility='visible') for n,(x,y) in
          zip(GUIDE_NAMES,[(80,180),(80,60),(240,60),(240,180)])}
LEGACY = dict(visible_end='end_0',end_anchor='synthetic basket',side_0_anchor='synthetic wall',side_1_anchor='synthetic entrance')


class PickerUXTests(unittest.TestCase):
    def test_perimeter_clicks_preserve_named_semantics_and_allow_either_start_side(self):
        for mirror in [False,True]:
            state=PickerState(320,240,320,240)
            for p in POINTS.values(): state.click(320-p['x'] if mirror else p['x'],p['y'])
            self.assertEqual(list(state.named()),NAMES)
            fit=named_calibration(state.named(),None,320,240)
            self.assertEqual(fit['orientation'],SESSION_LOCAL_ORIENTATION)
            self.assertEqual(state.named()[NAMES[2]]['y'],60)
            self.assertEqual(state.named()[NAMES[1]]['y'],180)

    def test_cursor_zoom_is_anchored_and_pixel_centres_roundtrip(self):
        s=PickerState(3840,2160,900,506)
        before=s.to_native(600,300)
        s.zoom_at(600,300,4)
        np.testing.assert_allclose(s.to_native(600,300),before,atol=1e-10)
        np.testing.assert_allclose(s.to_display(before),[600,300],atol=1e-10)
        s.click(600,300)
        np.testing.assert_allclose(s.xy[0],before,atol=1e-10)
        stored=deepcopy(s.xy)
        s.pan(80,-40);s.zoom_at(450,250,100)
        self.assertEqual(s.zoom,16)
        self.assertTrue(np.all(s.origin>=0))
        self.assertTrue(np.all(s.origin+s.span <= [3840,2160]))
        s.fit();self.assertEqual(s.xy,stored)
        np.testing.assert_allclose(s.to_native(0,0),[.5*3840/900-.5,.5*2160/506-.5])

    def test_single_point_correction_zoom_undo_reset_and_no_skipping(self):
        s=PickerState(320,240,320,240,POINTS)
        self.assertFalse(s.click(50,50))
        s.select(2);s.zoom_at(200,90,2)
        expected=s.to_native(210,95)
        s.click(210,95)
        named=s.named()
        np.testing.assert_allclose([named[GUIDE_NAMES[2]]['x'],named[GUIDE_NAMES[2]]['y']],expected)
        for name in (GUIDE_NAMES[0],GUIDE_NAMES[1],GUIDE_NAMES[3]):self.assertEqual(named[name],POINTS[name])
        s.undo();self.assertEqual(s.named(),POINTS)
        s.reset();self.assertEqual(s.xy,[])
        self.assertFalse(s.select(3))
        self.assertFalse(s.click(330,250))
        s.undo();self.assertEqual(s.named(),POINTS)

    def test_actual_picker_callbacks_zoom_correction_and_explicit_draft_acceptance(self):
        hooks={}; screens=[]
        def callback(title,fn): hooks['mouse']=fn
        sequence=iter([ord('b'),ord('u'),ord('b'),13])
        calls=0
        def wait(ms):
            nonlocal calls
            calls+=1
            if calls==1:
                for p in POINTS.values():hooks['mouse'](cv2.EVENT_LBUTTONDOWN,p['x'],p['y'],0,None)
                hooks['mouse'](cv2.EVENT_MOUSEWHEEL,160,120,120<<16,None)
            elif calls in (2,4):hooks['mouse'](cv2.EVENT_LBUTTONDOWN,100,80,0,None)
            return next(sequence)
        with patch.object(cv2,'namedWindow'),patch.object(cv2,'setMouseCallback',side_effect=callback), \
             patch.object(cv2,'imshow',side_effect=lambda t,im:screens.append(im.copy())), \
             patch.object(cv2,'waitKeyEx',side_effect=wait),patch.object(cv2,'getWindowProperty',return_value=1),patch.object(cv2,'destroyWindow'):
            result=pick_corners(np.zeros((240,320,3),np.uint8))
        self.assertEqual(calls,4)
        self.assertNotEqual(result[GUIDE_NAMES[1]],POINTS[GUIDE_NAMES[1]])
        for name in (GUIDE_NAMES[0],GUIDE_NAMES[2],GUIDE_NAMES[3]):self.assertEqual(result[name],POINTS[name])
        self.assertGreater(screens[0].shape[1],320)  # Persistent diagram/instructions beside the video.

    def test_preview_labels_render_and_errors_offer_recovery(self):
        preview=calibration_preview(np.zeros((240,320,3),np.uint8),POINTS)
        self.assertEqual(preview.shape[1],680)
        self.assertGreater(np.count_nonzero(preview),10000)
        message=user_error(BackendError('invalid_calibration','internal numeric detail'))
        self.assertIn('Choose or correct corners',message)
        self.assertNotIn('internal numeric detail',message)

    def test_saved_identity_guide_is_read_only_and_never_supplies_new_points(self):
        hooks={};calls=0
        def wait(ms):
            nonlocal calls
            calls+=1
            if calls in (1,3):return ord('g')
            for p in POINTS.values():hooks['mouse'](cv2.EVENT_LBUTTONDOWN,p['x'],p['y'],0,None)
            return 13
        with patch.object(cv2,'namedWindow'),patch.object(cv2,'setMouseCallback',side_effect=lambda t,f:hooks.update(mouse=f)), \
             patch.object(cv2,'imshow'),patch.object(cv2,'waitKeyEx',side_effect=wait), \
             patch.object(cv2,'getWindowProperty',return_value=1),patch.object(cv2,'destroyWindow'):
            result=pick_corners(np.zeros((240,320,3),np.uint8),identity_guide=np.ones((240,320,3),np.uint8))
        self.assertEqual(calls,4)  # Enter while viewing the saved guide could not accept any points.
        self.assertEqual(result,POINTS)


class GuidedServiceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.folder=Path(self.tmp.name)
        self.frame=np.random.default_rng(91).integers(40,210,(240,320,3),dtype=np.uint8)
        self.path=self.folder/'generated.mp4'
        writer=cv2.VideoWriter(str(self.path),cv2.VideoWriter_fourcc(*'mp4v'),25.,(320,240))
        assert writer.isOpened()
        for im in [self.frame,np.zeros_like(self.frame),self.frame,self.frame]:writer.write(im)
        writer.release()
        class Detector:
            def detect(self,*args):return DetectionBatch([dict(xyxy=[140,80,180,120],confidence=.9)],source='synthetic_test_only')
        self.service=CourtVisionService(self.folder/'sessions',detector=Detector())
        self.sid=self.service.create_session(self.path,rights_confirmed=True)['session_id']

    def tearDown(self):self.service.close();self.tmp.cleanup()

    def confirm(self,index=0,**kwargs):
        preview=self.service.preview_calibration(self.sid,index,POINTS)
        return self.service.confirm_calibration(self.sid,preview_id=preview['preview_id'],
            reviewer='synthetic operator',orientation_confirmed=True,**kwargs)

    def test_omitted_text_orientation_previews_confirms_and_maps(self):
        p=self.service.preview_calibration(self.sid,0,POINTS)
        self.assertEqual(p['orientation'],SESSION_LOCAL_ORIENTATION)
        self.assertTrue(p['confirmation_required'])
        with self.assertRaises(BackendError):self.service.process_video(self.sid,end_frame=0)
        self.service.confirm_calibration(self.sid,preview_id=p['preview_id'],reviewer='tester',orientation_confirmed=True)
        self.service.process_video(self.sid,end_frame=0)
        np.testing.assert_allclose(self.service.get_frame_results(self.sid,0)['players'][0]['court_xy'],[.5,.5],atol=1e-6)
        ref=self.service.get_session(self.sid)['orientation_reference']
        self.assertEqual(ref['frame_index'],0);self.assertEqual(ref['points'],POINTS)
        self.assertTrue((self.service._session(self.sid).folder/'orientation_reference.json').is_file())

    def test_cut_reinitialization_requires_same_identity_ack_and_preserves_first_guide(self):
        self.confirm()
        run=self.service.process_video(self.sid,end_frame=3)
        self.assertEqual(run['status'],'reinitialization_required')
        failed=self.service.get_frame_results(self.sid,1)
        self.assertIsNone(failed['players'][0]['court_xy'])
        reference=deepcopy(self.service.get_session(self.sid)['orientation_reference'])
        self.service.reset_calibration(self.sid)
        with self.assertRaises(BackendError) as caught:self.confirm(2)
        self.assertEqual(caught.exception.code,'corner_identity_confirmation_required')
        with self.assertRaises(BackendError):self.service.process_video(self.sid,end_frame=3)
        self.confirm(2,same_corners_confirmed=True)
        self.assertEqual(self.service.process_video(self.sid,end_frame=3)['status'],'completed')
        self.assertEqual(self.service.get_session(self.sid)['orientation_reference'],reference)
        with self.assertRaises(BackendError):self.service.get_frame_results(self.sid,0)

    def test_invalid_geometry_revokes_prior_state_and_legacy_record_remains_supported(self):
        self.assertEqual(named_calibration(POINTS,LEGACY,320,240)['orientation'],LEGACY)
        with self.assertRaises(BackendError):named_calibration(POINTS,dict(LEGACY,end_anchor=''),320,240)
        examples=[]
        bad=deepcopy(POINTS);bad[GUIDE_NAMES[1]],bad[GUIDE_NAMES[2]]=bad[GUIDE_NAMES[2]],bad[GUIDE_NAMES[1]];examples.append(bad)
        bad=deepcopy(POINTS);bad[GUIDE_NAMES[1]]=bad[GUIDE_NAMES[0]].copy();examples.append(bad)
        bad=deepcopy(POINTS)
        for p in bad.values():p['y']=80
        examples.append(bad)
        bad=deepcopy(POINTS);bad[GUIDE_NAMES[0]]['x']=-1;examples.append(bad)
        self.confirm()
        for points in examples:
            with self.assertRaises(BackendError):self.service.preview_calibration(self.sid,0,points)
            with self.assertRaises(BackendError):self.service.process_video(self.sid,end_frame=0)
        with self.assertRaises(BackendError) as caught:self.service.preview_calibration(self.sid,0,POINTS,LEGACY)
        self.assertEqual(caught.exception.code,'orientation_conflict')

    def test_saved_session_local_calibration_loads_as_unconfirmed_preview(self):
        self.confirm();saved=self.service.save_calibration(self.sid)
        other=self.service.create_session(self.path,rights_confirmed=True)['session_id']
        preview=self.service.load_calibration(other,saved['calibration_id'])
        self.assertEqual(preview['orientation'],SESSION_LOCAL_ORIENTATION)
        self.assertTrue(preview['confirmation_required'])
        with self.assertRaises(BackendError):self.service.process_video(other,end_frame=0)

    @unittest.skipUnless(importlib.util.find_spec('fastapi'),'Optional HTTP dependencies not installed')
    def test_api_no_orientation_text_and_reconfirmation_contract(self):
        from fastapi.testclient import TestClient
        from courtvision.backend.http_api import create_app
        with TestClient(create_app(self.service,allowed_video_roots=[self.folder])) as client:
            prefix=f'/sessions/{self.sid}/calibration'
            p=client.post(prefix+'/preview',json=dict(frame_index=0,four_points=POINTS))
            self.assertEqual(p.status_code,200)
            body=dict(preview_id=p.json()['preview_id'],reviewer='test',orientation_confirmed=True)
            self.assertEqual(client.post(prefix+'/confirm',json=body).status_code,200)
            p=client.post(prefix+'/preview',json=dict(frame_index=2,four_points=POINTS))
            body['preview_id']=p.json()['preview_id']
            self.assertEqual(client.post(prefix+'/confirm',json=body).status_code,409)
            body['same_corners_confirmed']=True
            self.assertEqual(client.post(prefix+'/confirm',json=body).status_code,200)
            bad=dict(frame_index=2,four_points=POINTS,orientation={'kind':'session_local','convention':'screen_left'})
            self.assertEqual(client.post(prefix+'/preview',json=bad).status_code,422)


if __name__=='__main__':unittest.main()
