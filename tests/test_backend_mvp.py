"""Headless contracts and failure tests; all video fixtures are generated locally."""
import base64
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import time
import unittest

import cv2
import jsonschema
import numpy as np

from courtvision.backend import CourtVisionService, BackendError
from courtvision.backend.contracts import named_calibration, FRAME_RESULT_SCHEMA, encoded_image
from courtvision.backend.detection import ExistingDetectorAdapter, optional_local_detector
from courtvision.backend.processor import FrameProcessor, map_player
from courtvision.core import Detection
from courtvision.court_registration_v2.video_tracking import NAMES, LOCAL, project

POINTS = {name: dict(x=x, y=y, visibility='visible') for name, (x, y) in zip(
    NAMES, [(80, 65), (240, 65), (80, 170), (240, 170)])}
ORIENTATION = dict(visible_end='end_0', end_anchor='blue padded basket',
                   side_0_anchor='wall side', side_1_anchor='entrance side')
BOX = dict(xyxy=[140, 85, 180, 117.5], confidence=.9, player_id='external_7')


def video_file(path, frames):
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 25., (width, height))
    if not writer.isOpened():
        raise RuntimeError('Synthetic test video encoder unavailable')
    for im in frames:
        writer.write(im)
    writer.release()


class BackendTests(unittest.TestCase):
    def setUp(self):
        parent = Path('outputs/backend_mvp_20261110/test_fixtures')
        parent.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=parent)
        self.folder = Path(self.tmp.name).resolve()
        rng = np.random.default_rng(42)
        self.image = rng.integers(40, 210, (240, 320, 3), dtype=np.uint8)
        self.path = self.folder / 'fixture.avi'
        video_file(self.path, [self.image] * 4)
        self.service = CourtVisionService(self.folder / 'service')
        self.sid = self.service.create_session(self.path, rights_confirmed=True)['session_id']

    def tearDown(self):
        self.service.close()
        self.tmp.cleanup()

    def confirm(self, index=0, sid=None):
        sid = sid or self.sid
        preview = self.service.preview_calibration(sid, index, POINTS, ORIENTATION)
        return self.service.confirm_calibration(sid, preview_id=preview['preview_id'],
            reviewer='synthetic fixture', orientation_confirmed=True)

    def assertCode(self, code, fn, *args, **kwargs):
        with self.assertRaises(BackendError) as caught:
            fn(*args, **kwargs)
        self.assertEqual(caught.exception.code, code)

    def test_named_point_order_independent_and_roundtrip(self):
        first = named_calibration(POINTS, ORIENTATION, 320, 240)
        shuffled = dict(reversed(list(POINTS.items())))
        second = named_calibration(shuffled, ORIENTATION, 320, 240)
        np.testing.assert_allclose(first['fit']['H_court_to_image'], second['fit']['H_court_to_image'])
        actual = project(LOCAL, np.array(first['fit']['H_court_to_image']))
        np.testing.assert_allclose(actual, [[p['x'], p['y']] for p in POINTS.values()], atol=1e-6)
        np.testing.assert_allclose(project(actual, np.array(first['fit']['H_image_to_court'])), LOCAL, atol=1e-6)

    def test_bad_geometry_and_hidden_points_rejected(self):
        examples = []
        bad = deepcopy(POINTS); bad.pop(NAMES[0]); examples.append(bad)
        for value in ['out_of_frame', 'uncertain', 'occluded']:
            bad = deepcopy(POINTS); bad[NAMES[0]]['visibility'] = value; examples.append(bad)
        for value in [-1, float('nan'), float('inf'), True]:
            bad = deepcopy(POINTS); bad[NAMES[0]]['x'] = value; examples.append(bad)
        bad = deepcopy(POINTS); bad[NAMES[0]] = deepcopy(bad[NAMES[1]]); examples.append(bad)
        bad = deepcopy(POINTS); bad[NAMES[0]], bad[NAMES[2]] = bad[NAMES[2]], bad[NAMES[0]]; examples.append(bad)
        bad = deepcopy(POINTS)
        for p in bad.values(): p['y'] = 100
        examples.append(bad)
        for bad in examples:
            with self.subTest(points=bad):
                self.assertCode('invalid_calibration', named_calibration, bad, ORIENTATION, 320, 240)

    def test_physical_orientation_and_explicit_confirmation(self):
        bad = dict(ORIENTATION, side_1_anchor=ORIENTATION['side_0_anchor'])
        self.assertCode('invalid_orientation', named_calibration, POINTS, bad, 320, 240)
        self.assertCode('calibration_not_confirmed', self.service.process_video, self.sid)
        preview = self.service.preview_calibration(self.sid, 0, POINTS, ORIENTATION)
        self.assertCode('confirmation_required', self.service.confirm_calibration, self.sid,
                        preview_id=preview['preview_id'], reviewer='', orientation_confirmed=True)
        self.assertCode('confirmation_required', self.service.confirm_calibration, self.sid,
                        preview_id=preview['preview_id'], reviewer='tester', orientation_confirmed=False)
        self.confirm()
        self.assertCode('orientation_conflict', self.service.preview_calibration,
                        self.sid, 1, POINTS, dict(ORIENTATION, side_0_anchor='other side'))

    def test_native_grid_scaling_for_preview(self):
        im = self.service.get_frame(self.sid, 0, max_width=127)['image']
        decoded = cv2.imdecode(np.frombuffer(base64.b64decode(im['base64']), np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(decoded.shape[:2], (im['height'], 127))
        self.assertEqual((im['original_width'], im['original_height']), (320, 240))
        p = np.array([83.75, 162.25])
        scale = np.array([im['display_to_original']['scale_x'], im['display_to_original']['scale_y']])
        displayed = (p + .5) / scale - .5
        np.testing.assert_allclose((displayed + .5) * scale - .5, p)
        original = encoded_image(self.image, None)
        self.assertEqual(original['display_to_original']['scale_x'], 1)

    def test_stale_preview_and_any_reference_frame(self):
        old = self.service.preview_calibration(self.sid, 0, POINTS, ORIENTATION)
        self.confirm(2)
        self.assertCode('stale_preview', self.service.confirm_calibration, self.sid,
                        preview_id=old['preview_id'], reviewer='test', orientation_confirmed=True)
        run = self.service.process_video(self.sid, end_frame=3)
        self.assertEqual(run['status'], 'completed')
        self.assertEqual(run['processed_frames'], 2)
        self.assertEqual(run['unprocessed_prefix'], [0, 1])
        self.assertCode('frame_not_processed', self.service.get_frame_results, self.sid, 1)

    def test_persistence_requires_matching_source_and_reconfirmation(self):
        self.confirm()
        saved = self.service.save_calibration(self.sid)
        sid = self.service.create_session(self.path, rights_confirmed=True)['session_id']
        preview = self.service.load_calibration(sid, saved['calibration_id'])
        self.assertTrue(preview['confirmation_required'])
        self.assertCode('calibration_not_confirmed', self.service.process_video, sid)
        self.service.confirm_calibration(sid, preview_id=preview['preview_id'], reviewer='test', orientation_confirmed=True)
        self.assertEqual(self.service.process_video(sid, end_frame=0)['status'], 'completed')
        other = self.folder / 'other.avi'
        video_file(other, [255-self.image] * 4)
        other_id = self.service.create_session(other, rights_confirmed=True)['session_id']
        self.assertCode('calibration_source_mismatch', self.service.load_calibration, other_id, saved['calibration_id'])

    def test_tampered_calibration_and_changed_video_rejected(self):
        self.confirm()
        cid = self.service.save_calibration(self.sid)['calibration_id']
        path = self.service.storage / 'calibrations' / (cid+'.json')
        saved = json.loads(path.read_text()); saved['fit']['H_court_to_image'][0][2] += 30
        path.write_text(json.dumps(saved))
        self.assertCode('invalid_calibration', self.service.load_calibration, self.sid, cid)
        with self.path.open('ab') as stream: stream.write(b'changed')
        self.assertCode('source_changed', self.service.get_frame, self.sid, 0)

    def test_external_fixture_maps_footpoint_not_bbox_center(self):
        self.confirm()
        self.service.process_video(self.sid, end_frame=0, external_detections={'0': [BOX]}, detection_source='fixture')
        result = self.service.get_frame_results(self.sid, 0)
        jsonschema.validate(result, FRAME_RESULT_SCHEMA)
        player = result['players'][0]
        np.testing.assert_allclose(player['footpoint'], [160, 117.5])
        np.testing.assert_allclose(player['court_xy'], [.5, .5], atol=1e-6)
        self.assertEqual(player['player_id'], 'external_7')
        self.assertEqual(player['source'], 'fixture')
        self.assertFalse(result['coordinate_system']['physical_dimensions_verified'])

    def test_invalid_detections_homographies_and_extrapolation(self):
        fit = named_calibration(POINTS, ORIENTATION, 320, 240)['fit']
        H = np.array(fit['H_image_to_court'])
        cases = [(dict(BOX, confidence=.1), H), (dict(BOX, xyxy=[1, 2, 3, 240]), H),
                 (dict(BOX, xyxy=[-1, 2, 30, 40]), H), (dict(BOX, confidence=float('nan')), H),
                 (BOX, None), (BOX, np.zeros((3, 3))), (BOX, np.diag([0., 0., 1.])),
                 (BOX, np.eye(2)), (dict(BOX, xyxy=[2, 2, 8, 10]), H)]
        for box, homography in cases:
            p = map_player(box, 320, 240, homography, 'fixture')
            self.assertEqual(p['mapping_status'], 'rejected')
            self.assertIsNone(p['court_xy'])
        p = map_player(dict(BOX, xyxy=[140, 140, 180, 190], player_id=None), 320, 240, H, 'fixture')
        self.assertEqual(p['mapping_status'], 'mapped_extrapolated')
        self.assertIsNone(p['player_id'])

    def test_unavailable_detector_is_not_fabricated_empty_success(self):
        self.confirm()
        run = self.service.process_video(self.sid, end_frame=1)
        self.assertEqual(run['status'], 'completed')
        result = self.service.get_frame_results(self.sid, 1)
        self.assertTrue(result['registration']['valid'])
        self.assertEqual(result['detection']['status'], 'detector_unavailable')
        self.assertEqual(result['players'], [])
        self.assertFalse(result['detection']['player_exclusion_available'])
        detector = optional_local_detector(self.folder/'nonexistent.pt', self.folder/'settings')
        self.assertEqual(detector.detect(self.image, 0, 0).status, 'detector_unavailable')

    def test_malformed_saved_calibration_has_contract_error(self):
        self.confirm()
        cid = self.service.save_calibration(self.sid)['calibration_id']
        path = self.service.storage/'calibrations'/(cid+'.json')
        saved = json.loads(path.read_text()); saved.pop('points')
        path.write_text(json.dumps(saved))
        self.assertCode('invalid_calibration', self.service.load_calibration, self.sid, cid)
        path.write_text('{bad json')
        self.assertCode('invalid_calibration', self.service.load_calibration, self.sid, cid)

    def test_schema_rejects_valid_coordinates_on_failed_registration(self):
        self.confirm()
        self.service.process_video(self.sid, end_frame=0, external_detections={0: [BOX]})
        result = self.service.get_frame_results(self.sid, 0)
        result['registration'].update(valid=False, H_image_to_local=None, H_local_to_image=None,
                                      paint_corners=None, reinitialization_required=True, status='rejected')
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(result, FRAME_RESULT_SCHEMA)

    def test_existing_detector_adapter_and_failure(self):
        class Existing:
            def predict(self, frame):
                return [Detection('player', .8, (140, 85, 180, 117.5)), Detection('ball', .9, (1, 1, 3, 3))]
        adapter = ExistingDetectorAdapter(Existing())
        batch = adapter.detect(self.image, 0, 0)
        self.assertEqual(len(batch.detections), 1)
        self.assertIsNone(batch.detections[0]['player_id'])
        class Broken:
            def detect(self, *args): raise RuntimeError('fixture detector failed')
        self.service.detector = Broken(); self.confirm()
        self.service.process_video(self.sid, end_frame=0)
        result = self.service.get_frame_results(self.sid, 0)
        self.assertEqual(result['detection']['status'], 'detector_error')
        self.assertEqual(result['players'], [])

    def test_missing_external_frame_does_not_mean_no_people(self):
        self.confirm()
        self.service.process_video(self.sid, end_frame=1, external_detections={0: []})
        self.assertEqual(self.service.get_frame_results(self.sid, 0)['detection']['status'], 'available')
        self.assertEqual(self.service.get_frame_results(self.sid, 1)['detection']['status'], 'detector_unavailable')

    def test_cut_stops_processing_and_explicit_reinitialization_works(self):
        path = self.folder/'cut.avi'
        video_file(path, [self.image, np.zeros_like(self.image), self.image, self.image])
        sid = self.service.create_session(path, rights_confirmed=True)['session_id']; self.confirm(sid=sid)
        run = self.service.process_video(sid, external_detections={0: [BOX], 1: [BOX]})
        self.assertEqual(run['status'], 'reinitialization_required')
        self.assertEqual(run['processed_frames'], 2)
        result = self.service.get_frame_results(sid, 1)
        self.assertFalse(result['registration']['valid'])
        self.assertIsNone(result['registration']['H_image_to_local'])
        self.assertIsNone(result['players'][0]['court_xy'])
        self.assertCode('frame_not_processed', self.service.get_frame_results, sid, 2)
        self.confirm(2, sid=sid)
        self.assertCode('frame_not_processed', self.service.get_frame_results, sid, 0)
        self.assertEqual(self.service.process_video(sid)['processed_frames'], 2)

    def test_timestamp_gap_latches_without_stale_mapping(self):
        self.confirm()
        cal = deepcopy(self.service._session(self.sid).calibration)
        cap = cv2.VideoCapture(str(self.path)); ok, im = cap.read(); cap.release(); self.assertTrue(ok)
        engine = FrameProcessor(cal)
        self.assertTrue(engine.process_frame(0, 0., im)['registration']['valid'])
        failed = engine.process_frame(2, .08, im, detections=[BOX])
        self.assertEqual(failed['registration']['status'], 'rejected')
        self.assertIsNone(failed['players'][0]['court_xy'])
        latched = engine.process_frame(3, .12, im)
        self.assertEqual(latched['registration']['status'], 'reinitialization_required')

    def test_changed_reference_pixels_or_resolution_rejected(self):
        self.confirm()
        cal = deepcopy(self.service._session(self.sid).calibration)
        for image in [np.zeros_like(self.image), self.image[:200]]:
            result = FrameProcessor(cal).process_frame(0, 0., image, detections=[BOX])
            self.assertFalse(result['registration']['valid'])
            self.assertIsNone(result['players'][0]['court_xy'])

    def test_short_run_does_not_satisfy_later_range_and_busy_guard(self):
        self.confirm(); self.service.process_video(self.sid, end_frame=0)
        self.assertCode('frame_not_processed', self.service.get_frame_results, self.sid, 3)
        run = self.service.process_video(self.sid, end_frame=3)
        self.assertEqual(run['processed_frames'], 4)
        self.service._session(self.sid).busy = True
        self.assertCode('session_busy', self.service.preview_calibration, self.sid, 0, POINTS, ORIENTATION)
        self.service._session(self.sid).busy = False

    @unittest.skipUnless(importlib.util.find_spec('fastapi'), 'Optional HTTP dependencies not installed')
    def test_http_full_workflow_upload_and_schema(self):
        from fastapi.testclient import TestClient
        from courtvision.backend.http_api import create_app
        with TestClient(create_app(self.service, allowed_video_roots=[self.folder])) as client:
            self.assertEqual(client.get('/health').status_code, 200)
            self.assertIn('/sessions/{session_id}/process', client.get('/openapi.json').json()['paths'])
            uploaded = client.post('/videos?filename=fixture.avi', content=self.path.read_bytes(), headers={'Content-Type': 'application/octet-stream'})
            self.assertEqual(uploaded.status_code, 201)
            created = client.post('/sessions', json={'video_source': uploaded.json()['video_source'], 'rights_confirmed': True})
            self.assertEqual(created.status_code, 201)
            sid = created.json()['session_id']; prefix = '/sessions/'+sid
            self.assertEqual(client.get(prefix+'/frames/0?max_width=160').json()['image']['width'], 160)
            body = dict(frame_index=0, four_points=POINTS, orientation=ORIENTATION)
            preview = client.post(prefix+'/calibration/preview', json=body)
            self.assertEqual(preview.status_code, 200)
            confirmed = client.post(prefix+'/calibration/confirm', json=dict(
                preview_id=preview.json()['preview_id'], reviewer='test', orientation_confirmed=True))
            self.assertEqual(confirmed.status_code, 200)
            saved = client.post(prefix+'/calibrations').json()
            run = client.post(prefix+'/process', json=dict(end_frame=0, external_detections={'0': [BOX]}, detection_source='fixture'))
            self.assertEqual(run.status_code, 202)
            for _ in range(100):
                state = client.get(prefix).json()['processing']['status']
                if state not in {'queued', 'processing'}: break
                time.sleep(.01)
            self.assertEqual(state, 'completed')
            result = client.get(prefix+'/results/0').json()
            jsonschema.validate(result, client.get('/schemas/frame-result').json())
            self.assertEqual(result['players'][0]['mapping_status'], 'mapped')
            loaded = client.post(prefix+'/calibrations/'+saved['calibration_id']+'/load')
            self.assertTrue(loaded.json()['confirmation_required'])
            self.assertEqual(client.post(prefix+'/process', json={}).status_code, 409)
            self.assertEqual(client.post(prefix+'/calibration/preview', json=dict(body, frame_index=True)).status_code, 422)
            self.assertEqual(client.post('/sessions', json={'video_source': '../outside.avi'}).status_code, 403)
            self.assertEqual(client.post('/videos?filename=bad.txt', content=b'hi').status_code, 400)

    @unittest.skipUnless(importlib.util.find_spec('fastapi'), 'Optional HTTP dependencies not installed')
    def test_upload_limit_keeps_partial_unusable(self):
        from fastapi.testclient import TestClient
        from courtvision.backend.http_api import create_app
        with TestClient(create_app(self.service, upload_limit_bytes=3)) as client:
            response = client.post('/videos?filename=fixture.avi', content=b'1234')
            self.assertEqual(response.status_code, 413)
            self.assertEqual(list((self.service.storage/'uploads').glob('*.avi')), [])


if __name__ == '__main__':
    unittest.main()
