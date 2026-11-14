"""User inference admission tests. Only generated media is opened or uploaded."""
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from courtvision.backend import CourtVisionService, BackendError
from courtvision.backend import video_inputs as inputs
from courtvision.backend.detection import DetectionBatch
from courtvision.court_registration_v2.core import digest, read_json
from courtvision.court_registration_v2.video_tracking import NAMES
from tools import backend_walkthrough as ui


POINTS = {n: dict(x=x, y=y, visibility='visible') for n, (x, y) in
          zip(NAMES, [(80, 65), (240, 65), (80, 170), (240, 170)])}
ORIENTATION = dict(visible_end='end_0', end_anchor='generated basket',
                   side_0_anchor='generated wall', side_1_anchor='generated entrance')


class FixtureDetector:
    def detect(self, frame, index, timestamp):
        return DetectionBatch([dict(xyxy=[140, 85, 180, 117.5], confidence=.9)], source='synthetic_test_only')


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.path = self.folder / 'new_user_recording.mp4'
        self.frame = np.random.default_rng(34).integers(40, 210, (240, 320, 3), dtype=np.uint8)
        writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*'mp4v'), 25., (320, 240))
        self.assertTrue(writer.isOpened())
        for _ in range(4): writer.write(self.frame)
        writer.release()
        self.service = CourtVisionService(self.folder / 'service', detector=FixtureDetector())

    def tearDown(self):
        self.service.close()
        self.tmp.cleanup()

    def assertCode(self, code, fn, *args, **kwargs):
        with self.assertRaises(BackendError) as caught: fn(*args, **kwargs)
        self.assertEqual(caught.exception.code, code)

    def confirm(self, sid):
        p = self.service.preview_calibration(sid, 0, POINTS, ORIENTATION)
        return self.service.confirm_calibration(sid, preview_id=p['preview_id'],
            reviewer='synthetic fixture', orientation_confirmed=True)

    def registry(self, **overrides):
        group = dict(court_group_id='synthetic_only', recording_id='protected_fixture.mp4',
                     source_sha256=digest(self.path), split='quarantine')
        group.update(overrides)
        path = self.folder / 'restrictions.json'
        path.write_text(json.dumps(dict(groups=[group], images=[])))
        return patch.object(inputs, 'REGISTRY', path)

    def test_unregistered_video_declaration_identity_native_grid_and_mapping(self):
        before = digest(inputs.REGISTRY)
        session = self.service.create_session(self.path, rights_confirmed=True, declared_by='Fixture author')
        sid = session['session_id']; a = session['admission']
        self.assertEqual(session['calibration_status'], 'required')
        self.assertEqual((session['video']['width'], session['video']['height']), (320, 240))
        self.assertEqual(session['video']['video_sha256'], digest(self.path))
        self.assertEqual(a['kind'], 'user_declaration')
        self.assertFalse(a['grants_dataset_eligibility'])
        self.assertNotIn('evidence', a)
        self.assertEqual(read_json(self.service._session(sid).folder / 'admission.json')['session_id'], sid)
        self.assertCode('calibration_not_confirmed', self.service.process_video, sid)
        self.confirm(sid)
        self.assertEqual(self.service.process_video(sid, end_frame=3)['status'], 'completed')
        result = self.service.get_frame_results(sid, 3)
        self.assertEqual(result['source_sha256'], digest(self.path))
        np.testing.assert_allclose(result['players'][0]['court_xy'], [.5, .5], atol=.01)
        self.assertEqual(digest(inputs.REGISTRY), before)

    def test_without_attestation_records_source_only_and_optional_label(self):
        session = self.service.create_session(self.path, declared_by='Optional fixture label')
        a = session['admission']
        self.assertEqual(a['kind'], 'user_provided')
        self.assertEqual(a['rights_attestation'], 'not_provided')
        self.assertEqual(a['session_label'], 'Optional fixture label')
        self.assertEqual(a['source_sha256'], digest(self.path))
        for key in ['statement', 'affirmed', 'declared_by', 'evidence']:
            self.assertNotIn(key, a)
        self.assertFalse(a['grants_dataset_eligibility'])
        self.assertEqual(session['processing']['status'], 'not_started')
        self.assertIsNone(self.service.create_session(self.path)['admission']['session_label'])

    def test_optional_attestation_remains_strict(self):
        with patch.object(inputs, 'inspect_video') as decode:
            for value in [None, 1, 'true']:
                with self.subTest(value=value), self.assertRaises(BackendError):
                    self.service.create_session(self.path, rights_confirmed=value)
            decode.assert_not_called()
        self.assertEqual(self.service.sessions, {})

    def test_unsupported_missing_empty_and_corrupt_inputs(self):
        for name, content, code in [('unsupported.txt', b'abc', 'invalid_video'),
                                     ('empty.mp4', b'', 'video_size_limit'),
                                     ('broken.mov', b'not a video', 'invalid_video')]:
            path = self.folder / name; path.write_bytes(content)
            with self.subTest(name=name):
                self.assertCode(code, self.service.create_session, path, rights_confirmed=True)
        self.assertCode('invalid_video', self.service.create_session, self.folder / 'absent.mp4', rights_confirmed=True)
        self.assertEqual(self.service.sessions, {})

    def test_size_and_native_resolution_limits(self):
        self.service.max_video_bytes = 3
        with patch.object(inputs.cv2, 'VideoCapture') as decoder:
            self.assertCode('video_size_limit', self.service.create_session, self.path, rights_confirmed=True)
            decoder.assert_not_called()
        self.service.max_video_bytes = inputs.MAX_VIDEO_BYTES
        with patch.object(inputs.cv2, 'VideoCapture') as decoder, patch.object(inputs, 'inspect_video') as inspect:
            decoder.return_value.get.return_value = 100000
            self.assertCode('video_resolution_limit', self.service.create_session, self.path, rights_confirmed=True)
            decoder.return_value.release.assert_called_once()
            inspect.assert_not_called()

    def test_native_resolution_disagreement_fails(self):
        with patch.object(inputs.cv2, 'VideoCapture') as decoder:
            decoder.return_value.isOpened.return_value = True
            values = {cv2.CAP_PROP_FRAME_WIDTH: 320, cv2.CAP_PROP_FRAME_HEIGHT: 240,
                      cv2.CAP_PROP_FPS: 25., cv2.CAP_PROP_FRAME_COUNT: 4}
            decoder.return_value.get.side_effect = values.get
            decoder.return_value.read.return_value = (True, np.zeros((120, 160, 3), np.uint8))
            self.assertCode('invalid_video', self.service.create_session, self.path, rights_confirmed=True)

    def test_source_mutation_during_admission_fails(self):
        real = inputs.inspect_video
        def changed(path):
            info = real(path)
            with path.open('ab') as f: f.write(b'changed')
            return info
        with patch.object(inputs, 'inspect_video', side_effect=changed):
            self.assertCode('source_changed', self.service.create_session, self.path, rights_confirmed=True)

    def test_changed_baseline_bytes_rejected_before_decode(self):
        with patch.object(inputs, 'BASELINE', self.path), patch.object(inputs.cv2, 'VideoCapture') as decoder:
            self.assertCode('baseline_source_mismatch', self.service.create_session, self.path)
            decoder.assert_not_called()

    def test_same_size_replacement_cannot_bypass_processing_hash_check(self):
        sid = self.service.create_session(self.path, rights_confirmed=True)['session_id']
        self.confirm(sid)
        stat = self.path.stat()
        with self.path.open('r+b') as stream:
            stream.seek(-1, 2); old = stream.read(1)
            stream.seek(-1, 2); stream.write(bytes([old[0] ^ 1]))
        os.utime(self.path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        self.assertCode('source_changed', self.service.process_video, sid, end_frame=0)
        self.assertCode('frame_not_processed', self.service.get_frame_results, sid, 0)

    def test_known_restricted_names_block_without_payload_access(self):
        for name in ['test2.mp4', 'test3.mp4', 'test4.mp4']:
            with self.subTest(name=name), patch.object(inputs, 'digest') as hashing, \
                 patch.object(inputs.cv2, 'VideoCapture') as decoder:
                self.assertCode('source_restricted', self.service.create_session,
                                inputs.ROOT / 'data/videos' / name)
                hashing.assert_not_called(); decoder.assert_not_called()

    def test_real_restriction_hash_metadata_blocks_renamed_inputs_before_decode(self):
        # Inject stored identifiers against generated media, never read the real protected files.
        groups = read_json(inputs.REGISTRY)['groups']
        for name in ['test2.mp4', 'test3.mp4', 'test4.mp4']:
            sha = next(g['source_sha256'] for g in groups if g.get('recording_id') == name)
            with self.subTest(name=name), patch.object(inputs, 'digest', return_value=sha), \
                 patch.object(inputs.cv2, 'VideoCapture') as decoder:
                self.assertCode('source_restricted', self.service.create_session, self.path)
                decoder.assert_not_called()

    def test_renamed_synthetic_protected_bytes_are_blocked(self):
        renamed = self.folder / 'innocent_name.mov'; renamed.write_bytes(self.path.read_bytes())
        for split in ['quarantine', 'test', 'excluded_by_user']:
            with self.subTest(split=split), self.registry(split=split), patch.object(inputs.cv2, 'VideoCapture') as decoder:
                self.assertCode('source_restricted', self.service.create_session, renamed)
                decoder.assert_not_called()

    def test_unverified_training_license_is_not_an_inference_whitelist(self):
        # Synthetic metadata only. No unverified stock media is accessed.
        with self.registry(split='train', usage_status='unverified'):
            session = self.service.create_session(self.path, rights_confirmed=True)
            self.assertFalse(session['admission']['grants_dataset_eligibility'])

    def test_explicit_restriction_and_heldout_override_train_split(self):
        for overrides in [dict(split='train', held_out=True),
                          dict(split='train', usage_status='explicit_restriction_pending_authorization')]:
            with self.registry(**overrides):
                self.assertCode('source_restricted', self.service.create_session, self.path, rights_confirmed=True)

    def test_invalid_recalibration_cannot_reuse_prior_preview_or_positions(self):
        sid = self.service.create_session(self.path, rights_confirmed=True)['session_id']
        self.confirm(sid)
        self.service.process_video(sid, end_frame=0)
        self.assertIsNotNone(self.service.get_frame_results(sid, 0)['players'][0]['court_xy'])
        pending = self.service.preview_calibration(sid, 0, POINTS, ORIENTATION)
        bad = deepcopy(POINTS); bad[NAMES[0]]['x'] = -1
        self.assertCode('invalid_calibration', self.service.preview_calibration, sid, 0, bad, ORIENTATION)
        self.assertCode('stale_preview', self.service.confirm_calibration, sid,
                        preview_id=pending['preview_id'], reviewer='tester', orientation_confirmed=True)
        self.assertCode('calibration_not_confirmed', self.service.process_video, sid)
        self.assertCode('frame_not_processed', self.service.get_frame_results, sid, 0)
        self.confirm(sid)
        self.service.reset_calibration(sid)
        self.assertCode('calibration_not_confirmed', self.service.process_video, sid)

    def test_safe_picker_returns_exact_file_and_cancel_preserves_no_selection(self):
        with patch('tkinter.Tk') as root, patch('tkinter.filedialog.askopenfilename', return_value=str(self.path)) as dialog:
            self.assertEqual(ui.choose_video(), self.path.resolve())
            self.assertEqual(dialog.call_args.kwargs['parent'], root.return_value)
            root.return_value.destroy.assert_called_once()
        with patch('tkinter.Tk'), patch('tkinter.filedialog.askopenfilename', return_value=''):
            self.assertIsNone(ui.choose_video())

    def test_headless_picker_failure_has_local_kernel_guidance(self):
        import tkinter
        with patch('tkinter.Tk', side_effect=tkinter.TclError('no desktop')):
            with self.assertRaisesRegex(RuntimeError, 'local desktop'):
                ui.choose_video()

    def test_walkthrough_new_selection_empty_no_baseline_annotation_read(self):
        def service(folder, **kwargs): return CourtVisionService(folder, detector=FixtureDetector())
        with patch.object(ui, 'ROOT', self.folder), patch.object(ui, 'CourtVisionService', side_effect=service), \
             patch.object(ui, 'read_json', side_effect=AssertionError('No historical annotation needed')):
            run = ui.WalkthroughRun(self.path, 'B', output_root=self.folder/'run')
            try:
                self.assertEqual(run.points, {})
                run.reference(0)
                self.assertEqual(run.points, {})
                self.assertEqual(run.orientation, {})
                self.assertEqual(run.session['video']['video_sha256'], digest(self.path))
                self.assertEqual(run.session['admission']['rights_attestation'], 'not_provided')
            finally: run.close()
        with self.assertRaises(ValueError): ui.WalkthroughRun(self.path, 'A', rights_confirmed=True)

    @unittest.skipUnless(importlib.util.find_spec('fastapi'), 'Optional HTTP dependencies not installed')
    def test_http_declaration_corruption_limits_and_reupload_restrictions(self):
        from fastapi.testclient import TestClient
        from courtvision.backend.http_api import create_app
        with TestClient(create_app(self.service, allowed_video_roots=[self.folder])) as client:
            upload = client.post('/videos?filename=my_game.mp4', content=self.path.read_bytes())
            self.assertEqual(upload.status_code, 201)
            source = upload.json()['video_source']
            opened = client.post('/sessions', json=dict(video_source=source))
            self.assertEqual(opened.status_code, 201)
            self.assertEqual(opened.json()['admission']['rights_attestation'], 'not_provided')
            self.assertNotIn('affirmed', opened.json()['admission'])
            self.assertEqual(client.post('/sessions', json=dict(video_source=source, rights_confirmed='true')).status_code, 422)
            created = client.post('/sessions', json=dict(video_source=source, rights_confirmed=True, declared_by='Fixture author'))
            self.assertEqual(created.status_code, 201)
            self.assertEqual(created.json()['video']['video_sha256'], digest(self.path))
            sid = created.json()['session_id']
            self.assertEqual(created.json()['admission']['kind'], 'user_declaration')
            self.assertEqual(client.post(f'/sessions/{sid}/calibration/reset').status_code, 200)
            bad = client.post('/videos?filename=corrupt.mov', content=b'corrupt')
            self.assertEqual(client.post('/sessions', json=dict(video_source=bad.json()['video_source'], rights_confirmed=True)).status_code, 400)
            for name in ['test2.mp4', 'test3.mp4', 'test4.mp4']:
                self.assertEqual(client.post('/videos', params=dict(filename=name), content=b'synthetic').status_code, 403)
            with self.registry(split='test'), patch.object(inputs.cv2, 'VideoCapture') as decoder:
                before = set((self.service.storage / 'uploads').iterdir())
                blocked = client.post('/videos?filename=renamed.mov', content=self.path.read_bytes())
                self.assertEqual(blocked.status_code, 403)
                self.assertEqual(set((self.service.storage / 'uploads').iterdir()), before)
                decoder.assert_not_called()
            self.assertEqual(client.post('/videos?filename=empty.mp4', content=b'').status_code, 400)
            self.assertEqual(list((self.service.storage / 'uploads').glob('*.part')), [])


if __name__ == '__main__': unittest.main()
