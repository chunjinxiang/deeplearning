"""Form scorer choice in the dashboard (V1 upper, V1 upper + A, A). Scoring tests use the frozen fits and skip where they aren't present; the
choice, missing-file and settings tests always run. Windows: 9 references and 5 later shots of old own footage (keypoints only)."""
import importlib.util
import json
import os
import pickle
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from app.live import form
from app.live.form import DEFAULT_SCORER, SCORERS, FrozenFormRuntime, ReferenceStore
from app.live.service import DashboardLiveService, LiveError

ROOT = Path(__file__).resolve().parents[1]
WINDOWS = np.load(ROOT / 'tests/fixtures/pose_scorer_windows.npz')
REFERENCES, QUERIES = WINDOWS['references'], WINDOWS['queries']
BASE_COMMIT = 'f15b9d8'                       # feature/live-pose-court before the choice: V1 upper only
FROZEN_NAMES = {'v1-upper': 'V1 upper', 'deep': 'V1 upper + A', 'upper': 'A'}


def available(scorer):
    return form.asset_problem(scorer) is None


def card_bytes(card):
    card = dict(card)
    deviation = card.pop('map', None)
    return json.dumps(card, sort_keys=True, default=lambda v: np.asarray(v).tolist()).encode() + (np.asarray(deviation).tobytes() if deviation is not None else b'')


class ScoringTests(unittest.TestCase):
    def test_v1_upper_cards_are_byte_identical_to_before(self):
        if not available('v1-upper'):
            self.skipTest('the frozen V1 upper fit is not on this machine')
        source = subprocess.run(['git', '-C', str(ROOT), 'show', f'{BASE_COMMIT}:app/live/form.py'], capture_output=True, text=True)
        if source.returncode:
            self.skipTest('git or the base commit is not available')
        path = Path(tempfile.mkdtemp()) / 'base_form.py'
        path.write_text(source.stdout, encoding='utf-8')
        spec = importlib.util.spec_from_file_location('app.live.base_form', path)
        base = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(base)
        base.ROOT = ROOT                                     # the base module reads the same frozen assets
        before = base.FrozenFormRuntime('cpu').build(REFERENCES)
        after = FrozenFormRuntime('cpu').build(REFERENCES)
        for window in QUERIES:
            self.assertEqual(card_bytes(before.score(window)), card_bytes(after.score(window)))

    def test_each_scorer_matches_courtvision_pose_scoring_exactly(self):
        from courtvision.pose import deep_last, frozen, live
        record = json.loads((ROOT / 'data/pose/frozen_models.json').read_text(encoding='utf-8'))['scorers']
        with open(ROOT / 'outputs/pose/models/b2_final.pkl', 'rb') as f:
            identity = pickle.load(f)
        with open(ROOT / 'outputs/pose/models/upper_final_lower.pkl', 'rb') as f:
            legs = pickle.load(f)
        for scorer, name in FROZEN_NAMES.items():
            with self.subTest(scorer=scorer):
                if not available(scorer):
                    self.skipTest(f'{SCORERS[scorer]}: frozen fit not on this machine')
                mapping = live.load_score_calibration(ROOT / record[name]['mapping']['file'])
                if scorer == 'upper':
                    # The frozen A fit: upper_final_a.pkl is byte-identical to it (same sha256 as the freeze record).
                    self.assertEqual(form.sha(ROOT / 'outputs/pose/models/upper_final_a.pkl'), record['A']['fit_sha256'])
                    with open(ROOT / 'outputs/pose/models/upper_final_a.pkl', 'rb') as f:
                        model = pickle.load(f)
                else:
                    model = frozen.saved_fit(name, 'cpu')
                    model = deep_last.FusionDistance(model) if scorer == 'deep' else model
                own = live.FormScorer(REFERENCES, b2=model, calibration=mapping, legs=legs, identity=identity)
                runtime = FrozenFormRuntime('cpu', scorer)
                self.assertEqual(runtime.scorer_label, SCORERS[scorer])
                dashboard = runtime.build(REFERENCES)
                for window in QUERIES:
                    self.assertEqual(card_bytes(own.score(window)), card_bytes(dashboard.score(window)))

    def test_one_profile_works_with_every_scorer_and_the_sample_stays_sample_only(self):
        store = ReferenceStore(tempfile.mkdtemp())
        info = store.save('Old own player', 'right', np.concatenate([REFERENCES, QUERIES[:1]]), {'test': True})
        _, references = store.load(info['id'], 'camera')
        for scorer in SCORERS:
            if available(scorer):
                card = FrozenFormRuntime('cpu', scorer).build(references).score(QUERIES[4])
                self.assertTrue(0 <= card['score'] <= 100)
        sample = ROOT / 'outputs/live_form_profiles_v1/sample_navy_v1.json'
        if sample.is_file():
            self.assertTrue(json.loads(sample.read_text(encoding='utf-8'))['sample_only'])
            with self.assertRaises(ValueError):
                ReferenceStore().load('sample_navy_v1', 'camera')


class MissingFileTests(unittest.TestCase):
    def linked_root(self, leave_out):
        """A copy of the project's form assets made of hard links, without ``leave_out``."""
        root = Path(tempfile.mkdtemp())
        for name in form.form_assets():
            source = ROOT / name
            if name == leave_out or not source.is_file():
                continue
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(source, root / name)
            except OSError:
                (root / name).write_bytes(source.read_bytes())
        (root / 'app/live').mkdir(parents=True, exist_ok=True)
        (root / 'app/live/form_assets.json').write_bytes((ROOT / 'app/live/form_assets.json').read_bytes())
        return root

    def test_a_missing_fit_disables_only_that_choice(self):
        root = self.linked_root('outputs/pose/models/frozen/v1-upper-plus-a.pkl')
        with mock.patch.object(form, 'ROOT', root):
            status = {s['id']: s for s in form.scorer_status()}
            self.assertFalse(status['deep']['available'])
            self.assertIn('V1 upper + A - fusion is unavailable on this machine: missing outputs/pose/models/frozen/v1-upper-plus-a.pkl',
                          status['deep']['message'])
            self.assertIn('V1 upper - deep, default still works', status['deep']['message'])
            with self.assertRaises(ValueError):
                FrozenFormRuntime('cpu', 'deep')
            if (ROOT / 'outputs/pose/models/frozen/v1-upper.pkl').is_file():
                self.assertTrue(status['v1-upper']['available'])
                self.assertTrue(status['upper']['available'])

    def test_a_missing_mapping_disables_a_only(self):
        root = self.linked_root('data/pose/score_calibration_upper.json')
        with mock.patch.object(form, 'ROOT', root):
            self.assertIn('missing data/pose/score_calibration_upper.json', form.asset_problem('upper'))
            self.assertIsNone(form.asset_problem('v1-upper') if (ROOT / 'outputs/pose/models/frozen/v1-upper.pkl').is_file() else None)

    def test_unknown_scorer_is_refused(self):
        with self.assertRaises(ValueError):
            FrozenFormRuntime('cpu', 'b2')


class ServiceChoiceTests(unittest.TestCase):
    def service(self, fail=()):
        from test_dashboard_live import LiveSession, fixture
        calls = []

        def loader(device, scorer=DEFAULT_SCORER):
            calls.append(scorer)
            if scorer in fail:
                raise ValueError(f'{SCORERS[scorer]} is unavailable on this machine: missing a file. {SCORERS[DEFAULT_SCORER]} still works.')
            return SimpleNamespace(scorer=scorer, scorer_label=SCORERS[scorer], build=lambda references: None)
        service = DashboardLiveService('cpu', loader=lambda: (fixture(), LiveSession), form_loader=loader,
                                       pose_loader=lambda device: SimpleNamespace(predict=lambda image: [], imgsz=1280),
                                       reference_store=ReferenceStore(tempfile.mkdtemp()))
        return service, calls

    def start(self, service, **form_options):
        return service.start('gru', pose_enabled=True, form_options={'enabled': True, 'name': 'Player', 'hand': 'right', 'source': 'camera',
                                                                     **form_options})

    def test_each_choice_reaches_the_runtime_and_names_the_scorer(self):
        service, calls = self.service()
        for scorer, label in SCORERS.items():
            view = self.start(service, scorer=scorer)
            self.assertEqual((view['feedback']['scorer'], view['feedback']['scorer_label']), (scorer, label))
            self.assertIn(label, view['feedback']['model'])
        self.assertEqual(calls, list(SCORERS))
        self.assertEqual(self.start(service)['feedback']['scorer'], DEFAULT_SCORER)            # no choice: the default

    def test_an_invalid_choice_is_refused(self):
        service, _ = self.service()
        with self.assertRaises(LiveError) as caught:
            self.start(service, scorer='b2')
        self.assertEqual(caught.exception.status, 400)

    def test_an_unavailable_choice_is_refused_and_v1_upper_still_starts(self):
        service, _ = self.service(fail={'deep'})
        with self.assertRaises(LiveError) as caught:
            self.start(service, scorer='deep')
        self.assertEqual(caught.exception.status, 503)
        self.assertIn('Form scorer unavailable', str(caught.exception))
        self.assertEqual(self.start(service, scorer='v1-upper')['feedback']['scorer'], 'v1-upper')

    def test_cards_are_labelled_with_their_scorer(self):
        feedback = form.LiveFormFeedback(True, 'Player', 'right', SimpleNamespace(scorer='upper', scorer_label=SCORERS['upper'],
                                                                                   build=lambda refs: SimpleNamespace(score=lambda w: {'score': 70.0, 'sentence': 'ok', 'phases': {}})),
                                         references=REFERENCES)
        with mock.patch.object(form, 'sequence_for_event', return_value=dict(status='associated_estimate', reason='ok', window=QUERIES[0],
                                                                             release_seconds=1.0, pose_reason='')):
            view = feedback.snapshot([{'id': 1, 'start_seconds': 0.0, 'end_seconds': 2.0}])
        self.assertEqual((view['events'][0]['scorer'], view['events'][0]['scorer_label']), ('upper', SCORERS['upper']))
        self.assertEqual(view['scorer_label'], SCORERS['upper'])


class UploadChoiceTests(unittest.TestCase):
    MEDIA = {'frame_count': 100, 'width': 1280, 'height': 720}

    def settings(self, **extra):
        return {'model': 'gru', 'pose_enabled': True, 'court_enabled': False, 'setup_frame': 0, 'hand': 'right',
                'shooter_box': [100, 100, 300, 600], 'player': 'Player', 'camera_setup': 'room', 'basket': [600, 50, 700, 150],
                'shooting': [0, 0, 1280, 720], **extra}

    def test_upload_settings_take_the_scorer_and_default_to_v1_upper(self):
        from courtvision.uploads.settings import validate
        with mock.patch('app.live.regions.ShootingRegions.configure', return_value=None), mock.patch.object(form, 'asset_problem', return_value=None):
            self.assertEqual(validate(self.settings(), self.MEDIA)['scorer'], DEFAULT_SCORER)
            self.assertEqual(validate(self.settings(scorer='upper'), self.MEDIA)['scorer'], 'upper')
            with self.assertRaises(ValueError):
                validate(self.settings(scorer='b2'), self.MEDIA)
        with mock.patch('app.live.regions.ShootingRegions.configure', return_value=None), \
                mock.patch.object(form, 'asset_problem', side_effect=lambda s: 'missing' if s == 'deep' else None):
            with self.assertRaises(ValueError):
                validate(self.settings(scorer='deep'), self.MEDIA)

    def test_an_upload_run_records_its_scorer_in_provenance_and_on_each_card(self):
        from test_upload_workflow import UploadTests, settings as base_settings
        from courtvision.uploads.pipeline import run_analysis
        from courtvision.uploads.storage import Store, read
        case = UploadTests('test_vfr_original_pts_playback_and_frame_identity')
        case.store = Store(tempfile.mkdtemp())
        source, media = case.source()
        raw = dict(event_id=9, emitted_tick=6, positions=[])

        class Session:
            def __init__(self, models, width, model_name):
                self.recovery = SimpleNamespace(events=[raw])
            def update_detections(self, detections, seconds):
                pass
            def finish(self):
                return dict(events=[dict(id=9, start_seconds=0, end_seconds=.2, predicted='made', reason='neural_model', ending_complete=True, terminal=False)])
        chosen = dict(base_settings(), pose_enabled=True, hand='right', shooter_box=[1, 1, 30, 40], player='Player', camera_setup='room', scorer='upper')
        runtime = SimpleNamespace(scorer='upper', scorer_label=SCORERS['upper'], build=lambda refs: None)
        run = case.store.create('runs', state='queued', upload_id=source.name, settings=chosen, device='cpu')
        with mock.patch('app.live.form.FrozenFormRuntime', return_value=runtime) as built,                 mock.patch('app.live.pose.FrozenPoseDetector', return_value=SimpleNamespace(predict=lambda image: [], imgsz=1280)):
            result = run_analysis(case.store, run, lambda **kw: None, lambda: None,
                                  loader=lambda: (SimpleNamespace(detector=SimpleNamespace(predict=lambda image: [])), Session))
        self.assertEqual(built.call_args.args[1:], ('upper',))
        provenance = read(run / 'provenance.json')
        self.assertEqual((provenance['pose_scorer']['id'], provenance['pose_scorer']['label']), ('upper', SCORERS['upper']))
        self.assertEqual(set(provenance['pose_scorer']['frozen_sha256']), set(form.required_assets('upper')))
        shot = result['records'][0]['pose']
        self.assertEqual((shot['scorer'], shot['scorer_label'], shot['model']), ('upper', SCORERS['upper'], 'Frozen ' + SCORERS['upper']))

    def test_the_selects_are_in_the_page(self):
        page = (ROOT / 'app/recorded/static/index.html').read_text(encoding='utf-8')
        for select in ('live-form-scorer', 'upload-scorer'):
            self.assertIn(f'id="{select}"', page)
            for scorer, label in SCORERS.items():
                self.assertIn(f'<option value="{scorer}">{label}</option>', page)
        self.assertIn("scorer:el('upload-scorer')", (ROOT / 'app/recorded/static/upload.js').read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
