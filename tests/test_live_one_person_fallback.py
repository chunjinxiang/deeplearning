"""One-person pose fallback (docs/data/one_person_fallback_v1): an optional switch, off by default. Off must be byte-identical to the code
before it; on, a shot whose ball-to-hand chain failed is a "pose-only estimate" only with exactly one person in view, the selected shooter,
and a pose release in the shot window."""
import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from app.live import form
from app.live.form import SCORERS, FrozenFormRuntime, LiveFormFeedback, sequence_for_event
from test_pose_live import stream

ROOT = Path(__file__).resolve().parents[1]
BASE_COMMIT = 'bc24a87'                        # pose/scorer-choice: the code before the fallback


def base_form():
    source = subprocess.run(['git', '-C', str(ROOT), 'show', f'{BASE_COMMIT}:app/live/form.py'], capture_output=True, text=True)
    if source.returncode:
        return None
    path = Path(tempfile.mkdtemp()) / 'base_form.py'
    path.write_text(source.stdout, encoding='utf-8')
    spec = importlib.util.spec_from_file_location('app.live.base_fallback_form', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = ROOT
    return module


def history(people=1, selections=None, boxes=True):
    """Rows of one selected shooter making one shot (synthetic poses at 30 fps), as LiveFormFeedback.record writes them."""
    times, track_boxes, keypoints = stream(1)
    rows = []
    for i, (t, b, k) in enumerate(zip(times, track_boxes, keypoints)):
        row = dict(time=float(t), selection=(selections[i] if selections else 1), raw=k.tolist(), box=b.tolist())
        if boxes:
            row['boxes'] = [['player', *b.tolist()]]
        row['people'] = people(i) if callable(people) else people
        rows.append(row)
    return rows


def release_time(rows):
    from courtvision.pose import live_assoc
    at, _ = live_assoc.pose_release_in_window([r['time'] for r in rows], [r['raw'] for r in rows], 0.0, rows[-1]['time'], 'right')
    return at


def as_bytes(result):
    result = dict(result)
    window = result.pop('window', None)
    return json.dumps(result, sort_keys=True, default=str).encode() + (np.asarray(window).tobytes() if window is not None else b'')


class RuleTests(unittest.TestCase):
    def setUp(self):
        self.rows = history()
        self.at = release_time(self.rows)
        self.event = {'id': 1, 'start_seconds': self.at - 0.2, 'end_seconds': self.at + 0.6}

    def test_off_is_byte_identical_to_the_code_before(self):
        base = base_form()
        if base is None:
            self.skipTest('git or the base commit is not available')
        cases = [history(), history(people=2), history(selections=[1] * 40 + [2] * 200), history(boxes=False)]
        for rows in cases:
            at = release_time(rows) or 1.5
            for event in ({'id': 1, 'start_seconds': at - 0.2, 'end_seconds': at + 0.6}, {'id': 2, 'start_seconds': 0.0, 'end_seconds': 0.3}):
                stripped = [{k: v for k, v in r.items() if k != 'people'} for r in rows]       # off: rows carry no count
                self.assertEqual(as_bytes(base.sequence_for_event(stripped, event, [], 'right')), as_bytes(sequence_for_event(stripped, event, [], 'right')))
                self.assertEqual(as_bytes(sequence_for_event(rows, event, [], 'right')), as_bytes(sequence_for_event(rows, event, [], 'right', fallback=False)))

    def test_off_the_ball_chain_failure_stays_unmatched_with_its_reason(self):
        result = sequence_for_event(self.rows, self.event, [], 'right')
        self.assertEqual(result['status'], 'unmatched')
        self.assertNotIn('pose_only', result)

    def test_on_one_selected_person_with_a_release_is_a_pose_only_estimate(self):
        result = sequence_for_event(self.rows, self.event, [], 'right', fallback=True)
        self.assertEqual(result['status'], 'associated_estimate')
        self.assertTrue(result['pose_only'])
        self.assertEqual((result['match_basis'], result['label']), ('pose_only', 'pose-only estimate'))
        self.assertIn('Pose-only estimate', result['reason'])
        self.assertIsNotNone(result['window'])
        self.assertAlmostEqual(result['release_seconds'], self.at)

    def test_on_a_second_person_at_any_frame_of_the_window_refuses(self):
        frames = [i for i, r in enumerate(self.rows) if self.at - 1.0 <= r['time'] <= self.at + 0.3]
        for frame in (frames[0], frames[len(frames) // 2], frames[-1]):
            rows = history(people=lambda i, f=frame: 2 if i == f else 1)
            result = sequence_for_event(rows, self.event, [], 'right', fallback=True)
            self.assertEqual(result['status'], 'unmatched', frame)
            self.assertNotIn('pose_only', result)

    def test_on_no_count_reselection_or_a_release_outside_the_window_refuses(self):
        self.assertEqual(sequence_for_event(history(people=None), self.event, [], 'right', fallback=True)['status'], 'unmatched')
        switch = next(i for i, r in enumerate(self.rows) if r['time'] >= self.at - 0.5)
        reselected = history(selections=[1] * switch + [2] * (len(self.rows) - switch))
        self.assertEqual(sequence_for_event(reselected, self.event, [], 'right', fallback=True)['status'], 'unmatched')
        late = {'id': 3, 'start_seconds': self.at + 1.5, 'end_seconds': self.at + 2.0}
        self.assertEqual(sequence_for_event(self.rows, late, [], 'right', fallback=True)['status'], 'unmatched')

    def test_on_a_ball_chain_match_is_unchanged(self):
        rows = history(boxes=False)
        wrist = [(r['time'], r['raw'][10]) for r in rows if abs(r['time'] - self.at) <= 0.2]
        positions = [(round(t * 30), w[0], w[1]) for t, w in wrist]
        off, on = sequence_for_event(rows, self.event, positions, 'right'), sequence_for_event(rows, self.event, positions, 'right', fallback=True)
        self.assertEqual(off['status'], 'associated_estimate')
        self.assertEqual(as_bytes(off), as_bytes(on))


class FeedbackTests(unittest.TestCase):
    def feedback(self, on, runtime=None, references=None):
        rows = history()
        at = release_time(rows)
        feedback = LiveFormFeedback(True, 'Player', 'right', runtime, references=references, pose_only_fallback=on)
        feedback.history.extend(rows)
        return feedback, {'id': 1, 'start_seconds': at - 0.2, 'end_seconds': at + 0.6}

    def test_pose_only_shots_are_never_reference_candidates(self):
        feedback, event = self.feedback(True, runtime=SimpleNamespace(scorer='v1-upper', build=lambda r: None))
        row = feedback.snapshot([event])['events'][0]
        self.assertTrue(row['pose_only'])
        self.assertFalse(row['eligible_reference'])
        self.assertIn('never used as a reference', row['pose_reason'])

    def test_the_switch_shows_in_the_panel_only_when_on(self):
        on, event = self.feedback(True)
        off, _ = self.feedback(False)
        self.assertTrue(on.snapshot([event])['pose_only_fallback'])
        self.assertNotIn('pose_only_fallback', off.snapshot([event]))

    def test_the_preview_records_the_count_only_when_on(self):
        pose = SimpleNamespace(selection_id=1, selected=[0, 0, 1, 1], raw_keypoints=[[0, 0, 1]] * 17, person_count=1)
        on, off = LiveFormFeedback(True, pose_only_fallback=True), LiveFormFeedback(True)
        on.record(0.0, pose, [])
        off.record(0.0, pose, [])
        self.assertEqual(on.history[-1]['people'], 1)
        self.assertNotIn('people', off.history[-1])

    def test_each_form_scorer_scores_a_pose_only_window(self):
        windows = np.load(ROOT / 'tests/fixtures/pose_scorer_windows.npz')
        rows = history()
        at = release_time(rows)
        window = sequence_for_event(rows, {'id': 1, 'start_seconds': at - 0.2, 'end_seconds': at + 0.6}, [], 'right', fallback=True)['window']
        for scorer in SCORERS:
            if form.asset_problem(scorer) is not None:
                continue
            card = FrozenFormRuntime('cpu', scorer).build(windows['references']).score(window)
            self.assertTrue(0 <= card['score'] <= 100, scorer)


class PersonCountTests(unittest.TestCase):
    def test_the_preview_counts_people_in_view_conservatively(self):
        from test_live_selection import BLUE, RED, Scene
        from app.live.pose import SelectedPersonPreview
        scene = Scene()
        scene.people, scene.pose_visible, scene.duplicate = {'shooter': (400, 400, RED)}, {'shooter'}, {'shooter'}
        preview = SelectedPersonPreview(SimpleNamespace(predict=scene.poses), True)
        view = preview.update(scene.frame(), 0, scene.boxes())
        preview.select(view['frame_id'], 1)
        preview.update(scene.frame(), 1 / 30, scene.boxes())
        self.assertEqual(preview.person_count, 1)                      # one person, duplicate boxes merged
        scene.people['other'] = (1000, 400, BLUE)                      # a second person, with no pose: still counted
        preview.update(scene.frame(), 2 / 30, scene.boxes())
        self.assertEqual(preview.person_count, 2)
        self.assertNotIn('people_in_view', preview.snapshot())          # the browser snapshot is unchanged


class UploadTests(unittest.TestCase):
    def run_upload(self, on):
        from test_upload_workflow import UploadTests as Base, settings as base_settings
        from courtvision.uploads.pipeline import run_analysis
        from courtvision.uploads.storage import Store, read
        case = Base('test_vfr_original_pts_playback_and_frame_identity')
        case.store = Store(tempfile.mkdtemp())
        source, _ = case.source()
        raw = dict(event_id=9, emitted_tick=6, positions=[])

        class Session:
            def __init__(self, models, width, model_name):
                self.recovery = SimpleNamespace(events=[raw])
            def update_detections(self, detections, seconds):
                pass
            def finish(self):
                return dict(events=[dict(id=9, start_seconds=0, end_seconds=.2, predicted='made', reason='neural_model', ending_complete=True, terminal=False)])
        chosen = dict(base_settings(), pose_enabled=True, hand='right', shooter_box=[1, 1, 30, 40], player='Player', camera_setup='room')
        if on:
            chosen['pose_only_fallback'] = True
        association = dict(status='associated_estimate', selection_id=1, release_seconds=0.1, contact_ticks=[], window=np.zeros((48, 17, 3)), pose_reason='',
                           reason='Pose-only estimate: the ball-to-hand chain failed (x); only the selected shooter was in view.', pose_only=True,
                           match_basis='pose_only', label='pose-only estimate') if on else dict(status='unmatched', reason='Flight motion is implausibly discontinuous.', window=None)
        run = case.store.create('runs', state='queued', upload_id=source.name, settings=chosen, device='cpu')
        with mock.patch('app.live.form.FrozenFormRuntime', return_value=SimpleNamespace(scorer='v1-upper', scorer_label=SCORERS['v1-upper'], build=lambda r: None)), \
                mock.patch('app.live.pose.FrozenPoseDetector', return_value=SimpleNamespace(predict=lambda image: [], imgsz=1280)), \
                mock.patch('app.live.form.sequence_for_event', return_value=association) as matched:
            result = run_analysis(case.store, run, lambda **kw: None, lambda: None,
                                  loader=lambda: (SimpleNamespace(detector=SimpleNamespace(predict=lambda image: [])), Session))
        return result, read(run / 'provenance.json'), matched

    def test_on_labels_the_record_and_provenance_and_never_offers_a_reference(self):
        result, provenance, matched = self.run_upload(True)
        self.assertTrue(matched.call_args.kwargs['fallback'])
        self.assertEqual(provenance['pose_only_fallback']['label'], 'pose-only estimate')
        record = result['records'][0]
        self.assertEqual(record['shooter']['identity_basis'], 'selected_person_pose_only')
        self.assertEqual((record['pose']['pose_only'], record['pose']['label']), (True, 'pose-only estimate'))
        self.assertFalse(record['pose']['eligible_reference'])

    def test_off_adds_nothing(self):
        result, provenance, matched = self.run_upload(False)
        self.assertFalse(matched.call_args.kwargs['fallback'])
        self.assertNotIn('pose_only_fallback', provenance)
        record = result['records'][0]
        self.assertEqual(record['shooter']['identity_basis'], 'selected_person_ball_release')
        self.assertNotIn('pose_only', record['pose'])

    def test_settings_reject_a_non_boolean_switch(self):
        from courtvision.uploads.settings import validate
        with self.assertRaises(ValueError):
            validate({'model': 'gru', 'pose_enabled': False, 'court_enabled': False, 'pose_only_fallback': 'yes'}, {'frame_count': 1, 'width': 10, 'height': 10})


if __name__ == '__main__':
    unittest.main()
