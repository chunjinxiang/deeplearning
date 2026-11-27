"""Contract checks for presentation: preserve saved results and withheld fields."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from fastapi.testclient import TestClient
from app.recorded.data import ROOT, digest, load_review, verified_media
from app.recorded.server import create_app


class RecordedAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.review = load_review()

    def test_all_shots_keep_original_components(self):
        original = json.loads((ROOT / 'integration/results' / self.review['snapshot_name']).read_text())
        self.assertEqual(len(self.review['records']), 44)
        for displayed, saved in zip(self.review['records'], original['records']):
            for component in ['shooting', 'shooter', 'pose', 'court']:
                self.assertEqual(displayed[component], saved[component])
        self.assertAlmostEqual(self.review['records'][0]['playback']['start_seconds'], .45)
        self.assertAlmostEqual(self.review['records'][2]['playback']['release_seconds'], 547 / self.review['fps'])

    def test_shot_three_identity_does_not_invent_score_or_location(self):
        client = TestClient(create_app(self.review))
        row = client.get('/api/shots/all_frames_003').json()
        self.assertEqual(row['shooter']['player'], 'navy')
        self.assertIsNone(row['pose']['consistency_score'])
        self.assertIsNone(row['court']['xy'])
        self.assertEqual(row['shooting']['outcome'], 'made')

    def test_unprocessed_shots_and_missing_media_are_explicit(self):
        # Archived six-shot snapshot still demonstrates the unprocessed state.
        old = load_review(snapshot_name='combined_recorded_v1.json')
        client = TestClient(create_app(old))
        row = client.get('/api/shots/all_frames_007').json()
        self.assertEqual(row['pose']['status'], 'not_processed')
        self.assertEqual(row['court']['status'], 'not_processed')
        self.assertFalse(client.get('/api/review').json()['media_available'])
        self.assertEqual(client.get('/media/review.mp4').status_code, 404)
        self.assertEqual(client.get('/api/shots/not-a-shot').status_code, 404)
        self.assertEqual(client.post('/api/review', json={}).status_code, 405)
        self.assertEqual(client.get('/').status_code, 200)

    def test_video_range_requests_support_seeking(self):
        with tempfile.TemporaryDirectory() as tmp:
            media = Path(tmp) / 'sample.mp4'
            media.write_bytes(b'0123456789')
            client = TestClient(create_app(self.review, media))
            response = client.get('/media/review.mp4', headers={'Range': 'bytes=2-5'})
            self.assertEqual(response.status_code, 206)
            self.assertEqual(response.content, b'2345')
            self.assertEqual(response.headers['content-range'], 'bytes 2-5/10')

    def test_modified_media_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / self.review['source_sha256'][:12]
            folder.mkdir()
            media = folder / 'review.mp4'
            media.write_bytes(b'original')
            (folder / 'manifest.json').write_text(json.dumps({
                'source_sha256': self.review['source_sha256'], 'video_sha256': digest(media)}))
            self.assertEqual(verified_media(self.review, tmp), media)
            media.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                verified_media(self.review, tmp)

    def test_checkout_without_private_caches_uses_verified_replay_times(self):
        snapshot = Path('integration/results') / self.review['snapshot_name']
        replay = Path('data/live_development_replay_v1')
        tracked = [Path(name) for name in self.review['input_sha256']
                   if not name.startswith('outputs/')]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path in [snapshot, *tracked, replay / 'protocol.json', replay / 'matched_attempts.csv']:
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / path, root / path)
            review = load_review(root)
            self.assertEqual(review['records'], self.review['records'])
            with (root / replay / 'matched_attempts.csv').open('a') as stream:
                stream.write('modified')
            with self.assertRaisesRegex(ValueError, 'matched_attempts.csv'):
                load_review(root)
            changed = json.loads((root / snapshot).read_text())
            changed['records'][0]['court']['xy'] = [0, 0]
            (root / snapshot).write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, 'Saved snapshot changed'):
                load_review(root)

    def test_modified_input_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'integration/results'
            folder.mkdir(parents=True)
            data = deepcopy(self.review)
            data['input_sha256'] = {'changed.json': 'incorrect-hash'}
            (Path(tmp) / 'changed.json').write_text('{}')
            (folder / self.review['snapshot_name']).write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'Saved input changed'):
                load_review(tmp)


if __name__ == '__main__':
    unittest.main()
