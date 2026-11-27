"""Verify saved inputs and add playback times, without running any model."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'videos/practice_session_01_camera_a_first_330s.mov'
MEDIA_DIR = ROOT / 'outputs/recorded_app_v1'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def matches_saved_hash(path, expected):
    """True if the file, or the same text with the other line-ending convention, has the recorded SHA-256.

    The saved input hashes were taken on a Windows checkout (CRLF line endings). Git stores these JSON files with
    LF, and Mac/Linux checkouts keep LF, so the exact bytes differ while the content is identical. Any other
    change, including an edited value, still fails. Binary files must match exactly.
    """
    if digest(path) == expected:
        return True
    data = Path(path).read_bytes()
    if b'\0' in data:
        return False
    lf = data.replace(b'\r\n', b'\n')
    return any(hashlib.sha256(text).hexdigest() == expected for text in (lf, lf.replace(b'\n', b'\r\n')))


def load_review(root=ROOT, snapshot_name='combined_recorded_v6.json'):
    root = Path(root)
    if snapshot_name not in {'combined_recorded_v1.json','combined_recorded_v2.json','combined_recorded_v3.json','combined_recorded_v4.json','combined_recorded_v5.json','combined_recorded_v6.json'}:
        raise ValueError('Choose a known recorded snapshot version.')
    snapshot = root / 'integration/results' / snapshot_name
    data = json.loads(snapshot.read_text(encoding='utf-8'))
    if data['schema_version'] != 'courtvision.combined_recorded.v1':
        raise ValueError('Unsupported combined result format.')
    for relative, expected in data['input_sha256'].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()) or not matches_saved_hash(path, expected):
            raise ValueError(f'Saved input changed: {relative}')
    events = json.loads((root / 'outputs/live_development_replay_v1/all_frames_events.json').read_text())
    protocol = json.loads((root / 'outputs/live_development_replay_v1/protocol.json').read_text())
    if protocol['video_sha256'] != data['source_sha256']:
        raise ValueError('The playback source does not match the results.')
    by_id = {event['prediction_id']: event for event in events}
    ids = [row['shot_id'] for row in data['records']]
    if len(by_id) != len(events) or len(set(ids)) != len(ids) or set(ids) != set(by_id):
        raise ValueError('Shot identifiers must be unique and match the saved replay.')
    data = deepcopy(data)
    for row in data['records']:
        event = by_id[row['shot_id']]
        if row['source_sha256'] != data['source_sha256']:
            raise ValueError('Mixed source videos in the combined results.')
        expected = event['predicted'] if event['predicted'] in {'made', 'missed'} else 'unknown'
        if row['shooting']['outcome'] != expected:
            raise ValueError('A displayed outcome differs from the saved GRU prediction.')
        # Event ticks are 30 Hz; release frames use the original video FPS.
        release = row['shooter']['release_frame']
        row['playback'] = {
            'start_seconds': max(0, event['start_tick'] / 30 - 0.75),
            'end_seconds': event['emitted_tick'] / 30 + 1.0,
            'decision_seconds': event['emitted_tick'] / 30,
            'release_seconds': None if release is None else release / data['fps'],
        }
    data['snapshot_sha256'] = digest(snapshot)
    data['snapshot_name'] = snapshot_name
    data['source_name'] = SOURCE.name
    return data


def verified_media(data, directory=MEDIA_DIR):
    directory = Path(directory) / data['source_sha256'][:12]
    video, manifest = directory / 'review.mp4', directory / 'manifest.json'
    if not video.exists() or not manifest.exists():
        return None
    info = json.loads(manifest.read_text())
    if info['source_sha256'] != data['source_sha256'] or digest(video) != info['video_sha256']:
        raise ValueError('Review cache changed. Inspect it before preparing a new copy.')
    return video
