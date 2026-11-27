"""Verify saved inputs and add playback times, without running any model."""
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'videos/practice_session_01_camera_a_first_330s.mov'
MEDIA_DIR = ROOT / 'outputs/recorded_app_v1'


# SHA-256 of the published snapshots with their original line endings.
SNAPSHOTS = {
    'combined_recorded_v1.json': '124948c47977c4d4851f9fcaf391c880979bbc022b0551c08b40f4e90358cd30',
    'combined_recorded_v2.json': '77598f00af0663373b2864c6b359dea60bb79a3704158def1da89bdf4ce14807',
    'combined_recorded_v3.json': 'e7106ad7640471f29751d9eb3495102b127a5f065b306051f322dda741ad0eb6',
    'combined_recorded_v4.json': 'bd20de7a4c2ba66f761af1fbb24a6626fdbdc834f2143f2e1282ae6b2d8ca60e',
    'combined_recorded_v5.json': 'b20cad7b04dac5323cdb685592bfe52d63e459a54d49a051ee1001aa1ca2abf1',
    'combined_recorded_v6.json': '0e89f582cd0c87c1caea82d16439bf812bc9973a5841a9fe00f197ee05e572e5',
}
REPLAY = Path('outputs/live_development_replay_v1')
PUBLISHED_REPLAY = Path('data/live_development_replay_v1')
PROTOCOL_SHA256 = 'bc30463037893766a50205fb679b4aa26a67a826182983d5a37e15d6fc8be75b'
MATCHED_ATTEMPTS_SHA256 = 'f78de0a8bade6af108cf28c05b83328c07cfae436666f7d54a92ead9f6062cc4'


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


def published_events(root):
    # The published table preserves the proposal and emission times from replay.
    # Its ground-truth label times are intentionally unused.
    table = root / PUBLISHED_REPLAY / 'matched_attempts.csv'
    if not matches_saved_hash(table, MATCHED_ATTEMPTS_SHA256):
        raise ValueError('Saved input changed: matched_attempts.csv')
    with table.open(encoding='utf-8', newline='') as stream:
        return [
            {'prediction_id': row['prediction_id'], 'predicted': row['predicted'],
             'start_tick': round(float(row['proposal_start_seconds']) * 30),
             'emitted_tick': round(float(row['emitted_seconds']) * 30)}
            for row in csv.DictReader(stream) if row['mode'] == 'all_frames'
        ]


def load_review(root=ROOT, snapshot_name='combined_recorded_v6.json'):
    root = Path(root)
    if snapshot_name not in SNAPSHOTS:
        raise ValueError('Choose a known recorded snapshot version.')
    snapshot = root / 'integration/results' / snapshot_name
    data = json.loads(snapshot.read_text(encoding='utf-8'))
    if data['schema_version'] != 'courtvision.combined_recorded.v1':
        raise ValueError('Unsupported combined result format.')
    for relative, expected in data['input_sha256'].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError(f'Invalid saved input path: {relative}')
        # The release snapshot contains the final results from these private caches.
        # Check any caches installed locally. A clean checkout can use the snapshot alone.
        if path.is_relative_to((root / 'outputs').resolve()) and not path.exists():
            continue
        if not matches_saved_hash(path, expected):
            raise ValueError(f'Saved input changed: {relative}')
    if not matches_saved_hash(snapshot, SNAPSHOTS[snapshot_name]):
        raise ValueError(f'Saved snapshot changed: {snapshot_name}')
    event_file = root / REPLAY / 'all_frames_events.json'
    events = json.loads(event_file.read_text()) if event_file.exists() else published_events(root)
    protocol_path = root / REPLAY / 'protocol.json'
    if not protocol_path.exists():
        protocol_path = root / PUBLISHED_REPLAY / 'protocol.json'
        if not matches_saved_hash(protocol_path, PROTOCOL_SHA256):
            raise ValueError('Saved input changed: protocol.json')
    protocol = json.loads(protocol_path.read_text())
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
    data['snapshot_sha256'] = SNAPSHOTS[snapshot_name]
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
