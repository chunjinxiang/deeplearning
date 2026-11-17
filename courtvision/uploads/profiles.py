"""Reviewed reference data only; fitting model weights is never permitted."""
import numpy as np
from .storage import ROOT, read, write, sha

SAMPLE_PROFILE = 'bundled_sample_navy_v1'


def list_profiles(store):
    from app.live.form import ReferenceStore
    profiles = ReferenceStore(store.root / 'profiles')
    rows = profiles.list()
    for row in rows:
        provenance = read(profiles.path(row['id']).with_suffix('.json'))['provenance']
        row.update(player=provenance.get('player'), camera_setup=provenance.get('camera_setup'))
    if (ROOT / 'outputs/live_form_profiles_v1/sample_navy_v1.json').is_file():
        rows.append(dict(id=SAMPLE_PROFILE, name='Bundled practice sample only: navy', hand='left', count=10,
                         sample_only=True, player='navy', camera_setup='practice-sample-camera-a'))
    return rows


def load_compatible(store, settings, source_hash=None):
    from app.live.form import ReferenceStore
    if settings['profile_id'] == SAMPLE_PROFILE:
        if source_hash != read(ROOT / 'app/live/sample_court.json')['sample_sha256']:
            raise ValueError('The bundled profile is compatible only with the exact 20-second practice sample. Enrol your own profile for another video.')
        if settings['hand'] != 'left' or settings['player'] != 'navy' or settings['camera_setup'] != 'practice-sample-camera-a':
            raise ValueError('Sample profile requires navy, left hand, camera setup practice-sample-camera-a.')
        info, refs = ReferenceStore().load('sample_navy_v1', 'sample')
        # Verify the supplied references are disjoint from the 20-second sample.
        import csv
        labels = {int(r['shot_id']):r for r in csv.DictReader((ROOT / 'data/independent_test/shot_ground_truth_v2.csv').open())}
        for uid in info['provenance']['shot_uids']:
            label = labels[int(uid.rsplit('_', 1)[1])]
            if int(label['start_frame']) <= 600 or label['video_id'] != 'practice_session_01_camera_a_first_330s.mov':
                raise ValueError('Bundled references overlap the sample or use a different recording.')
        info['provenance']['assessment_source_sha256'] = source_hash
        return info, refs
    profiles = ReferenceStore(store.root / 'profiles')
    info, refs = profiles.load(settings['profile_id'], 'upload')
    provenance = info['provenance']
    if any(provenance.get(k) != settings.get(k) for k in ('player', 'camera_setup')) or info['hand'] != settings['hand']:
        raise ValueError('Reference player, hand or camera setup differs. Enrol a compatible profile.')
    if provenance.get('preprocessing') != 'v1-upper-48-hand-normalised':
        raise ValueError('Reference preprocessing is incompatible; enrol a new profile.')
    from .pipeline import asset_metadata
    current = asset_metadata()['sha256']
    if any(current.get(p) != h for p, h in provenance['pose_assets'].items()):
        raise ValueError('Reference pose model versions differ; restore matching assets or enrol again.')
    return info, refs


def assessment_allowed(profile, source_hash, release):
    provenance = profile['provenance']
    if profile.get('sample_only'):
        return source_hash == provenance.get('assessment_source_sha256')
    return source_hash != provenance['source_sha256'] or (release is not None and release > provenance['last_reference_release'] + 1.3)


def enrol(store, run_id, ids, reviewed, runtime=None):
    from app.live.form import ReferenceStore, FrozenFormRuntime
    if reviewed is not True or not isinstance(ids, list) or any(not isinstance(x, str) for x in ids) or not 10 <= len(ids) <= 20 or len(set(ids)) != len(ids):
        raise ValueError('Review and select 10–20 distinct usable shots of the same player and camera setup.')
    folder = store.path('runs', run_id)
    manifest = read(folder / 'manifest.json')
    if manifest['state'] != 'completed':
        raise ValueError('Wait for a completed analysis before reviewing enrolment shots.')
    if sha(folder / 'checksums.json') != manifest['checksums_sha256']:
        raise ValueError('Reference integrity manifest changed; create a new run.')
    hashes = read(folder / 'checksums.json')
    for name in ('results.json', 'reference_candidates.npz', 'provenance.json'):
        if name not in hashes or sha(folder / name) != hashes[name]:
            raise ValueError('Reference evidence missing or changed; analyse again.')
    results = read(folder / 'results.json')
    rows = {r['shot_id']:r for r in results['records']}
    times, windows = [], []
    with np.load(folder / 'reference_candidates.npz', allow_pickle=False) as cache:
        for sid in ids:
            if sid not in rows or not rows[sid]['pose']['eligible_reference'] or sid not in cache:
                raise ValueError('One of the selected attempts is not a usable enrolment shot.')
            at = rows[sid]['playback']['release_seconds']
            if any(abs(at - other) <= 1.3 for other in times):
                raise ValueError('Reference motion windows overlap; choose separate shots.')
            times.append(at)
            windows.append(cache[sid])
    (runtime or FrozenFormRuntime('cpu')).build(windows)
    settings = results['settings']
    assets = read(folder / 'provenance.json')['sha256']
    info = ReferenceStore(store.root / 'profiles').save(settings['player'], settings['hand'], windows,
        dict(player=settings['player'], camera_setup=settings['camera_setup'], source_sha256=results['source_sha256'],
             run_id=run_id, shot_ids=ids, last_reference_release=max(times),
             preprocessing='v1-upper-48-hand-normalised',
             pose_assets={p:h for p,h in assets.items() if 'pose' in p or 'form_assets' in p},
             review='User reviewed complete actions, shooter identity, hand and fixed camera setup.'))
    return info
