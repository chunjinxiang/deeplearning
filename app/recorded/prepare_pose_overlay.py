"""Prepare original or locally regenerated keypoints for recorded playback."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import numpy as np
from .data import ROOT,SOURCE,digest,load_review,matches_saved_hash
from .pose_overlay import MANIFEST,local_overlay_directory,validate_arrays


def main():
    review=load_review()
    selection_path=ROOT/'outputs/integration_full_recorded_v1/pose_selection.json'
    selection=json.loads(selection_path.read_text(encoding='utf-8'))
    protocol_path=ROOT/'outputs/live_development_replay_v1/protocol.json'
    protocol=json.loads(protocol_path.read_text(encoding='utf-8'))
    if selection['source_sha256']!=review['source_sha256'] or protocol['video_sha256']!=review['source_sha256']:
        raise ValueError('Wrong pose/video source.')
    shots={}
    for record in review['records']:
        sid=record['shot_id'];p=ROOT/f'outputs/integration_full_recorded_v1/pose_keypoints/{sid}.npz'
        with np.load(p,allow_pickle=False) as z:
            quality=validate_arrays(z,sid,review['source_name'],review['fps'])
            model=str(z['model'])
        relative=p.relative_to(ROOT).as_posix();hashed=digest(p)
        if relative in review['input_sha256'] and hashed!=review['input_sha256'][relative]:
            raise ValueError('Existing snapshot pose cache changed.')
        available=(quality['status']=='ok' and not quality.get('ambiguous') and
            record['shooter'].get('player') is not None and
            record['shooter']['player']==selection['identity'].get(sid) and
            record['pose']['status']!='not_processed')
        reason=('Saved shooter pose available.' if available else
                quality.get('reason') or 'Shooter identity was not verified for this pose extraction.')
        shots[sid]=dict(cache=relative,sha256=hashed,extractor=model,
                       status='available' if available else 'unavailable',reason=reason)
    result=dict(schema_version='courtvision.pose_overlay.v1',source_sha256=review['source_sha256'],
        snapshot_sha256=review['snapshot_sha256'],source_size=protocol['source_size'],
        selection_sha256=digest(selection_path),protocol_sha256=digest(protocol_path),shots=shots,
        purpose='Inventory of existing native-pixel pose caches for recorded UI display. No model outputs changed.')
    target=ROOT/MANIFEST
    if target.exists():
        if json.loads(target.read_text(encoding='utf-8'))!=result:
            raise ValueError('Registered evidence changed; inspect before creating a new manifest.')
    else:target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(f"Registered {sum(s['status']=='available' for s in shots.values())}/{len(shots)} eligible overlays. No inference or training.")


def publish_local(staging, queries, review, registered):
    folder = local_overlay_directory(ROOT, review['source_sha256'])
    files = folder / 'files'
    files.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for query in queries:
        sid = query['shot_uid']
        cache = staging / (sid + '.npz')
        with np.load(cache, allow_pickle=False) as z:
            validate_arrays(z, sid, review['source_name'], review['fps'])
            if str(z['model']) != registered['shots'][sid]['extractor']:
                raise ValueError(f'Unexpected pose model for {sid}')
        sha = digest(cache)
        target = files / (sha + '.npz')
        try:
            os.link(cache, target)
        except FileExistsError:
            if digest(target) != sha:
                raise ValueError(f'Damaged local cache for {sid}')
        hashes[sid] = sha
    inventory = {k: registered[k] for k in ('source_sha256', 'snapshot_sha256', 'selection_sha256')}
    inventory['shots'] = hashes
    with tempfile.NamedTemporaryFile(mode='w', dir=folder, delete=False) as tmp:
        json.dump(inventory, tmp, indent=2)
    Path(tmp.name).replace(folder / 'manifest.json')


def regenerate(device):
    import pandas as pd
    from courtvision.pose import extract

    review = load_review()
    registered = json.loads((ROOT / MANIFEST).read_text())
    selection = ROOT / 'outputs/integration_full_recorded_v1/pose_selection.json'
    if (digest(SOURCE) != review['source_sha256'] or
            registered['source_sha256'] != review['source_sha256'] or
            registered['snapshot_sha256'] != review['snapshot_sha256'] or
            not matches_saved_hash(selection, registered['selection_sha256'])):
        raise ValueError('Recording, snapshot or shot selection differs from the registered review.')
    selected = json.loads(selection.read_text())
    by_id = {q['shot_uid']: q for q in selected['queries']}
    queries = []
    for row in review['records']:
        sid = row['shot_id']
        if registered['shots'][sid]['status'] != 'available':
            continue
        if not row['shooter']['player'] or row['shooter']['player'] != selected['identity'][sid]:
            raise ValueError(f'Shooter identity differs for {sid}')
        queries.append({**by_id[sid], 'video_path': str(SOURCE.relative_to(ROOT))})
    folder = local_overlay_directory(ROOT, review['source_sha256'])
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        staging = Path(tmp)
        extract.extract_shots(pd.DataFrame(queries), staging, staging/'quality.csv', device=device,
                              batch_size=4 if device == 'mps' else extract.BATCH)
        publish_local(staging, queries, review, registered)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--regenerate', action='store_true', help='Run the frozen pose model on the verified recording.')
    parser.add_argument('--device', default='cpu', help='Inference device for regeneration, e.g. mps or cpu.')
    args = parser.parse_args()
    if args.regenerate:
        regenerate(args.device)
    else:
        main()
