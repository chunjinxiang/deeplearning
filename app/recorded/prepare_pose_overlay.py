"""Register existing pose caches for read-only playback; no inference or training."""
import json
import numpy as np
from .data import ROOT,digest,load_review
from .pose_overlay import MANIFEST,validate_arrays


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


if __name__=='__main__':main()
