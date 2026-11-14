"""Prepare an explicitly sample-only profile from existing disjoint recorded references."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd
from app.live.form import ReferenceStore
from courtvision.pose import live,release


def main():
    folder=ROOT/'outputs/integration_recorded_v1'
    selection=json.loads((folder/'pose_selection.json').read_text())
    index=pd.read_csv(ROOT/'data/pose/shot_index.csv').set_index('shot_uid')
    windows=[];used=[];hashes={}
    for uid in selection['reference_uids']:
        r=index.loc[uid]
        if r.player_id!='navy':continue
        # The bundled sample is the first 600 frames; no sample query can be a reference.
        assert r.start_frame>600
        p=folder/'pose_keypoints'/f'{uid}.npz'
        with np.load(p,allow_pickle=False) as z:
            if json.loads(str(z['quality']))['status']!='ok':continue
            found=release.own_shot_release(z['frame_indices'],z['times'],z['keypoints'],int(r.start_frame),int(r.end_frame),side='left')
            if not found.found:continue
            w,reason=live.shot_window(z['times'],z['keypoints'],found.time,'left')
        if w is not None and np.isfinite(w).all():
            windows.append(w);used.append(uid);hashes[p.relative_to(ROOT).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
    store=ReferenceStore();key='sample_navy_v1'
    if store.path(key).with_suffix('.json').exists():
        info,existing=store.load(key,'sample');assert np.array_equal(existing,np.asarray(windows));print('Verified existing sample profile:',info['count']);return
    info=store.save('Practice sample: navy (provisional)','left',windows,
        {'source':'Existing recorded integration references, after the 20-second sample.',
         'shot_uids':used,'source_hashes':hashes,'not_good_form_labels':True},sample_only=True,key=key)
    print('Created sample-only references:',info['count'],used)
if __name__=='__main__':main()
