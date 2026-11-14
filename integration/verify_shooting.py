"""Re-score the saved development replay in the ORIGINAL shooting environment.

python -m integration.verify_shooting
No YOLO inference, training, geometric outcome decisions, or cache overwrites.
"""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
from courtvision.trajectory_classifier import FrozenTrajectoryScorer

ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def main():
    folder=ROOT/'outputs/live_development_replay_v1'
    protocol=json.loads((folder/'protocol.json').read_text())
    complete=json.loads((folder/'complete.json').read_text())
    for name in ['all_frames_events.json','protocol.json']:
        assert digest(folder/name)==complete['files'][name],f'Changed cached input: {name}'
    video=ROOT/'videos/practice_session_01_camera_a_first_330s.mov'
    assert digest(video)==protocol['video_sha256']
    protected={}
    for name,wanted in protocol['hashes'].items():
        if '\\combined\\' in name or name.endswith('best_custom_v2.pt'):
            assert digest(ROOT/name)==wanted,f'Frozen asset changed: {name}'
            protected[name.replace('\\','/')]=wanted
    bundle=ROOT/'live-demo/assets/combined'
    model=FrozenTrajectoryScorer(bundle)
    spec=importlib.util.spec_from_file_location('frozen_combined_sampling',bundle/'sampling.py')
    sampler=importlib.util.module_from_spec(spec);spec.loader.exec_module(sampler)
    config=json.loads((ROOT/'live-demo/assets/practice_camera_a.json').read_text())
    events=json.loads((folder/'all_frames_events.json').read_text())
    features=[]; gates=[]
    for e in events:
        a,b=e['start_tick'],e['end_tick']
        xy=np.full((b-a+1,2),np.nan)
        for tick,x,y in e['positions']:
            if a<=tick<=b: xy[tick-a]=(x,y)
        frames,anchor,_=sampler.sample_basket_window(xy,a,b,e['hoop'],30,
                         model.manifest['seconds_before'],model.manifest['seconds_after'])
        raw=sampler.trajectory_features(xy,a,frames,e['hoop'])
        observed=frames[raw[:,4].astype(bool)]
        assert len(observed)==e['observed_samples']
        gates.append(len(np.unique(observed))>=config['features']['minimum_observed_points']
                     and (observed<anchor).any() and (observed>anchor).any())
        features.append(raw)
    predictions=model.predict(np.array(features))
    for e,p,gate in zip(events,predictions,gates):
        actual=p['predicted'] if gate else 'unknown'
        cached='unknown' if e['predicted']=='insufficient track' else e['predicted']
        assert actual==cached,f"Changed prediction {e['prediction_id']}: {actual} != {cached}"
    out=ROOT/'outputs/integration_recorded_v1';out.mkdir(parents=True,exist_ok=True)
    report=dict(source_sha256=protocol['video_sha256'],events_sha256=digest(folder/'all_frames_events.json'),
                reproduced=len(events),changed=0,protected_assets=protected,
                method='Fresh frozen GRU inference on original cached measured trajectories, original .venv-video runtime.',
                training=False,new_yolo_inference=False)
    (out/'shooting_verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'Frozen GRU: {len(events)}/{len(events)} saved outcomes reproduced; all protected assets unchanged.')


if __name__=='__main__':main()
