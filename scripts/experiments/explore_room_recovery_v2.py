"""Reproduce rejected window experiments; never train or install a candidate."""
from pathlib import Path
import argparse, importlib.util, json, sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from courtvision.room_inputs import prepare_room_input


def sample(models,c,scale=.5,shift=0,post_ticks=10,adaptive=False):
    a,b,h,anchor=c['start'],c['end'],c['hoop'],c['anchor']
    xy=np.full((b-a+1,2),np.nan)
    for t,x,y in c['positions']:xy[t-a]=[x,y]
    w=h[2]-h[0];cx=(h[0]+h[2])/2
    _,info=prepare_room_input(models.sampler,xy,a,b,h,anchor,c['points'])
    points={int(t):[x,y] for t,x,y in c['points']}
    for t in info['recovered_ticks']:xy[t-a]=points[t]
    if adaptive and info['observed']>=16:scale=.5
    frames=np.linspace(max(a,anchor+shift-round(.75*30*scale)),min(b,anchor+shift+round(1.25*30*scale)),32).astype(int)
    observed=np.flatnonzero(np.isfinite(xy).all(1))+a
    for j,t in enumerate(frames):
        if len(observed):
            n=observed[np.argmin(abs(observed-t))]
            if abs(n-t)<=1:frames[j]=n
    raw=models.sampler.trajectory_features(xy,a,frames,h);raw[:,2:4]*=scale
    seen=np.unique(frames[raw[:,4]>0])
    post=[t for t in observed if anchor<t<=anchor+post_ticks and abs(xy[t-a,0]-cx)<=3*w and abs(xy[t-a,1]-h[1])<=3*w]
    quality=len(seen)>=models.config['features']['minimum_observed_points'] and (seen<anchor).any() and (seen>anchor).any() and len(post)>=3
    return raw,bool(quality)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    spec=importlib.util.spec_from_file_location('room_experiment_engine',ROOT/'live-demo/engine.py')
    engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine)
    engine.ASSETS=args.assets;models=engine.Models('cpu')
    cases=json.loads((ROOT/'docs/data/room_input_recovery_v2/inputs.json').read_text())
    baseline={}
    original=[sample(models,c) for c in cases]
    for model in ['cnn','gru']:
        scores=models.classifiers[model].predict(np.array([v[0] for v in original]))
        baseline[model]=[p['predicted'] if inp[1] else 'unknown' for p,inp in zip(scores,original)]
    results=[]
    settings=[(.5,0,10,False)]+[(scale,shift,20,adaptive) for scale in [.5,2/3,.75,1.]
        for shift in [0,3] for adaptive in ([False,True] if scale!=.5 else [False])]
    for scale,shift,post,adaptive in settings:
        inputs=[sample(models,c,scale,shift,post,adaptive) for c in cases]
        for model in ['cnn','gru']:
            scores=models.classifiers[model].predict(np.array([v[0] for v in inputs]))
            preds=[p['predicted'] if inp[1] else 'unknown' for p,inp in zip(scores,inputs)]
            results.append(dict(scale=scale,shift=shift,post=post,adaptive=adaptive,model=model,
                correct=sum(p==c['label'] for c,p in zip(cases,preds)),
                lost=[f"{c['dataset']}:{c['shot']}" for c,b,p in zip(cases,baseline[model],preds) if b==c['label']!=p],
                by_dataset={ds:dict(correct=sum(p==c['label'] for c,p in zip(cases,preds) if c['dataset']==ds),
                    unknown=sum(p=='unknown' for c,p in zip(cases,preds) if c['dataset']==ds)) for ds in ['demo2','demo3','demo4']},
                predictions=preds,scores=[p['made_score'] for p in scores]))
    expected=json.loads((ROOT/'docs/data/room_input_recovery_v2/exploratory_windows.json').read_text())
    assert results==expected, 'Exploratory results no longer reproduce'
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(results,indent=2)+'\n',encoding='utf8')
    print(f'Reproduced {len(results)} model/window comparisons; no runtime change.')


if __name__=='__main__':main()
