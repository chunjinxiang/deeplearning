"""Reproduce room input ablations from committed real-measurement fixtures.

This is development analysis, not a new test set. Optional fine-tuning creates
separate experimental files only; never installs or overwrites frozen models.
"""
from pathlib import Path
import argparse,copy,hashlib,importlib.util,json,sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from courtvision.room_inputs import prepare_room_input
from courtvision.trajectory_classifier import normalize_from_training

def input_for(models,case,track,scale,nearest):
    a,b=case['start_tick'],case['end_tick'];h=case['hoop']
    xy=np.full((b-a+1,2),np.nan)
    for t,x,y in case['original' if track=='gap_fill' else track]:xy[t-a]=x,y
    original,anchor,_=models.sampler.sample_basket_window(xy,a,b,h,30,.75,1.25)
    if track=='gap_fill':
        # Production profile, before its abstention decision.
        raw,info=prepare_room_input(models.sampler,xy,a,b,h,anchor,case['secondary'])
        return raw,bool(info['observed']>=models.config['features']['minimum_observed_points'] and info['observed_before'] and info['observed_after'])
    frames=original if scale==1 else np.linspace(max(a,anchor-round(.75*30*scale)),min(b,anchor+round(1.25*30*scale)),32).astype(int)
    observed=np.flatnonzero(np.isfinite(xy).all(1))+a
    if nearest and len(observed):
        for j,t in enumerate(frames):
            n=observed[np.argmin(abs(observed-t))]
            if abs(n-t)<=1:frames[j]=n
    raw=models.sampler.trajectory_features(xy,a,frames,h);raw[:,2:4]*=scale
    seen=frames[raw[:,4]>0]
    quality=len(set(seen))>=models.config['features']['minimum_observed_points'] and (seen<anchor).any() and (seen>anchor).any()
    return raw,bool(quality)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--assets',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--fine-tune',action='store_true')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    spec=importlib.util.spec_from_file_location('room_ablation_engine',ROOT/'live-demo/engine.py')
    engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine);engine.ASSETS=args.assets;models=engine.Models('cpu')
    data=json.loads((ROOT/'docs/data/room_input_profile_v1/ablation_inputs.json').read_text())
    results=[]
    for dataset,cases in data.items():
        for track in ['original','secondary','no_head_filter','gap_fill']:
            settings=[(.5,True)] if track=='gap_fill' else [(1.,False),(.8,False),(2/3,True),(.5,True)]
            for scale,nearest in settings:
                raws,quality=zip(*(input_for(models,c,track,scale,nearest) for c in cases));raw=np.array(raws)
                for model in ['cnn','gru']:
                    scores=models.classifiers[model].predict(raw)
                    mirror=raw.copy();mirror[:,:,[0,2]]*=-1
                    reflected=models.classifiers[model].predict(mirror)
                    for average in ([False,True] if track=='original' else [False]):
                        ps=[(x['made_score']+y['made_score'])/2 if average else x['made_score'] for x,y in zip(scores,reflected)]
                        correct=sum(q and ('made' if p>=.5 else 'missed')==c['label'] for q,p,c in zip(quality,ps,cases))
                        results.append(dict(dataset=dataset,track=track,scale=scale,model=model,mirror_average=average,correct=correct,n=len(cases),made_scores=ps))
    (args.output/'ablations.json').write_text(json.dumps(results,indent=2))
    reference=json.loads((ROOT/'docs/data/room_input_profile_v1/experiments.json').read_text())['experiments']
    checked=0
    for r in results:
        expected=next((x for x in reference if all(x[k]==r[k] for k in ['dataset','track','scale','model','mirror_average'])),None)
        if expected is not None:
            assert r['correct']==expected['correct'],r
            np.testing.assert_allclose(r['made_scores'],[p['made_score'] for p in expected['predictions']],atol=1e-6)
            checked+=1
    print(f'Reproduced {checked} saved ablation rows.')
    if not args.fine_tune:return
    path=ROOT/'outputs/trajectory_architecture_comparison_v1/train_inputs.npz'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='17dc0330dc8971e514bfdf645c5e0751dd4e3250cc2a179c5d0d54746d785b92'
    train=np.load(path)
    room=np.array([input_for(models,c,'secondary',2/3,True)[0] for c in data['demo2']]);room_y=np.array([int(c['label']=='made') for c in data['demo2']])
    test=np.array([input_for(models,c,'secondary',2/3,True)[0] for c in data['demo3']]);test_y=np.array([int(c['label']=='made') for c in data['demo3']])
    raw=np.concatenate([train['raw'],room]);labels=np.concatenate([train['labels'],room_y]);domain=np.r_[np.zeros(len(train['raw']),int),np.ones(len(room),int)]
    runs=[]
    for name in ['cnn','gru']:
        for seed,(frozen,mean,std) in zip([17,29,43],models.classifiers[name].members):
            torch.manual_seed(seed);rng=np.random.default_rng(seed);model=copy.deepcopy(frozen).train().requires_grad_(True)
            optimizer=torch.optim.AdamW(model.parameters(),lr=.0002,weight_decay=.001)
            groups=[np.flatnonzero((labels==label)&(domain==d)) for d in [0,1] for label in [0,1]]
            losses=[]
            for step in range(80):
                ids=np.concatenate([rng.choice(g,8,replace=True) for g in groups]);x=raw[ids].copy();flip=rng.random(len(x))<.5;x[flip,:,0]*=-1;x[flip,:,2]*=-1
                optimizer.zero_grad();loss=torch.nn.functional.cross_entropy(model(normalize_from_training(x,mean,std)),torch.tensor(labels[ids],dtype=torch.long));loss.backward();optimizer.step();losses.append(float(loss.detach()))
            model.eval().requires_grad_(False)
            with torch.inference_mode():scores=model(normalize_from_training(test,mean,std)).softmax(1)[:,1].numpy()
            torch.save(dict(state_dict=model.state_dict(),mean=mean,std=std,seed=seed,updates=80),args.output/f'experimental_room_{name}_{seed}.pt')
            runs.append(dict(model=name,seed=seed,loss=losses,test_scores=scores.tolist()))
    (args.output/'fine_tuning.json').write_text(json.dumps(runs,indent=2))
    print('Separate trial weights saved; none installed.')

if __name__=='__main__':main()
