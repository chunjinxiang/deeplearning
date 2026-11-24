"""Separate room-only fine-tuning experiment; no live weights are overwritten."""
from pathlib import Path
import json, sys, importlib.util, copy, hashlib
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'outputs/live_rehearsal_20261124_v1'
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('adaptation_engine', ROOT/'live-demo/engine.py')
eng=importlib.util.module_from_spec(spec);spec.loader.exec_module(eng)
eng.ASSETS=ROOT/'outputs/room_observed_window_v4/package_check/CourtVision-dashboard/live-demo/assets'
models=eng.Models('cpu')
from courtvision.room_inputs import prepare_cnn_room_input, score_room_input
from courtvision.trajectory_classifier import normalize_from_training

cases=json.loads((OUT/'comparison_cases.json').read_text())
rows=[]; raws=[]
for c in cases:
    xy=np.full((c['end']-c['start']+1,2),np.nan)
    for tick,x,y in c['positions']:xy[tick-c['start']]=[x,y]
    raw,info=prepare_cnn_room_input(models.sampler,xy,c['start'],c['end'],c['hoop'],c['anchor'],c['points'])
    pred=score_room_input(models,xy,c['start'],c['end'],c['hoop'],c['anchor'],c['points'],'cnn')['predictions']['cnn']
    rows.append({k:c[k] for k in ['dataset','shot','actual','label_source'] } | {'baseline':pred['predicted'], 'baseline_score':pred.get('made_score')})
    raws.append(raw)
raws=np.array(raws,dtype=np.float32)
mean,std=models.cnn.members[0][1:]
reflected=raws.copy();reflected[:,:,[0,2]]*=-1
x=normalize_from_training(raws,mean,std)
xr=normalize_from_training(reflected,mean,std)
y=torch.tensor([int(r['actual']=='made') for r in rows])
known=np.array([r['dataset']!='new' and r['actual'] in ('made','missed') for r in rows])
groups=np.array([r['dataset'] for r in rows])
epochs=[5,15,30,60]
oof={e:np.full(len(rows),np.nan) for e in epochs}
newidx=np.flatnonzero(groups=='new')

def fit(train,test,tag,save=False):
    """Fixed recipe, no target-recording labels or early stopping."""
    counts=np.bincount(y[train].numpy(),minlength=2)
    weight=torch.tensor(len(train)/(2*np.maximum(counts,1)),dtype=torch.float32)
    tx=torch.cat([x[train],xr[train]])
    ty=torch.cat([y[train],y[train]])
    probabilities={e:[] for e in epochs}
    for seed,(initial,_,_) in zip([17,29,43],models.cnn.members):
        torch.manual_seed(seed)
        model=copy.deepcopy(initial).requires_grad_(True)
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
        for epoch in range(1,max(epochs)+1):
            model.train()
            order=torch.randperm(len(tx))
            for ids in order.split(32):
                opt.zero_grad();loss=nn.functional.cross_entropy(model(tx[ids]),ty[ids],weight=weight)
                loss.backward();opt.step()
            if epoch in epochs:
                model.eval()
                with torch.inference_mode():
                    p=(model(x[test]).softmax(1)[:,1]+model(xr[test]).softmax(1)[:,1])/2
                probabilities[epoch].append(p.numpy())
                if save:
                    folder=OUT/'room_adaptation_candidates'/f'epoch_{epoch}';folder.mkdir(parents=True,exist_ok=True)
                    torch.save(dict(state_dict=model.state_dict(),mean=mean.tolist(),std=std.tolist(),seed=seed,epoch=epoch,
                                    training_recordings=sorted(set(groups[train])),recipe='AdamW lr=0.001 weight_decay=0.01 balanced loss; reflected views; no new rehearsal training'),folder/f'seed_{seed}.pt')
    return {e:np.mean(probabilities[e],axis=0) for e in epochs}

for group in sorted(set(groups[known])):
    train=np.flatnonzero(known & (groups!=group));test=np.flatnonzero(known & (groups==group))
    scores=fit(train,test,group)
    for e in epochs:oof[e][test]=scores[e]
    print('Completed excluded recording:',group,flush=True)
all_scores=fit(np.flatnonzero(known),newidx,'all older recordings',save=True)
summary=[]
for epoch in epochs:
    correct=0;lost=[];gain=[];cm=np.zeros((2,2),int)
    for i in np.flatnonzero(known):
        pred='unknown' if rows[i]['baseline']=='unknown' else ('made' if oof[epoch][i]>=.5 else 'missed')
        rows[i].setdefault('adapted',{})[str(epoch)]=dict(score=float(oof[epoch][i]),predicted=pred)
        if pred==rows[i]['actual']:correct+=1
        if pred!='unknown':cm[int(rows[i]['actual']=='made'),int(pred=='made')]+=1
        if rows[i]['baseline']==rows[i]['actual']!=pred:lost.append(f"{rows[i]['dataset']}:{rows[i]['shot']}")
        if pred==rows[i]['actual']!=rows[i]['baseline']:gain.append(f"{rows[i]['dataset']}:{rows[i]['shot']}")
    support=np.bincount(y[known].numpy(),minlength=2)
    summary.append(dict(epoch=epoch,correct=correct,n=int(known.sum()),balanced_accuracy=float(np.mean(cm.diagonal()/support)),confusion=cm.tolist(),lost=lost,gain=gain))
    for j,i in enumerate(newidx):
        p=float(all_scores[epoch][j]);rows[i].setdefault('adapted',{})[str(epoch)]=dict(score=p,predicted='unknown' if rows[i]['baseline']=='unknown' else 'made' if p>=.5 else 'missed')
print(json.dumps(summary,indent=2),flush=True)
(OUT/'room_adaptation_results.json').write_text(json.dumps(dict(recipe='Grouped by recording; original pretrained weights and normalization; fixed epochs; uncertain labels excluded; original unknown gate retained',summary=summary,rows=rows),indent=2))
