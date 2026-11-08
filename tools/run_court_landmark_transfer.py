"""Small matched transfer-learning study. Select using validation; never infer test."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import platform
import shutil
import sys
import time

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from courtvision.landmark_annotations import project_path,read_json,write_json,digest_file
from courtvision.landmark_cnn import LandmarkUNet,masked_losses
from courtvision.landmark_transfer import (ResNet18Heatmaps,TransferDataset,cache_features,
    state_fingerprint,official_weights_path)
from tools.train_court_landmarks import (seed_everything,move_batch,evaluate,mean_position_prior,
    save_evaluation,csv_rows,protected_inputs)
from tools.validate_court_landmarks import check_split_leakage


def parameter_groups(model,config,stage):
    if stage!='layer4':
        return [dict(params=[p for p in model.parameters() if p.requires_grad],lr=config['learning_rate'])]
    return [dict(params=[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('backbone.')],
                 lr=config['fine_tuning']['decoder_learning_rate']),
            dict(params=[p for p in model.backbone.layer4.parameters() if p.requires_grad],
                 lr=config['fine_tuning']['layer4_learning_rate'])]


def run_one(kind,seed,config,output,train,validation,prior,negative_weight,schema,fingerprints,device,parent=None):
    if output.exists():
        raise ValueError('Refusing to overwrite run: '+str(output))
    output.mkdir(parents=True)
    seed_everything(seed,config['cpu_threads'])
    stage = 'layer4' if parent else 'frozen' if kind=='resnet18' else 'random_unet'
    model = (ResNet18Heatmaps(config['decoder_channels']) if kind=='resnet18'
             else LandmarkUNet(config['base_channels'])).to(device)
    if parent:
        saved = torch.load(parent/'best.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(saved['model_state'])
        model.set_stage('layer4')
    encoder_before = state_fingerprint(model.backbone) if kind=='resnet18' else None
    earlier_before = {k:v.detach().cpu().clone() for k,v in model.backbone.state_dict().items()
                      if not k.startswith('layer4.')} if kind=='resnet18' else {}
    optimizer = torch.optim.AdamW(parameter_groups(model,config,stage),weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.5,patience=5)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(train,batch_size=config['batch_size'],shuffle=True,generator=generator,num_workers=0)
    run_config = dict(config,seed=seed,model_kind=kind,stage=stage)
    write_json(output/'config.json',run_config)
    write_json(output/'model_info.json',dict(
        total_parameters=sum(p.numel() for p in model.parameters()),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        initial_backbone_sha256=encoder_before,
        initialization='ImageNet1K V1 backbone + new decoder' if kind=='resnet18' else 'Random U-Net',
        parent_checkpoint=str(parent/'best.pt') if parent else None,
        batchnorm_running_stats='frozen for all ResNet stages'))
    best, best_epoch, stale = float('inf'),0,0
    history=[]
    epochs = config['fine_tuning']['epochs'] if parent else config['epochs']
    patience = config['fine_tuning']['patience'] if parent else config['patience']
    # Fine-tuning must beat the selected frozen checkpoint; retain epoch zero.
    if parent:
        baseline,_,_ = evaluate(model,validation,device,config,negative_weight)
        best = baseline['coordinates']['nme_diagonal']
        torch.save(dict(model_state={k:v.detach().cpu() for k,v in model.state_dict().items()},
                        config=run_config,schema=schema,model_kind=kind,best_epoch=0,
                        validation_nme_diagonal=best,manifest_sha256=fingerprints),output/'best.pt')
    start=time.perf_counter()
    for epoch in range(1,epochs+1):
        tick=time.perf_counter()
        model.train()
        hs=vs=nc_total=nv_total=0.
        for batch in loader:
            batch=move_batch(batch,device)
            optimizer.zero_grad(set_to_none=True)
            heat,visibility = model(batch['image'])
            hl,vl = masked_losses(heat,visibility,batch,negative_weight)
            loss=hl+config['visibility_loss_weight']*vl
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss.')
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],5.)
            optimizer.step()
            nc=float(batch['coordinate_mask'].sum())
            nv=float((torch.where(batch['visibility_target']>0,1.,negative_weight)*batch['visibility_mask']).sum())
            hs+=float(hl.detach())*nc; vs+=float(vl.detach())*nv
            nc_total+=nc; nv_total+=nv
        val,_,_=evaluate(model,validation,device,config,negative_weight)
        score=val['coordinates']['nme_diagonal']
        if score is None or not np.isfinite(score):
            raise RuntimeError('Invalid validation metric.')
        scheduler.step(score)
        improved=score<best-config['min_delta']
        if improved:
            best,best_epoch,stale=score,epoch,0
            torch.save(dict(model_state={k:v.detach().cpu() for k,v in model.state_dict().items()},
                            config=run_config,schema=schema,model_kind=kind,best_epoch=epoch,
                            validation_nme_diagonal=score,manifest_sha256=fingerprints),output/'best.pt')
        else:
            stale+=1
        history.append(dict(epoch=epoch,train_heatmap_loss=hs/max(nc_total,1),train_visibility_loss=vs/max(nv_total,1),
                            validation_heatmap_loss=val['heatmap_loss'],validation_visibility_loss=val['visibility_loss'],
                            validation_nme_diagonal=score,validation_pck_005=val['coordinates']['pck_005'],
                            decoder_learning_rate=optimizer.param_groups[0]['lr'],seconds=time.perf_counter()-tick,best=improved))
        write_json(output/'history.json',history)
        csv_rows(output/'history.csv',history)
        print(f"{kind}/{stage} seed {seed} epoch {epoch:02d}: val NME {score:.5f}, PCK {val['coordinates']['pck_005']:.1%} ({history[-1]['seconds']:.2f}s){' BEST' if improved else ''}",flush=True)
        if stale>=patience:
            break
    elapsed=time.perf_counter()-start
    encoder_after=state_fingerprint(model.backbone) if kind=='resnet18' else None
    if kind=='resnet18':
        if not parent:
            assert encoder_before==encoder_after, 'Frozen backbone/BN changed.'
        assert all(torch.equal(value,model.backbone.state_dict()[k].detach().cpu()) for k,value in earlier_before.items())
    saved=torch.load(output/'best.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(saved['model_state'])
    results={}
    for split,data in (('train',train),('validation',validation)):
        metrics,predictions,rows=evaluate(model,data,device,config,negative_weight)
        results[split]=metrics['coordinates']
        if split=='validation':
            save_evaluation(output,split,data,metrics,predictions,rows,prior)
        else:
            write_json(output/'train_metrics.json',metrics)
            csv_rows(output/'train_per_landmark.csv',rows)
    result=dict(kind=kind,stage=stage,seed=seed,best_epoch=best_epoch,epochs_completed=len(history),
                training_seconds=elapsed,validation_nme=results['validation']['nme_diagonal'],
                validation_pck_005=results['validation']['pck_005'],validation_mean_px=results['validation']['mean_error_px'],
                train_nme=results['train']['nme_diagonal'],train_pck_005=results['train']['pck_005'],
                checkpoint_sha256=digest_file(output/'best.pt'),run=output.relative_to(project_path('.')).as_posix(),
                criterion='minimum validation diagonal NME; min_delta and patience fixed before run',
                test_inference_performed=False,selected_at_utc=datetime.now(timezone.utc).isoformat(),
                frozen_backbone_unchanged=encoder_before==encoder_after if kind=='resnet18' and not parent else None)
    write_json(output/'selection.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',default='data/court_landmark_training/expanded75_20261108')
    parser.add_argument('--output',default='outputs/court_landmark_cnn/resnet18_transfer_20261108')
    parser.add_argument('--config',default='configs/court_landmark_resnet18_transfer.json')
    args=parser.parse_args()
    root,data,output=map(project_path,('.',args.dataset,args.output))
    if output.exists() or not output.is_relative_to(root/'outputs'):
        raise ValueError('Use a new outputs directory.')
    config=read_json(project_path(args.config))
    freeze=read_json(data/'freeze.json')
    for filename,sha in freeze['hashes'].items():
        assert digest_file(data/filename)==sha, 'Frozen release changed.'
    partitions={s:read_json(data/'splits'/f'{s}.json')['records'] for s in ('train','validation','test')}
    assert [len(v) for v in partitions.values()]==[66,5,4]
    records=read_json(data/'training_index.json')['records']
    assert all(v==[r for r in records if r['split']==s] for s,v in partitions.items())
    check_split_leakage(records)
    fingerprints={f'splits/{s}.json':digest_file(data/'splits'/f'{s}.json') for s in partitions}
    fingerprints['training_index.json']=digest_file(data/'training_index.json')
    weights=official_weights_path()
    output.mkdir(parents=True)
    protected=protected_inputs(root/'data/court_landmark_training',root)
    for directory in ('outputs/court_landmark_cnn/first_20261102','outputs/court_landmark_cnn/v2_20261103'):
        protected.update({p.relative_to(root).as_posix():digest_file(p) for p in (root/directory).rglob('*') if p.is_file()})
    write_json(output/'protected_inputs.json',protected)
    write_json(output/'config.json',config)
    write_json(output/'protocol.json',dict(
        created_at_utc=datetime.now(timezone.utc).isoformat(),config=config,manifest_sha256=fingerprints,
        pretrained_weights='ResNet18_Weights.IMAGENET1K_V1',weights_url='https://download.pytorch.org/models/resnet18-f37072fd.pth',
        weights_sha256=digest_file(weights),cached_weights_path=str(weights),
        input_contract='192 square aspect-preserving letterbox; RGB ImageNet normalization; same targets/masks/decoder for metrics as V1/V2',
        matched_controls='3 paired seeds, same train/validation records, input geometry/normalization, no augmentation, same optimizer/loss/schedule/budget',
        causal_limit='ResNet18 and U-Net differ in capacity and architecture; this is a practical comparison, not an isolated pretraining ablation.',
        test_policy=config['test_policy'],visibility='Experimental only; 3 train negatives and 0 validation negatives.',
        fine_tuning_trigger=config['fine_tuning']))
    (output/'source').mkdir()
    for path in ('courtvision/landmark_transfer.py','courtvision/landmark_cnn.py','tools/run_court_landmark_transfer.py',
                 'tools/freeze_court_landmark_expansion.py','tools/train_court_landmarks.py'):
        shutil.copyfile(root/path,output/'source'/Path(path).name)
    seed_everything(config['seeds'][0],config['cpu_threads'])
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    write_json(output/'environment.json',dict(python=sys.version,platform=platform.platform(),torch=str(torch.__version__),
        torchvision=str(torchvision.__version__),cuda_available=torch.cuda.is_available(),device=str(device),
        cpu_threads=torch.get_num_threads(),numpy=np.__version__,deterministic=True))
    train=TransferDataset(partitions['train'],config['input_size'],config['sigma'])
    validation=TransferDataset(partitions['validation'],config['input_size'],config['sigma'])
    # No test dataset is constructed. The manifest was read only for preservation/leakage checks.
    positives=sum(float((s['visibility_target']*s['visibility_mask']).sum()) for s in train.samples)
    negatives=sum(float(((1-s['visibility_target'])*s['visibility_mask']).sum()) for s in train.samples)
    negative_weight=min(config['max_negative_weight'],positives/max(negatives,1))
    write_json(output/'supervision.json',dict(positive_targets=positives,negative_targets=negatives,
        negative_weight=negative_weight,visibility_loss_weight=config['visibility_loss_weight'],visibility_validated=False))
    prior=mean_position_prior(train)
    write_json(output/'mean_position_prior.json',prior)
    schema=read_json(data/'landmark_schema.json')
    print(f'Using {device}; official pretrained weights verified. Caching frozen features.',flush=True)
    encoder=ResNet18Heatmaps(config['decoder_channels']).to(device).eval()
    started=time.perf_counter()
    cached_train=cache_features(encoder,train,device,config['batch_size'])
    cached_validation=cache_features(encoder,validation,device,config['batch_size'])
    write_json(output/'feature_cache.json',dict(seconds=time.perf_counter()-started,
        backbone_sha256=state_fingerprint(encoder.backbone),train_shapes=[list(f.shape) for f in cached_train.features],
        note='RAM-only deterministic feature cache; no augmented images; fine-tuning recomputes layer4.'))
    del encoder
    results=[]
    for seed in config['seeds']:
        results.append(run_one('resnet18',seed,config,output/'frozen'/str(seed),cached_train,cached_validation,prior,negative_weight,schema,fingerprints,device))
        results.append(run_one('unet',seed,config,output/'controls'/str(seed),train,validation,prior,negative_weight,schema,fingerprints,device))
        write_json(output/'paired_results.json',results)
        csv_rows(output/'paired_results.csv',results)
    frozen=[r for r in results if r['kind']=='resnet18']
    controls=[r for r in results if r['kind']=='unet']
    paired_wins=sum(a['validation_nme']<b['validation_nme'] for a,b in zip(frozen,controls))
    gain=float(np.mean([r['validation_nme'] for r in controls])-np.mean([r['validation_nme'] for r in frozen]))
    ft=config['fine_tuning']
    justified=gain>=ft['minimum_mean_nme_improvement'] and paired_wins>=ft['minimum_paired_wins']
    write_json(output/'fine_tuning_decision.json',dict(executed=justified,mean_validation_nme_improvement=gain,
        paired_wins=paired_wins,rule=ft['trigger'],test_used=False))
    best_frozen=min(frozen,key=lambda r:(r['validation_nme'],r['seed']))
    candidates=[best_frozen]
    if justified:
        print('Predeclared validation rule passed: test one layer4 fine-tuning candidate.',flush=True)
        candidate=run_one('resnet18',best_frozen['seed'],config,output/'fine_tuned',cached_train,cached_validation,
                          prior,negative_weight,schema,fingerprints,device,parent=root/best_frozen['run'])
        candidates.append(candidate)
    else:
        print('Validation rule did not justify layer4 fine-tuning; no fine-tuning run.',flush=True)
    best_transfer=min(candidates,key=lambda r:r['validation_nme'])
    best_control=min(controls,key=lambda r:(r['validation_nme'],r['seed']))
    write_json(output/'selection.json',dict(transfer=best_transfer,control=best_control,
        criterion='Minimum validation NME; same paired seeds; optional fine-tune only if predeclared rule passes.',
        test_inference_performed=False,manifest_sha256=fingerprints))
    (output/'selected').mkdir()
    for name,choice in (('resnet18',best_transfer),('unet_control',best_control)):
        shutil.copyfile(root/choice['run']/'best.pt',output/'selected'/f'{name}_best.pt')
    changed=[p for p,sha in protected.items() if digest_file(root/p)!=sha]
    write_json(output/'preservation.json',dict(checked=len(protected),changed=changed))
    assert not changed
    print(json.dumps(dict(selected_transfer=best_transfer,selected_control=best_control),indent=2),flush=True)


if __name__=='__main__':
    main()
