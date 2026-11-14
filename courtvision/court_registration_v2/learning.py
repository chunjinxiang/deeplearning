"""Reviewed v2 targets and a gated, pixel-only experiment. No metric calibration.

The four outputs are selected-basket paint_baseline/paint_freethrow × side_0/1.
They are NOT aliases for the legacy A/B/C/D ordering. Physical side identity
still requires reviewed venue orientation; visibility scores are experimental.
"""
from collections import defaultdict
from pathlib import Path
import random
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from .core import ROOT, DATA, CONVENTION, read_json, write_json, read_image, digest, validate
from .workflow_policy import exclusion_reason, require_active
from courtvision.landmark_cnn import letterbox, to_canvas, from_canvas, gaussian_targets, image_tensor, masked_losses
from courtvision.landmark_transfer import ResNet18Heatmaps, imagenet_normalize, official_weights_path

ROLES=('paint_baseline.side_0','paint_baseline.side_1','paint_freethrow.side_0','paint_freethrow.side_1')


def targets(doc):
    require_active(doc, 'Coordinate/visibility target export')
    validate(doc)
    end=doc['orientation']['visible_end']
    if end=='both':end=doc.get('view',{}).get('selected_end','unknown')
    ready=(doc['review_status'] in ('reviewed','verified') and bool(doc.get('reviewer')) and
           doc['orientation']['confirmed'] and doc['marking_convention']==CONVENTION and end in ('end_0','end_1'))
    result=dict(ids=list(ROLES),xy=[None]*4,coordinate_mask=[False]*4,visibility_target=[0.]*4,
                visibility_mask=[False]*4,states=[],review_ready=ready)
    for i,role in enumerate(ROLES):
        f=doc['features'].get(f'{end}.{role}',dict(state='unannotated',pixels=[],confirmed=False))
        result['states'].append(f['state'])
        if not ready or not f['confirmed']:continue
        if f['state']=='visible':
            result['xy'][i]=list(f['pixels'][0]);result['coordinate_mask'][i]=True
            result['visibility_target'][i]=1.;result['visibility_mask'][i]=True
        elif f['state'] in ('occluded','out_of_frame','not_visible'):
            result['visibility_mask'][i]=True
        # uncertain/not_applicable/unannotated: neither coordinates nor negatives.
    return result


def collect(registry):
    """Find reviewed annotations including immutable seed-proposal variants.

    Multiple reviewed annotations for a canonical image must agree. Never pick
    the newest conflicting labels silently. Test candidates are not opened.
    """
    groups={g['court_group_id']:g for g in registry['groups']};records=[];issues=[]
    candidates=[]
    for p in (DATA/'annotations').glob('*.json'):
        d=read_json(p)
        if exclusion_reason(d):continue
        if d['review_status'] in ('reviewed','verified'):candidates.append((p,d))
    for entry in registry['images']:
        group=groups[entry['court_id']]
        excluded=exclusion_reason(group) or exclusion_reason(entry)
        if excluded:
            issues.append(dict(image_id=entry['image_id'],reason='excluded_by_user',detail=excluded));continue
        if group['split']=='test':raise ValueError('Held-out images must not enter a development registry.')
        if group['split']=='quarantine':
            issues.append(dict(image_id=entry['image_id'],reason='quarantined_source_not_for_model_use'));continue
        matches=[(p,d) for p,d in candidates if d['image']['sha256']==entry['sha256']
                 and d['image']['court_id']==entry['court_id'] and d['image']['recording_id']==entry['recording_id']
                 and d['image'].get('frame_index')==entry.get('frame_index')]
        if not matches:issues.append(dict(image_id=entry['image_id'],reason='reviewed_annotation_missing'));continue
        if any(d['features']!=matches[0][1]['features'] or d['orientation']!=matches[0][1]['orientation'] for p,d in matches[1:]):
            issues.append(dict(image_id=entry['image_id'],reason='conflicting_reviewed_aliases'));continue
        p,doc=matches[0];validate(doc,check_image=True)
        if digest(entry['path'])!=entry['sha256']:raise ValueError('Registry image hash mismatch')
        t=targets(doc)
        if not t['review_ready']:issues.append(dict(image_id=entry['image_id'],reason='orientation_or_edge_convention_not_reviewed'));continue
        if not any(t['coordinate_mask']) and not any(t['visibility_mask']):continue
        records.append(dict(image_id=entry['image_id'],image_path=entry['path'],image_sha256=entry['sha256'],
            annotation_path=str(p.relative_to(ROOT)).replace('\\','/'),annotation_sha256=digest(p),
            court_group=entry['court_id'],split=group['split'],width=entry['width'],height=entry['height'],targets=t))
    return records,issues


def readiness(registry,records):
    groups={g['court_group_id']:g for g in registry['groups']};blockers=[];splits=defaultdict(set)
    for g in registry['groups']:
        if exclusion_reason(g):continue
        for alias in [g['court_group_id']]+g.get('physical_aliases',[]):splits[alias].add(g['split'])
        if g['split'] in ('train','validation'):
            if not g.get('identity_confirmed'):blockers.append('Physical identity unverified: '+g['court_group_id'])
            if g.get('usage_status')!='cleared' or not g.get('usage_evidence'):blockers.append('Usage status unverified/restricted: '+g['court_group_id'])
    if any(len(v)>1 for v in splits.values()):blockers.append('Same physical alias crosses splits')
    seen={}
    for r in records:
        if exclusion_reason(r):blockers.append('Excluded-by-user image in development index: '+r['image_id'])
        if r['split'] not in ('train','validation'):blockers.append('Held-out/unknown split in development index')
        old=seen.setdefault(r['image_sha256'],r['split'])
        if old!=r['split']:blockers.append('Duplicate image crosses splits')
    train=[r for r in records if r['split']=='train' and any(r['targets']['coordinate_mask'])]
    val=[r for r in records if r['split']=='validation' and any(r['targets']['coordinate_mask'])]
    if len(train)<8 or len({r['court_group'] for r in train})<2:blockers.append('Need at least 8 reviewed coordinate images across 2 training courts')
    if len(val)<3 or not any(all(r['targets']['coordinate_mask']) for r in val):blockers.append('Need 3 reviewed validation images, including a complete paint quadrilateral')
    return dict(can_train=not blockers,blockers=sorted(set(blockers)),reviewed_records=len(records),
        train_coordinate_images=len(train),validation_coordinate_images=len(val),
        criterion_note='Small engineering minimum, not statistical sufficiency or a generalization guarantee')


class V2Dataset(Dataset):
    def __init__(self,records,size=384):
        if size%32:raise ValueError('Input size must be divisible by 32.')
        self.records=records;self.size=size;self.samples=[]
        for r in records:
            require_active(r, 'Training/evaluation dataset loading')
            if digest(r['image_path'])!=r['image_sha256'] or digest(r['annotation_path'])!=r['annotation_sha256']:raise ValueError('Frozen input changed')
            doc=read_json(r['annotation_path']);validate(doc,check_image=True)
            if targets(doc)!=r['targets']:raise ValueError('Targets no longer match saved annotation')
            im,tr=letterbox(read_image(r['image_path']),size);t=r['targets']
            xy=np.array([p if p is not None else [np.nan,np.nan] for p in t['xy']],np.float32)
            heat=gaussian_targets(to_canvas(xy,tr),t['coordinate_mask'],size,size//2)
            self.samples.append(dict(image=imagenet_normalize(image_tensor(im)),heatmaps=torch.from_numpy(heat),
                coordinate_mask=torch.tensor(t['coordinate_mask']),visibility_mask=torch.tensor(t['visibility_mask']),
                visibility_target=torch.tensor(t['visibility_target']),transform=tr))
    def __len__(self):return len(self.records)
    def __getitem__(self,i):return {k:v for k,v in self.samples[i].items() if k!='transform'}


def decode(logits,transform):
    """Native-pixel candidates and uncalibrated peak scores; never force visibility."""
    p=logits.detach().float().flatten(1).softmax(-1);peak,index=p.max(-1)
    h,w=logits.shape[-2:];xy=np.c_[index.cpu().numpy()%w,index.cpu().numpy()//w].astype(float)
    native=from_canvas((xy+.5)*transform['size']/w-.5,transform)
    return native,peak.cpu().numpy()


def image_metrics(prediction,row):
    gt=row['targets'];diag=np.hypot(row['width'],row['height']);errors={}
    for i,role in enumerate(ROLES):
        if gt['coordinate_mask'][i]:
            p=np.asarray(prediction[i]);e=float(np.linalg.norm(p-gt['xy'][i])) if np.isfinite(p).all() else float('inf')
            errors[role]=dict(pixel_error=e if np.isfinite(e) else None,nme=e/diag if np.isfinite(e) else None,
                pck1=bool(e<=.01*diag),pck5=bool(e<=.05*diag),failure=not np.isfinite(e))
    complete=all(gt['coordinate_mask']);p=np.asarray(prediction)
    inside=bool(np.isfinite(p).all() and ((p[:,0]>=0)&(p[:,0]<row['width'])&(p[:,1]>=0)&(p[:,1]<row['height'])).all())
    quad=p[[0,1,3,2]].astype(np.float32)
    nondegenerate=bool(inside and cv2.isContourConvex(quad) and cv2.contourArea(quad)>1e-4*row['width']*row['height'])
    return dict(image_id=row['image_id'],court_group=row['court_group'],errors=errors,complete_four_gt=complete,
        all_four_success_5pct=bool(complete and all(x['pck5'] for x in errors.values()) and nondegenerate),
        four_noncollinear_in_image=nondegenerate,
        registration_status='candidate_only_requires_reviewed_identity_and_template' if nondegenerate else 'rejected_invalid_quadrilateral',
        metric_homography_computed=False)


@torch.inference_mode()
def evaluate(model,dataset,device):
    if getattr(dataset,'augment',False):
        raise ValueError('Evaluation requires deterministic, unaugmented images and targets')
    for row in dataset.records:require_active(row, 'Model evaluation')
    model.eval();rows=[]
    for i,r in enumerate(dataset.records):
        logits,vis=model(dataset[i]['image'][None].to(device));pred,peak=decode(logits[0],dataset.samples[i]['transform'])
        m=image_metrics(pred,r);m.update(predictions=pred.tolist(),peak_scores=peak.tolist(),visibility_scores=vis[0].sigmoid().cpu().tolist())
        rows.append(m)
    observed=[e for r in rows for e in r['errors'].values()]
    valid_nme=[e['nme'] for e in observed if e['nme'] is not None]
    per_landmark={}
    for role in ROLES:
        values=[r['errors'][role] for r in rows if role in r['errors']]
        finite=[v['pixel_error'] for v in values if v['pixel_error'] is not None]
        per_landmark[role]=dict(observed=len(values),mean_pixel_error_finite_only=float(np.mean(finite)) if finite else None,
            failed_predictions=sum(v['failure'] for v in values),pck1=sum(v['pck1'] for v in values)/max(1,len(values)),
            pck5=sum(v['pck5'] for v in values)/max(1,len(values)))
    return dict(images=rows,pck1=sum(e['pck1'] for e in observed)/max(1,len(observed)),
        pck5=sum(e['pck5'] for e in observed)/max(1,len(observed)),nme=float(np.mean(valid_nme)) if valid_nme else None,
        nonfinite_failures=sum(e['failure'] for e in observed),per_landmark=per_landmark,complete_four_images=sum(r['complete_four_gt'] for r in rows),
        complete_four_success=sum(r['all_four_success_5pct'] for r in rows),
        visibility_note='Uncalibrated; no claim of reliable visibility from this small dataset')


def train(registry,output,*,epochs=40,patience=8,seed=42,size=384,augmentation=None):
    records,issues=collect(registry);ready=readiness(registry,records)
    if not ready['can_train']:raise ValueError('Training blocked: '+'; '.join(ready['blockers']))
    from .augmentation import AugmentedV2Dataset, configuration
    augmentation=configuration(augmentation)
    # Held-out test cannot be loaded through this command, even after selection.
    output=Path(output)
    if output.exists():raise FileExistsError('Never overwrite a previous experiment')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    official_weights_path();random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=ResNet18Heatmaps(decoder_channels=16,initialize_pretrained=True).to(device)
    trainset=AugmentedV2Dataset([r for r in records if r['split']=='train'],size,augmentation=augmentation,seed=seed)
    valset=V2Dataset([r for r in records if r['split']=='validation'],size)
    loader=DataLoader(trainset,batch_size=2,shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(seed))
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-3,weight_decay=1e-4)
    output.mkdir(parents=True);write_json(output/'frozen_development_index.json',records)
    cfg=dict(seed=seed,epochs=epochs,patience=patience,input_size=size,decoder_channels=16,
        architecture='ImageNet ResNet18 + existing multiscale skip decoder at half resolution',
        model_ids=list(ROLES),pretrained_sha256=digest(official_weights_path()),device=str(device),
        augmentation=augmentation,augmentation_rng='seed + zero-based epoch + stable image ID',
        scope='frozen backbone; training-only optional augmentation; no test access or metric homography')
    write_json(output/'config.json',cfg);history=[];best=(-1.,-float('inf'));stale=0
    for epoch in range(epochs):
        trainset.set_epoch(epoch)
        model.train();losses=[]
        for batch in loader:
            batch={k:v.to(device) for k,v in batch.items()};opt.zero_grad()
            heat,vis=model(batch['image']);a,b=masked_losses(heat,vis,batch);loss=a+.1*b
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss; stop')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();losses.append(float(loss.detach()))
        metrics=evaluate(model,valset,device);score=(metrics['pck5'],-metrics['nme'] if metrics['nme'] is not None and not metrics['nonfinite_failures'] else -float('inf'))
        history.append(dict(epoch=epoch+1,train_loss=float(np.mean(losses)),validation=metrics))
        if score>best:
            best=score;stale=0;torch.save(dict(model_state=model.state_dict(),config=cfg,epoch=epoch+1),output/'best.pt')
            write_json(output/'best_validation.json',metrics)
        else:stale+=1
        write_json(output/'history.json',history)
        if stale>=patience:break
    return history


class Predictor:
    """Future v2 checkpoint inference; proposals only, no inferred court standard."""
    def __init__(self,checkpoint,device=None):
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        self.config=saved['config']
        if self.config['model_ids']!=list(ROLES):raise ValueError('Not a v2 selected-basket checkpoint')
        self.device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.model=ResNet18Heatmaps(self.config['decoder_channels'],initialize_pretrained=False)
        self.model.load_state_dict(saved['model_state'],strict=True);self.model.to(self.device).eval()

    @torch.inference_mode()
    def __call__(self,image):
        if isinstance(image,(str,Path)):
            require_active(dict(path=str(image),sha256=digest(image)), 'Model inference')
            image=read_image(image)
        canvas,tr=letterbox(image,self.config['input_size'])
        heat,vis=self.model(imagenet_normalize(image_tensor(canvas))[None].to(self.device))
        points,scores=decode(heat[0],tr);visible=vis[0].sigmoid().cpu().numpy()
        proposals={}
        for i,role in enumerate(ROLES):
            x,y=map(float,points[i]);inside=np.isfinite([x,y]).all() and 0<=x<image.shape[1] and 0<=y<image.shape[0]
            proposals[role]=dict(candidate_xy=[x,y] if inside else None,state='uncertain',confirmed=False,
                visibility_score=float(visible[i]),peak_score=float(scores[i]),scores_calibrated=False)
        return dict(proposals=proposals,orientation_required=True,court_standard='unknown',dimensions_m=None,
                    metric_homography=None,reason='Human physical end/side identity and valid template required before calibration')
