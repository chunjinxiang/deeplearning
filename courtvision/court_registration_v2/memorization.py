"""Isolated, explicitly authorized memorization diagnostic, not an official run.

The official learner/readiness policy is imported read-only and never patched.
Only permission-cleared Court A training records can enter the real-image path.
Otherwise inputs are generated from vector primitives with exact known targets.
"""
from pathlib import Path
from copy import deepcopy
import json
import random
import time

import cv2
import numpy as np
import torch

from .core import ROOT, DATA, read_json, write_json, read_image, save_png, digest, validate
from .learning import ROLES, targets, V2Dataset, decode, image_metrics
from .workflow_policy import require_active
from courtvision.landmark_cnn import letterbox, to_canvas, from_canvas, gaussian_targets, image_tensor, masked_losses
from courtvision.landmark_transfer import ResNet18Heatmaps, imagenet_normalize, official_weights_path, state_fingerprint

COURT_A = 'local_court_recordings_unverified'
COURT_A_RECORDINGS = {'IMG_3110.MOV', 'all(angle2) (2).MOV', 'random.MOV'}


def checkpoint_metadata(value):
    """Keep metrics compatible with torch.load(weights_only=True).

    Some shared geometry metrics contain np.float64 scalars. Convert only
    JSON-like metadata, never model or optimizer tensors; no unsafe load needed.
    """
    return json.loads(json.dumps(value, allow_nan=False,
        default=lambda x: x.item() if isinstance(x,np.generic) else x.tolist()))


def eligible_court_a(registry):
    """No image decoding unless BOTH provenance and usage review permit it."""
    group = next(g for g in registry['groups'] if g['court_group_id'] == COURT_A)
    audit = dict(court_group=COURT_A, split=group['split'], usage_status=group.get('usage_status'),
                 usage_evidence=group.get('usage_evidence'), identity_confirmed=group.get('identity_confirmed'),
                 eligible_images=0)
    if (group['split'] != 'train' or not group.get('identity_confirmed') or
            group.get('usage_status') != 'cleared' or not str(group.get('usage_evidence') or '').strip()):
        audit['decision'] = 'No eligible real inputs; use user-authorized generated synthetic fixtures.'
        return [], audit
    require_active(group, 'Diagnostic training')
    rows = []
    for entry in registry['images']:
        if entry['court_id'] != COURT_A:
            continue
        require_active(entry, 'Diagnostic training')
        if entry['recording_id'] not in COURT_A_RECORDINGS:
            raise ValueError('Unexpected recording in permission-cleared Court A group')
        source = entry.get('source', {})
        if source.get('video', source.get('path', '').replace('\\', '/').rsplit('/', 1)[-1]) != entry['recording_id']:
            raise ValueError('Court A provenance recording mismatch')
        if not source.get('video_sha256'):
            raise ValueError('Court A source fingerprint missing')
        annotation = DATA / 'annotations' / (entry['image_id'] + '.json')
        if not annotation.exists():
            continue
        doc = read_json(annotation); validate(doc)
        if (doc['image']['sha256'] != entry['sha256'] or doc['image']['court_id'] != COURT_A or
                doc['image']['recording_id'] != entry['recording_id'] or
                doc['image'].get('frame_index') != entry.get('frame_index')):
            raise ValueError('Reviewed annotation/source mismatch')
        t = targets(doc)
        if not t['review_ready'] or not all(t['coordinate_mask']):
            continue
        rows.append(dict(image_id=entry['image_id'], image_path=entry['path'], image_sha256=entry['sha256'],
            annotation_path=str(annotation.relative_to(ROOT)), annotation_sha256=digest(annotation),
            width=entry['width'], height=entry['height'], court_group=COURT_A, split='train', targets=t))
    audit.update(eligible_images=len(rows), decision='Permission-cleared reviewed Court A training records only.')
    return rows, audit


def synthetic_scene(index, seed=42):
    """Nonmetric vector court fixtures; no real photographs or hidden annotations.

    Target pixels are the projected intersections of the drawn paint rectangle's
    reference paths. These are computational test labels, NOT real rule-edge
    annotations or an assertion of NBA/FIBA dimensions.
    """
    if index not in (0, 1):
        raise ValueError('This diagnostic defines exactly two generated views')
    rng = np.random.default_rng(seed + index)
    plane = np.full((768,512,3), (95,140,171) if index == 0 else (108,115,99), np.uint8)
    noise = rng.normal(0, 1.5, plane.shape[:2])[...,None]
    plane = np.clip(plane.astype(float)+noise,0,255).astype(np.uint8)
    for x in range(20,512,32):
        cv2.line(plane,(x,0),(x,767),(85,130,160) if index==0 else (100,107,90),1)
    paint = np.int32([[180,100],[332,100],[332,390],[180,390]])
    cv2.fillConvexPoly(plane,paint,(154,77,34) if index==0 else (47,54,154))
    white=(235,240,239)
    cv2.polylines(plane,[np.int32([[40,100],[472,100],[472,700],[40,700]])],True,white,4,cv2.LINE_AA)
    cv2.polylines(plane,[paint],True,white,4,cv2.LINE_AA)
    cv2.ellipse(plane,(256,390),(76,110),0,0,180,white,3,cv2.LINE_AA)
    cv2.ellipse(plane,(256,120),(207,485),0,0,180,white,3,cv2.LINE_AA)
    cv2.line(plane,(49,100),(49,120),white,3)
    cv2.line(plane,(463,100),(463,120),white,3)
    cv2.line(plane,(220,78),(292,78),(65,65,65),5)
    cv2.ellipse(plane,(256,95),(17,11),0,0,360,(30,145,240),3,cv2.LINE_AA)
    source=np.float32([[40,100],[472,100],[472,700],[40,700]])
    if index==0:
        size=(960,540); destination=np.float32([[100,110],[730,75],[900,500],[50,480]])
    else:
        size=(768,1024); destination=np.float32([[640,90],[700,770],[75,940],[100,190]])
    homography=cv2.getPerspectiveTransform(source,destination)
    image=cv2.warpPerspective(plane,homography,size,borderValue=(48,55,57),flags=cv2.INTER_LINEAR)
    reference=np.float32([[180,100],[332,100],[180,390],[332,390]])
    xy=cv2.perspectiveTransform(reference[None],homography)[0]
    assert cv2.isContourConvex(xy[[0,1,3,2]])
    return image,xy,homography


class SyntheticDataset:
    def __init__(self, directory, size=384, seed=42):
        self.records=[]; self.samples=[]
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
        for i in range(2):
            image,xy,H=synthetic_scene(i,seed);filename=directory/f'synthetic_court_{i}.png'
            save_png(filename,image);canvas,transform=letterbox(image,size)
            target=dict(ids=list(ROLES),xy=xy.tolist(),coordinate_mask=[True]*4,
                        visibility_mask=[True]*4,visibility_target=[1.]*4,states=['visible']*4,
                        review_ready=True,provenance='exact generated computational fixture, not a manual annotation')
            self.records.append(dict(image_id=f'synthetic_court_{i}',image_path=str(filename),
                image_sha256=digest(filename),court_group=f'generated_fixture_{i}',split='train',
                width=image.shape[1],height=image.shape[0],targets=target,
                source=dict(kind='generated_vector_fixture',seed=seed+i,external_assets=False,
                            authorization='Synthetic fallback explicitly authorized by user',
                            unitless_plane_to_image=H.tolist(),court_dimensions_m=None)))
            heat=gaussian_targets(to_canvas(xy,transform),[True]*4,size,size//2)
            self.samples.append(dict(image=imagenet_normalize(image_tensor(canvas)),heatmaps=torch.tensor(heat),
                coordinate_mask=torch.tensor([True]*4),visibility_mask=torch.tensor([True]*4),
                visibility_target=torch.ones(4),transform=transform))
        write_json(directory/'manifest.json',dict(purpose='DIAGNOSTIC_ONLY_NOT_OFFICIAL_DATASET',images=self.records))

    def __len__(self):return len(self.records)
    def __getitem__(self,i):return {k:v for k,v in self.samples[i].items() if k!='transform'}


@torch.no_grad()
def measure(model, features, dataset):
    model.eval();logits,visibility=model(features)
    batch={k:torch.stack([dataset[i][k] for i in range(len(dataset))]).to(logits.device)
           for k in ('heatmaps','coordinate_mask','visibility_mask','visibility_target')}
    a,b=masked_losses(logits,visibility,batch)
    rows=[];errors=[];canvas_errors=[];padding=[];close_pairs=[]
    for i,row in enumerate(dataset.records):
        prediction,peaks=decode(logits[i],dataset.samples[i]['transform'])
        metrics=image_metrics(prediction,row);metrics.update(predictions=prediction.tolist(),peak_scores=peaks.tolist())
        rows.append(metrics);errors.extend(metrics['errors'].values())
        canvas_errors.extend(np.linalg.norm(to_canvas(prediction,dataset.samples[i]['transform'])-
             to_canvas(row['targets']['xy'],dataset.samples[i]['transform']),axis=1).tolist())
        inside=((prediction[:,0]>=0)&(prediction[:,0]<row['width'])&
                (prediction[:,1]>=0)&(prediction[:,1]<row['height']))
        padding.extend([dict(image_id=row['image_id'],role=ROLES[j]) for j in range(4) if not inside[j]])
        # Diagnostic threshold only; never swap identities to improve the score.
        for j in range(4):
            for k in range(j+1,4):
                if np.linalg.norm(prediction[j]-prediction[k]) <= .01*np.hypot(row['width'],row['height']):
                    close_pairs.append(dict(image_id=row['image_id'],roles=[ROLES[j],ROLES[k]]))
    result=dict(heatmap_loss=float(a),visibility_loss=float(b),total_loss=float(a+.1*b),
        mean_pixel_error=float(np.mean([e['pixel_error'] for e in errors])),
        nme=float(np.mean([e['nme'] for e in errors])),pck1=float(np.mean([e['pck1'] for e in errors])),
        pck5=float(np.mean([e['pck5'] for e in errors])),
        all_four_success=sum(r['all_four_success_5pct'] for r in rows),images=len(rows),
        mean_canvas_error=float(np.mean(canvas_errors)),max_canvas_error=float(np.max(canvas_errors)),
        padding_peaks=padding,close_corner_pairs=close_pairs,per_image=rows,
        per_landmark={role:dict(mean_pixel_error=float(np.mean([r['errors'][role]['pixel_error'] for r in rows])),
            nme=float(np.mean([r['errors'][role]['nme'] for r in rows])),
            pck1=float(np.mean([r['errors'][role]['pck1'] for r in rows])),
            pck5=float(np.mean([r['errors'][role]['pck5'] for r in rows]))) for role in ROLES})
    result['memorized']=(result['pck1']==1 and result['all_four_success']==len(rows)
        and result['mean_canvas_error']<=2 and result['max_canvas_error']<=3
        and not padding and not close_pairs)
    return result


def train_stage(model, optimizer, dataset, destination, config, prior_steps=0):
    """Actual optimizer steps; only training metrics control stopping/selection."""
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=False)
    device=next(model.parameters()).device
    inputs=torch.stack([dataset[i]['image'] for i in range(len(dataset))]).to(device)
    batch={k:torch.stack([dataset[i][k] for i in range(len(dataset))]).to(device)
           for k in ('heatmaps','coordinate_mask','visibility_mask','visibility_target')}
    model.eval()
    with torch.no_grad():
        # no_grad, not inference_mode: cached tensors must support decoder backward.
        features=[f.detach() for f in model.encode(inputs)]
        direct=model(inputs)[0];cached=model(features)[0]
        assert torch.allclose(direct,cached,atol=1e-6,rtol=1e-5)
    backbone_before=state_fingerprint(model.backbone);model_before=state_fingerprint(model)
    initial=measure(model,features,dataset);initial.update(step=0,total_optimizer_steps=prior_steps)
    history=[initial];loss_steps=[];best_score=(-1.,-1.,float('-inf'));success_streak=0
    best_step=0;last_improvement=0;updates_verified=False;start=time.perf_counter()
    first_grad_norms={}
    # Saved labels remain immutable; only this diagnostic directory is writable.
    write_json(destination/'training_records.json',dataset.records)
    for step in range(1,config['max_steps']+1):
        model.train();optimizer.zero_grad(set_to_none=True)
        logits,visibility=model(features)
        a,b=masked_losses(logits,visibility,batch);loss=a+.1*b
        if not torch.isfinite(loss):raise ValueError('Nonfinite diagnostic loss')
        loss.backward()
        trainable=[(name,p) for name,p in model.named_parameters() if p.requires_grad]
        if not all(p.grad is not None and torch.isfinite(p.grad).all() for _,p in trainable):
            raise ValueError('Missing/nonfinite decoder gradient')
        assert all(p.grad is None for p in model.backbone.parameters())
        norm=torch.nn.utils.clip_grad_norm_([p for _,p in trainable],5.)
        if step==1:
            first_grad_norms={name:float(p.grad.norm()) for name,p in trainable}
            previous=[p.detach().clone() for _,p in trainable]
        optimizer.step()
        if step==1:
            updates_verified=any(not torch.equal(old,p) for old,(_,p) in zip(previous,trainable))
            assert updates_verified
        loss_steps.append(dict(step=step,total_optimizer_steps=prior_steps+step,
             heatmap_loss=float(a.detach()),visibility_loss=float(b.detach()),total_loss=float(loss.detach()),
             preclip_gradient_norm=float(norm)))
        if step%config['evaluate_every']==0 or step==1 or step==config['max_steps']:
            metrics=measure(model,features,dataset);metrics.update(step=step,total_optimizer_steps=prior_steps+step)
            history.append(metrics)
            score=(bool(metrics['memorized']),metrics['pck1'],-metrics['nme'])
            if score>best_score:
                best_score=score;best_step=step;last_improvement=step
                torch.save(dict(diagnostic_only=True,official_baseline=False,source=config['source'],
                    model_state=model.state_dict(),optimizer_state=optimizer.state_dict(),config=config,
                    model_ids=list(ROLES),step=step,total_optimizer_steps=prior_steps+step,
                    training_metrics=checkpoint_metadata(metrics)),destination/'best_diagnostic.pt')
            success_streak=success_streak+1 if metrics['memorized'] else 0
            write_json(destination/'history.json',history);write_json(destination/'optimizer_steps.json',loss_steps)
            print(f"{destination.name} step {step}: CE {metrics['heatmap_loss']:.4f}, "
                  f"pixel {metrics['mean_pixel_error']:.2f}, PCK1 {metrics['pck1']:.3f}, "
                  f"PCK5 {metrics['pck5']:.3f}, four {metrics['all_four_success']}/{len(dataset)}",flush=True)
            if success_streak>=2:break
            if step-last_improvement>=config['plateau_patience']:break
    last=history[-1]
    assert state_fingerprint(model.backbone)==backbone_before
    assert state_fingerprint(model)!=model_before
    optimizer_counts={int(state['step'].item()) for state in optimizer.state.values() if 'step' in state}
    assert optimizer_counts=={prior_steps+step}
    torch.save(dict(diagnostic_only=True,official_baseline=False,source=config['source'],model_state=model.state_dict(),
        optimizer_state=optimizer.state_dict(),config=config,model_ids=list(ROLES),step=step,
        total_optimizer_steps=prior_steps+step,training_metrics=checkpoint_metadata(last)),destination/'last_diagnostic.pt')
    # Check serialization and the uncached full image path independently.
    saved=torch.load(destination/'best_diagnostic.pt',map_location='cpu',weights_only=True)
    reloaded=ResNet18Heatmaps(config['decoder_channels'],initialize_pretrained=False).to(device)
    reloaded.load_state_dict(saved['model_state'],strict=True);reloaded.eval()
    with torch.no_grad():
        new_features=reloaded.encode(inputs)
        best=measure(reloaded,new_features,dataset)
        assert torch.allclose(reloaded(inputs)[0],reloaded(new_features)[0],atol=1e-6,rtol=1e-5)
    assert abs(best['nme']-saved['training_metrics']['nme'])<1e-8
    result=dict(status='PASS' if success_streak>=2 else 'FAIL',initial=initial,final=last,selected=best,
        optimizer_steps=step,total_optimizer_steps=prior_steps+step,selected_step=best_step,
        elapsed_seconds=time.perf_counter()-start,optimizer_updates_verified=updates_verified,
        optimizer_state_step_counts=sorted(optimizer_counts),backbone_unchanged=True,
        backbone_sha256_before=backbone_before,backbone_sha256_after=state_fingerprint(model.backbone),
        cache_equals_direct=True,checkpoint_reload_matches=True,first_gradient_norms=first_grad_norms,
        stop_reason='memorized_at_two_consecutive_checks' if success_streak>=2 else 'cap_or_plateau',
        generalization_evaluated=False)
    write_json(destination/'result.json',result)
    return result
