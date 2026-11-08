"""Inference-only spatial diagnosis of saved ResNet18 landmark checkpoints.

Writes new evidence, never trains, changes labels, or selects a replacement model.
Occlusion and feature removal are sensitivity probes, not causal explanations.
"""
from pathlib import Path
import argparse
import csv
import json
import sys
import zipfile

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from courtvision.landmark_annotations import digest_file, project_path, read_json, read_image, write_json
from courtvision.landmark_cnn import IDS, decode_predictions, to_canvas, from_canvas
from courtvision.landmark_transfer import TransferDataset, TransferPredictor, state_fingerprint
from courtvision.camera_alignment import canonical_paint


def csv_write(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def probability(logits):
    return logits.flatten(2).softmax(-1).reshape_as(logits)


def xy_array(prediction):
    return np.array([prediction[k]['candidate_xy'] for k in IDS])


def pearson(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def js_divergence(a, b):
    mid = (a+b)/2
    return float(.5*np.sum(a*np.log(np.maximum(a,1e-30)/np.maximum(mid,1e-30)))
                 +.5*np.sum(b*np.log(np.maximum(b,1e-30)/np.maximum(mid,1e-30))))


def native_heatmap_xy(xy, transform, size=96):
    return from_canvas((np.asarray(xy)+.5)*transform['size']/size-.5, transform)


def decode_probe(model, features, remove=(), interpolation='nearest'):
    lateral = [layer(f) for layer, f in zip(model.lateral, features)]
    lateral = [torch.zeros_like(v) if i in remove else v for i,v in enumerate(lateral)]
    x = model.refine[4](lateral[4])
    for level in range(3,-1,-1):
        kwargs = dict(align_corners=False) if interpolation=='bilinear' else {}
        x = F.interpolate(x, size=lateral[level].shape[-2:], mode=interpolation, **kwargs)
        x = model.refine[level](x+lateral[level])
    return model.heatmap_head(x), model.visibility_head(features[-1])


def draw_points(ax, gt, pred=None):
    ax.scatter(*gt, c='lime', marker='o', s=65, facecolors='none', linewidths=1.7)
    if pred is not None:
        ax.scatter(*pred, c='cyan', marker='x', s=65, linewidths=1.7)
    ax.set_xlim(-.5,639.5)
    ax.set_ylim(639.5,-.5)
    ax.axis('off')


def heatmap_figures(out, name, rgb, gt, predictions, maps, stats):
    vmax = float(max(p.max() for p in maps.values()))
    for overlay in (False,True):
        fig, axes = plt.subplots(2,4,figsize=(15,8.3),layout='constrained')
        for r,stage in enumerate(maps):
            for k,key in enumerate(IDS):
                ax=axes[r,k]
                if overlay:
                    ax.imshow(rgb,extent=(-.5,639.5,639.5,-.5))
                plotted=ax.imshow(maps[stage][k],cmap='magma',vmin=0,vmax=vmax,
                    interpolation='nearest',extent=(-.5,639.5,639.5,-.5),alpha=.65 if overlay else 1.)
                draw_points(ax,gt[k],predictions[stage][k])
                s=stats[stage][k]
                ax.set_title(f'{stage} {key} | peak {s["peak_probability"]:.4f}\n'
                             f'entropy {s["normalized_entropy"]:.3f} | error {s["error_px"]:.1f}px',fontsize=10)
        fig.colorbar(plotted,ax=axes,label='Spatial softmax probability / cell (same scale for all 8 panels)',shrink=.7)
        fig.suptitle(f'{name}: separate A/B/C/D heatmaps | circle: GT; X: decoded prediction\n'
                     '96x96 model grids; nearest display scaling, no per-channel contrast normalization',fontsize=12)
        fig.savefig(out/f'{name}_heatmaps_{"overlay" if overlay else "raw"}.png',dpi=140)
        plt.close(fig)


def occlusion_probe(model, tensor, logits, patch=32, step=16):
    """Log probability drop at each channel's ORIGINAL fixed peak.

    Two fills expose some replacement artifacts. No gradients/updates. Positive
    means that region supports this existing (often wrong) prediction under the
    perturbation. A probability change alone does not identify an object concept.
    """
    base=logits.flatten(2).log_softmax(-1)
    peaks=base.argmax(-1)
    base_score=base.gather(2,peaks.unsqueeze(-1))[0,:,0]
    positions=list(range(0,tensor.shape[-1]-patch+1,step))
    mean=tensor.mean((-1,-2),keepdim=True).expand_as(tensor)
    blur=np.stack([cv2.GaussianBlur(a,(0,0),8) for a in tensor[0].numpy()])
    replacements={'mean':mean, 'blur':torch.from_numpy(blur)[None]}
    result={}
    with torch.inference_mode():
        for fill,replacement in replacements.items():
            variants=[]
            for y in positions:
                for x in positions:
                    v=tensor.clone()
                    v[:,:,y:y+patch,x:x+patch]=replacement[:,:,y:y+patch,x:x+patch]
                    variants.append(v[0])
            scores=[]
            for start in range(0,len(variants),12):
                h,_=model(torch.stack(variants[start:start+12]))
                logp=h.flatten(2).log_softmax(-1)
                score=logp.gather(2,peaks.expand(h.shape[0],-1).unsqueeze(-1))[:,:,0]
                scores.append(base_score[None]-score)
            result[fill]=torch.cat(scores).T.reshape(4,len(positions),len(positions)).numpy()
    return result,positions


def occlusion_figure(out,name,stage,rgb,gt,pred,values):
    fig,axes=plt.subplots(2,4,figsize=(15,8.3),layout='constrained')
    limit=max(max(abs(x).max() for x in values.values()),.01)
    for row,fill in enumerate(values):
        for k,key in enumerate(IDS):
            ax=axes[row,k];ax.imshow(rgb)
            # Grid values are patch-center samples, not pixelwise attribution.
            im=ax.imshow(values[fill][k],cmap='coolwarm',vmin=-limit,vmax=limit,alpha=.65,
                         interpolation='nearest',extent=(26.167,612.833,612.833,26.167))
            draw_points(ax,gt[k],pred[k]);ax.set_title(f'{stage} {key} | {fill} fill',fontsize=10)
    fig.colorbar(im,ax=axes,label='Log probability drop at original peak (+ supports prediction)',shrink=.7)
    fig.suptitle(f'{name}: 32x32-input occlusion patches, stride 16 (~107px native patches)\n'
                 'Sensitivity to replacement, not semantic attribution; circles GT, X existing prediction',fontsize=12)
    fig.savefig(out/f'{name}_{stage}_occlusion.png',dpi=140);plt.close(fig)


def run(args):
    torch.set_num_threads(4)
    torch.manual_seed(20261108)
    torch.use_deterministic_algorithms(True)
    out=project_path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    if (out/'diagnostics.json').exists():
        raise FileExistsError('Use a new output directory; completed diagnoses are preserved.')
    dataset_path=project_path(args.dataset);run_path=project_path(args.run)
    protected=read_json(run_path/'protected_inputs.json')
    for path in run_path.rglob('*'):
        if path.is_file(): protected[path.relative_to(project_path('.')).as_posix()]=digest_file(path)
    for path in list(project_path('courtvision').glob('*.py'))+list(project_path('tools').glob('*landmark*.py')):
        protected[path.relative_to(project_path('.')).as_posix()]=digest_file(path)
    assert all(digest_file(project_path(p))==sha for p,sha in protected.items()),'Protected input changed before diagnosis'
    write_json(out/'protected_inputs.json',protected)
    rows=read_json(dataset_path/'splits/validation.json')['records']
    dataset=TransferDataset(rows)
    assert len(rows)==5 and all((r['width'],r['height'])==(640,640) for r in rows)
    checkpoints={'frozen':run_path/'frozen/20261110/best.pt','fine_tuned':run_path/'selected/resnet18_best.pt'}
    models={k:TransferPredictor(p,device='cpu').model for k,p in checkpoints.items()}
    fingerprints={k:state_fingerprint(m) for k,m in models.items()}
    tensor=torch.stack([dataset[i]['image'] for i in range(5)])
    all_stats=[];pairs=[];ablations=[];occlusion=[];labels=[];resolution=[];raw={};oracle=[]
    feature_shapes={};head_cosines={};fusion=[]
    saved={}
    with torch.inference_mode():
        for stage,model in models.items():
            features=model.encode(tensor)
            feature_shapes[stage]=[list(v.shape) for v in features]
            logits,vis=model.decode(features)
            saved[stage]=(features,logits,vis,probability(logits).numpy(),decode_predictions(logits,vis,[s['transform'] for s in dataset.samples]))
            w=model.heatmap_head.weight.flatten(1)
            head_cosines[stage]=F.cosine_similarity(w[0],w[2],dim=0).item()
            direct=model(tensor)[0]
            assert torch.equal(direct,logits)
            assert torch.allclose(probability(logits).sum((-1,-2)),torch.ones(5,4),atol=1e-6)
            for level in range(5):
                fusion.append(dict(stage=stage,level=level,lateral_rms=float(model.lateral[level](features[level]).square().mean().sqrt())))
            probes={'unchanged':((), 'nearest'),'remove_stem':((0,),'nearest'),
                    'remove_stem_layer1':((0,1),'nearest'),'remove_deep_layer4':((4,),'nearest'),
                    'deep_only':((0,1,2,3),'nearest'),'bilinear_no_retraining':((),'bilinear')}
            for probe,(removed,interp) in probes.items():
                h,v=decode_probe(model,features,removed,interp)
                if probe=='unchanged': assert torch.equal(h,logits)
                ps=decode_predictions(h,v,[s['transform'] for s in dataset.samples])
                errors=np.concatenate([np.linalg.norm(xy_array(p)-s['xy'],axis=1) for p,s in zip(ps,dataset.samples)])
                ablations.append(dict(stage=stage,probe=probe,mean_px=float(errors.mean()),nme=float(errors.mean()/np.hypot(640,640)),pck_005=float((errors<=np.hypot(640,640)*.05).mean())))

        for i,(record,sample) in enumerate(zip(rows,dataset.samples)):
            doc=read_json(project_path(record['label_path']));source=doc['image']['source']
            name=f"candidate_{source['candidate_id']:03d}"
            print('Diagnosing',name,flush=True)
            image=read_image(project_path(record['image_path']));rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
            gt=sample['xy'];transform=sample['transform'];preds={};maps={};per_stats={}
            assert transform['left']==0 and transform['top']==0
            schema_xy=np.array([p['court_xy'] for p in doc['landmark_schema']['landmarks']])
            assert np.allclose(schema_xy,canonical_paint())
            with zipfile.ZipFile(project_path(source['archive'])) as z:
                native=cv2.imdecode(np.frombuffer(z.read(source['archive_member']),np.uint8),cv2.IMREAD_COLOR)
            exact_native=bool(np.array_equal(native,image))
            original_doc=read_json(project_path('data/court_landmarks/labels')/Path(record['label_path']).name)
            assert original_doc==doc
            area=float(cv2.contourArea(gt.astype(np.float32),oriented=True))
            labels.append(dict(name=name,image_id=record['image_id'],review_status=doc['review_status'],
                states=[p['state'] for p in doc['landmarks']],xy=gt.tolist(),court_group=record['court_group'],
                schema_matches_canonical=True,convex=bool(cv2.isContourConvex(gt.astype(np.float32))),signed_area=area,
                original_annotation_identical=True,source_archive_pixels_identical=exact_native,
                upstream_stretch_declared='Stretch' in source.get('upstream_readme',''),
                geometry_review=doc['geometry_review'],source=source['path'],archive=source['archive'],archive_member=source['archive_member']))
            assert exact_native and all(p['state']=='visible' for p in doc['landmarks'])
            target=torch.from_numpy(sample['heatmaps'])[None]
            result=decode_predictions(target.clamp_min(1e-30).log(),torch.ones(1,4),[transform])[0]
            ideal=np.linalg.norm(xy_array(result)-gt,axis=1)
            oracle.append(dict(name=name,mean_error_px=float(ideal.mean()),max_error_px=float(ideal.max())))
            raw[f'{name}_targets']=sample['heatmaps']
            for stage,model in models.items():
                features,h,v,p,ps=saved[stage]
                maps[stage]=p[i];preds[stage]=xy_array(ps[i]);per_stats[stage]=[]
                raw[f'{name}_{stage}_logits']=h[i].numpy();raw[f'{name}_{stage}_probability']=p[i]
                for k,key in enumerate(IDS):
                    heat=p[i,k]; peak_idx=np.unravel_index(heat.argmax(),heat.shape)
                    peak_xy=native_heatmap_xy(peak_idx[::-1],transform)
                    yy,xx=np.mgrid[:96,:96]
                    gt_h=(to_canvas(gt[k],transform)+.5)/2-.5
                    mass=float(heat[((xx-gt_h[0])**2+(yy-gt_h[1])**2)<= (np.hypot(640,640)*.05/640*96)**2].sum())
                    row=dict(name=name,stage=stage,landmark=key,peak_x=float(peak_xy[0]),peak_y=float(peak_xy[1]),
                        prediction_x=float(preds[stage][k,0]),prediction_y=float(preds[stage][k,1]),
                        gt_x=float(gt[k,0]),gt_y=float(gt[k,1]),error_px=float(np.linalg.norm(preds[stage][k]-gt[k])),
                        peak_probability=float(heat.max()),normalized_entropy=ps[i][key]['heatmap_normalized_entropy'],
                        probability_mass_within_gt_pck_radius=mass)
                    all_stats.append(row);per_stats[stage].append(row)
                a,c=p[i,0],p[i,2]
                ia,ic=np.array(np.unravel_index(a.argmax(),a.shape)),np.array(np.unravel_index(c.argmax(),c.shape))
                qa,qc=a>=np.quantile(a,.99),c>=np.quantile(c,.99)
                pairs.append(dict(name=name,stage=stage,argmax_same_cell=bool(np.array_equal(ia,ic)),
                    argmax_distance_native_px=float(np.linalg.norm(ia-ic)*640/96),
                    decoded_distance_px=float(np.linalg.norm(preds[stage][0]-preds[stage][2])),
                    gt_distance_px=float(np.linalg.norm(gt[0]-gt[2])),pearson_probability=pearson(a,c),
                    js_divergence_nats=js_divergence(a,c),top_one_percent_jaccard=float(np.logical_and(qa,qc).sum()/np.logical_or(qa,qc).sum())))
                occ,positions=occlusion_probe(model,tensor[i:i+1],h[i:i+1])
                occlusion_figure(out,name,stage,rgb,gt,preds[stage],occ)
                for fill,values in occ.items():
                    raw[f'{name}_{stage}_occlusion_{fill}']=values
                    for k,key in enumerate(IDS):
                        ids=np.argsort(values[k].ravel())[-5:][::-1]
                        for rank,idx in enumerate(ids):
                            gy,gx=np.unravel_index(idx,values[k].shape)
                            # Coordinates of occluding patch, not a new landmark label.
                            x,y=positions[gx],positions[gy]
                            corners=from_canvas(np.array([[x-.5,y-.5],[x+31.5,y+31.5]]),transform)
                            occlusion.append(dict(name=name,stage=stage,fill=fill,landmark=key,rank=rank+1,
                                left=float(corners[0,0]),top=float(corners[0,1]),right=float(corners[1,0]),bottom=float(corners[1,1]),
                                log_probability_drop=float(values[k,gy,gx]),
                                fill_sensitivity_correlation=pearson(occ['mean'][k],occ['blur'][k])))
            heatmap_figures(out,name,rgb,gt,preds,maps,per_stats)
            # Ground truth and downsampled input, plus each actual feature-grid energy.
            fig,axes=plt.subplots(1,7,figsize=(21,3.5),layout='constrained')
            axes[0].imshow(rgb);axes[0].plot(*np.vstack([gt,gt[0]]).T,color='lime')
            for key,point in zip(IDS,gt): axes[0].text(*point,key,color='yellow',fontsize=12)
            axes[0].set_title('Native 640x640 / GT')
            axes[1].imshow(cv2.cvtColor(sample['image'],cv2.COLOR_BGR2RGB),interpolation='nearest');axes[1].set_title('Actual 192x192 input')
            for level in range(5):
                energy=saved['fine_tuned'][0][level][i].square().mean(0).sqrt().numpy()
                axes[level+2].imshow(energy,cmap='magma',interpolation='nearest')
                axes[level+2].set_title(f'{["stem","layer1","layer2","layer3","layer4"][level]} {energy.shape[0]}x{energy.shape[1]}')
            for ax in axes:ax.axis('off')
            fig.suptitle(f'{name}: feature RMS energy (separate display scales; NOT keypoint attribution)')
            fig.savefig(out/f'{name}_feature_grids.png',dpi=130);plt.close(fig)

        # Compare identity collapse with the training observations, without updates.
        train=TransferDataset(read_json(dataset_path/'splits/train.json')['records'])
        train_summary={}
        for stage,model in models.items():
            distances=[];errors=[];similarities=[]
            for start in range(0,len(train),6):
                ts=train.samples[start:start+6]
                h,v=model(torch.stack([train[j]['image'] for j in range(start,min(start+6,len(train)))]))
                ps=decode_predictions(h,v,[s['transform'] for s in ts]);probs=probability(h).numpy()
                for j,(p,s) in enumerate(zip(ps,ts)):
                    xy=xy_array(p);valid=s['coordinate_mask'];diag=np.hypot(s['transform']['width'],s['transform']['height'])
                    errors.extend((np.linalg.norm(xy-s['xy'],axis=1)[valid]/diag).tolist())
                    if valid[0] and valid[2]: distances.append(float(np.linalg.norm(xy[0]-xy[2])/diag))
                    similarities.append(pearson(probs[j,0],probs[j,2]))
            train_summary[stage]=dict(images=len(train),valid_ac_pairs=len(distances),ac_within_one_percent_diagonal=sum(x<.01 for x in distances),
                mean_ac_heatmap_pearson=float(np.mean(similarities)),nme=float(np.mean(errors)),pck_005=float(np.mean(np.array(errors)<=.05)))

    np.savez_compressed(out/'raw_heatmaps_and_occlusion.npz',**raw)
    csv_write(out/'landmark_heatmap_statistics.csv',all_stats)
    csv_write(out/'ac_overlap.csv',pairs)
    csv_write(out/'inference_sensitivity_probes.csv',ablations)
    csv_write(out/'occlusion_top_regions.csv',occlusion)
    write_json(out/'label_audit.json',labels)
    result=dict(checkpoints={k:dict(path=str(p),sha256=digest_file(p)) for k,p in checkpoints.items()},
        feature_shapes=feature_shapes,decoder_output=[5,4,96,96],input_shape=list(tensor.shape),
        head_ac_weight_cosine=head_cosines,lateral_rms=fusion,oracle_decode=oracle,
        heatmap_grid_spacing_native_px=640/96,nearest_grid_max_quantization_error_native_px=float(np.sqrt(2)*640/96/2),
        train_summary=train_summary,occlusion_patch_input_px=32,occlusion_stride_input_px=16,
        occlusion_fills=['per-image RGB mean','Gaussian blur sigma 8 input px'],
        train_performed=False,test_inference_performed=False,labels_changed=False,
        interpretation='Occlusion, skip removal and interpolation changes are inference-only sensitivity probes; they do not establish causality or validate an untrained architecture.')
    assert all(state_fingerprint(m)==fingerprints[k] for k,m in models.items())
    assert all(digest_file(project_path(p))==sha for p,sha in protected.items())
    result['protected_files_unchanged']=len(protected)
    write_json(out/'diagnostics.json',result)
    print(json.dumps(dict(output=str(out),preserved_files=len(protected),oracle_max_px=max(r['max_error_px'] for r in oracle)),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',default='data/court_landmark_training/expanded75_20261108')
    parser.add_argument('--run',default='outputs/court_landmark_cnn/resnet18_transfer_20261108')
    parser.add_argument('--output',default='outputs/court_landmark_cnn/resnet18_spatial_diagnosis_20261108')
    run(parser.parse_args())
