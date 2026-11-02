"""Read-only diagnosis plus one bounded four-training-image memorization check.

No validated labels, splits, first-run checkpoints or integration code are edited.
The sanity model is an implementation probe, never a replacement selected on test.
"""
from collections import defaultdict
from pathlib import Path
import argparse
import csv
import json
import sys
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from courtvision.landmark_annotations import digest_file, project_path, read_image, read_json, write_json, write_png
from courtvision.landmark_cnn import (IDS,LandmarkDataset,LandmarkPredictor,LandmarkUNet,
    letterbox,to_canvas,from_canvas,decode_predictions,masked_losses,image_tensor)
from tools.train_court_landmarks import (seed_everything,aggregate_metrics,evaluate,csv_rows,draw_prediction)
from tools.report_court_landmark_experiment import contact_sheet
from tools.validate_court_landmarks import CANONICAL_MAPPING,signed_area


def typed_rows(path):
    with path.open(encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in ('coordinate_mask','visibility_mask','gt_visible','predicted_visible','head_visible','in_image','pck_005','pck_010'):
            row[key] = None if row[key]=='' else row[key]=='True'
        for key in ('width','height','visibility_probability','error_px','error_diagonal','heatmap_peak_probability','heatmap_normalized_entropy'):
            row[key] = None if row[key]=='' else float(row[key])
        for key in ('gt_xy','predicted_xy'):
            row[key] = json.loads(row[key]) if row[key] else None
    return rows


def source_name(record):
    source = read_json(project_path(record['label_path']))['image']['source']
    if 'candidate_id' in source:
        return f"candidate_{source['candidate_id']:03d}"
    return f"{source['video']} frame {source['frame_index']}" if 'video' in source else source['origin']


def summary_by_source(records, rows_by_split):
    lookup = {r['image_id']:r for r in records}
    result = []
    for split,rows in rows_by_split.items():
        for field in ('source_kind','court_group','target_basket'):
            values = sorted({str(lookup[r['image_id']].get(field)) for r in rows})
            for value in values:
                subset = [r for r in rows if str(lookup[r['image_id']].get(field))==value]
                result.append(dict(split=split,field=field,value=value,**aggregate_metrics(subset)))
    return result


def visibility_analysis(records, rows_by_split, config, epochs, negative_weight=10.):
    counts, scores = [], []
    for split,rows in rows_by_split.items():
        for name in IDS:
            subset = [r for r in rows if r['landmark']==name and r['visibility_mask']]
            positive = sum(r['gt_visible'] for r in subset)
            negative = len(subset)-positive
            counts.append(dict(split=split,landmark=name,positive=positive,negative=negative,
                global_weighted_constant_optimum=positive/(positive+negative_weight*negative)
                    if split=='train' and subset else None))
            probability = [r['visibility_probability'] for r in subset]
            scores.append(dict(split=split,landmark=name,mean=float(np.mean(probability)),
                std=float(np.std(probability)),minimum=min(probability),maximum=max(probability)))
    train = [r for r in records if r['split']=='train']
    target = torch.tensor([r['targets']['visibility_target'] for r in train],dtype=torch.float32)
    mask = torch.tensor([r['targets']['visibility_mask'] for r in train],dtype=torch.float32)
    loader = DataLoader(torch.utils.data.TensorDataset(target,mask),batch_size=config['batch_size'],shuffle=True,
        generator=torch.Generator().manual_seed(config['seed']),num_workers=0)
    numerator, denominator = torch.zeros(4),torch.zeros(4)
    # Reconstruct the scalar BCE weighting across the same seeded training batches.
    # This describes the best image-independent visibility output, not the CNN optimum.
    for _ in range(epochs):
        for y,m in loader:
            weights = torch.where(y>0,1.,negative_weight)*m
            weights = weights/weights.sum().clamp_min(1)
            numerator += (weights*y).sum(0)
            denominator += weights.sum(0)
    return dict(counts=counts,predicted_score_distributions=scores,epochs_reconstructed=epochs,
        negative_weight=negative_weight,
        batch_normalized_constant_optimum=dict(zip(IDS,(numerator/denominator).tolist())),
        note='Per-batch normalization changes the constant optimum from the simple global weighted class ratio. '
             'All these optimal priors exceed 0.5, even before considering image features.')


def collapse_analysis(records, rows_by_split, prior):
    lookup = {r['image_id']:r for r in records}
    output = dict(distributions=[],pair_separation=[],nearest_gt_confusion={})
    for split,rows in rows_by_split.items():
        by_image = defaultdict(dict)
        for row in rows:
            by_image[row['image_id']][row['landmark']] = row
        confusion = np.zeros((4,4),int)
        for k,name in enumerate(IDS):
            subset = [r for r in rows if r['landmark']==name and r['coordinate_mask']]
            if not subset:
                continue
            gt = np.array([np.array(r['gt_xy'])/[r['width'],r['height']] for r in subset])
            pred = np.array([np.array(r['predicted_xy'])/[r['width'],r['height']] for r in subset])
            prior_xy = np.array(prior['xy_normalized'][name])
            output['distributions'].append(dict(split=split,landmark=name,n=len(subset),
                gt_mean=gt.mean(0).tolist(),pred_mean=pred.mean(0).tolist(),gt_std=gt.std(0).tolist(),pred_std=pred.std(0).tolist(),
                mean_distance_from_training_mean=float(np.linalg.norm(pred-prior_xy,axis=1).mean()),
                fraction_within_005_of_training_mean=float((np.linalg.norm(pred-prior_xy,axis=1)<=.05).mean())))
            for row in subset:
                candidates = [(j,v['gt_xy']) for j,n in enumerate(IDS)
                    if (v:=by_image[row['image_id']][n])['coordinate_mask']]
                nearest = min(candidates,key=lambda pair:np.linalg.norm(np.array(pair[1])-row['predicted_xy']))[0]
                confusion[k,nearest] += 1
        output['nearest_gt_confusion'][split] = dict(rows_predicted_id=list(IDS),columns_nearest_gt_id=list(IDS),counts=confusion.tolist())
        for image_id,points in by_image.items():
            b,c = points['B'],points['C']
            if not (b['coordinate_mask'] and c['coordinate_mask']):
                continue
            diag = np.hypot(b['width'],b['height'])
            observed = float(np.linalg.norm(np.array(b['gt_xy'])-c['gt_xy']))
            predicted = float(np.linalg.norm(np.array(b['predicted_xy'])-c['predicted_xy']))
            output['pair_separation'].append(dict(split=split,image_id=image_id,source=source_name(lookup[image_id]),
                gt_bc_px=observed,pred_bc_px=predicted,gt_bc_diagonal=observed/diag,pred_bc_diagonal=predicted/diag,
                predicted_to_gt_ratio=predicted/observed if observed else None,
                near_collision=bool(predicted/diag<.02 and observed/diag>.03)))
    return output


def transform_audit(dataset):
    rows = []
    for record,sample in zip(dataset.records,dataset.samples):
        transform = sample['transform']
        mask = sample['coordinate_mask']
        mapped = to_canvas(sample['xy'],transform)
        inverse = from_canvas(mapped,transform)
        logits = torch.from_numpy(np.log(np.maximum(sample['heatmaps'],1e-30))).unsqueeze(0)
        oracle = decode_predictions(logits,torch.ones(1,4),[transform])[0]
        for k,name in enumerate(IDS):
            if not mask[k]:
                if sample['heatmaps'][k].sum()!=0 or not np.isnan(sample['xy'][k]).all():
                    raise ValueError('Missing keypoint became a coordinate target.')
                continue
            actual = sample['xy'][k]
            decoded = np.array(oracle[name]['candidate_xy'])
            input_error = float(np.linalg.norm(to_canvas(decoded,transform)-mapped[k]))
            rows.append(dict(image_id=record['image_id'],landmark=name,source=source_name(record),
                width=record['width'],height=record['height'],original_xy=actual.tolist(),
                canvas_xy=mapped[k].tolist(),
                heatmap_xy=((mapped[k]+.5)*sample['heatmaps'].shape[-1]/transform['size']-.5).tolist(),
                roundtrip_error_px=float(np.linalg.norm(inverse[k]-actual)),
                gaussian_sum=float(sample['heatmaps'][k].sum()),
                oracle_decoded_xy=decoded.tolist(),oracle_error_native_px=float(np.linalg.norm(decoded-actual)),
                oracle_error_input_px=input_error,oracle_nme=float(np.linalg.norm(decoded-actual)/np.hypot(record['width'],record['height']))))
    # Independent image-domain check: a real marker resized by OpenCV must land
    # where to_canvas predicts; this is not just two inverse formulas agreeing.
    markers = []
    for width,height in ((640,640),(960,540),(3840,2160),(311,907),(777,431)):
        for fx,fy in ((.21,.31),(.73,.67)):
            im = np.zeros((height,width,3),np.uint8)
            xy = np.array([round(width*fx),round(height*fy)],np.float32)
            cv2.circle(im,tuple(xy.astype(int)),max(3,round(max(width,height)/192*4)),(0,255,0),-1)
            canvas,t = letterbox(im,192)
            weight = np.maximum(canvas[:,:,1].astype(float)-canvas[:,:,0],0)
            yy,xx = np.mgrid[:192,:192]
            observed = np.array([(xx*weight).sum(),(yy*weight).sum()])/weight.sum()
            expected = to_canvas(xy,t)
            markers.append(dict(width=width,height=height,original_xy=xy.tolist(),expected=expected.tolist(),
                observed=observed.tolist(),error_input_px=float(np.linalg.norm(observed-expected))))
    return dict(points=rows,image_resize_markers=markers,
        maximum_roundtrip_native_px=max(r['roundtrip_error_px'] for r in rows),
        maximum_oracle_native_px=max(r['oracle_error_native_px'] for r in rows),
        maximum_oracle_input_px=max(r['oracle_error_input_px'] for r in rows),
        maximum_oracle_nme=max(r['oracle_nme'] for r in rows),
        maximum_independent_resize_input_px=max(r['error_input_px'] for r in markers))


def identity_audit(records, dataset_root):
    result = []
    for record in records:
        doc = read_json(project_path(record['label_path']))
        fully_visible = all(p['state']=='visible' for p in doc['landmarks'])
        row = dict(image_id=record['image_id'],source=source_name(record),split=record['split'],kind=record['source_kind'],
            target_basket=record['target_basket'],geometry_review=doc['geometry_review'],
            ids=[p['id'] for p in doc['landmarks']],fully_visible=fully_visible)
        if fully_visible:
            xy = np.array([p['xy'] for p in doc['landmarks']],np.float32)
            row.update(convex=bool(cv2.isContourConvex(xy)),signed_area=signed_area(xy))
        if record['source_kind']=='external':
            raw = read_json(dataset_root/'sources'/f"{record['image_id']}.json")
            ids = CANONICAL_MAPPING[record['target_basket']]
            row['matches_original_ids_and_coordinates'] = all(p['external_id']==name and p['xy']==raw['all_ids'][name]['xy']
                and raw['all_ids'][name]['visibility']==2 for p,name in zip(doc['landmarks'],ids))
            row['original_ids'] = ids
        result.append(row)
    return result


def overlay_review(records, first_run, output):
    pages = []
    for i in range(0,len(records),4):
        items = []
        for index,record in enumerate(records[i:i+4],i):
            src = f"{record['split']} | {record['source_kind']} | {record['target_basket']}"
            items.append((first_run/'predictions'/record['split']/f"{record['image_id']}.png",
                          [f'{index:02d}: '+source_name(record),src,'Original run: GT green / prediction magenta']))
        path = output/f'review_{i//4:02d}.png'
        contact_sheet(items,path)
        pages.append(path.name)
    return pages


def diagnostic_figures(output, records, rows_by_split, predictor, prior):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(2,4,figsize=(14,7))
    for col,name in enumerate(IDS):
        for split,color in [('train','#7c99b3'),('validation','#db8b25'),('test','#bb3246')]:
            subset = [r for r in rows_by_split[split] if r['landmark']==name and r['coordinate_mask']]
            for axis,key in ((axes[0,col],'gt_xy'),(axes[1,col],'predicted_xy')):
                xy = np.array([np.array(r[key])/[r['width'],r['height']] for r in subset])
                axis.scatter(xy[:,0],xy[:,1],s=20,label=split,c=color,alpha=.7)
        for axis in axes[:,col]:
            axis.scatter(*prior['xy_normalized'][name],c='black',marker='*',s=100,label='train mean')
            axis.set_xlim(-.05,1.05)
            axis.set_ylim(1.08,-.05)
            axis.grid(alpha=.2)
        axes[0,col].set_title(name+' ground truth')
        axes[1,col].set_title(name+' predictions')
    axes[0,0].legend(fontsize=7)
    fig.suptitle('Normalized native coordinates: image-dependent errors, not one fixed image location')
    fig.tight_layout()
    fig.savefig(output/'coordinate_distributions.png',dpi=160)
    plt.close(fig)
    # Inspect model input and all four heatmaps on diverse labeled sources.
    selected = [r for r in records if source_name(r) in ('IMG_3110.MOV frame 0','candidate_030','video_test_5.mp4 frame 0')]
    selected += [next(r for r in records if r['source_kind']=='external' and r['target_basket']==side) for side in ('left','right')]
    size = predictor.config['input_size']
    dataset = LandmarkDataset(selected,size,False,predictor.config['sigma'])
    for i,(record,sample) in enumerate(zip(dataset.records,dataset.samples)):
        with torch.inference_mode():
            logits,_ = predictor.model(image_tensor(sample['image']).unsqueeze(0).to(predictor.device))
        probability = logits.flatten(2).softmax(-1).reshape(4,size//2,size//2).cpu().numpy()
        fig,axes = plt.subplots(1,5,figsize=(14,3.2))
        axes[0].imshow(cv2.cvtColor(sample['image'],cv2.COLOR_BGR2RGB))
        axes[0].set_title(f'Actual {size}px input')
        mapped = to_canvas(sample['xy'],sample['transform'])
        for k,name in enumerate(IDS):
            axes[k+1].imshow(probability[k],cmap='magma')
            if sample['coordinate_mask'][k]:
                xy = (mapped[k]+.5)/2-.5
                axes[k+1].plot(xy[0],xy[1],'g+',markersize=10)
            top = sample['transform']['top']/2
            bottom = (sample['transform']['top']+sample['transform']['resized_height'])/2
            axes[k+1].axhline(top-.5,color='cyan',linewidth=.5)
            axes[k+1].axhline(bottom-.5,color='cyan',linewidth=.5)
            axes[k+1].set_title(name+' heatmap / GT +')
        for axis in axes:
            axis.axis('off')
        fig.suptitle(source_name(record)+' | cyan lines bound real image content')
        fig.tight_layout()
        fig.savefig(output/f'heatmaps_{i:02d}.png',dpi=160)
        plt.close(fig)


def supporting_figures(first, output, records, rows_by_split):
    """Additional evidence from frozen predictions; no model fitting or threshold tuning."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    prior = read_json(first/'mean_position_prior.json')
    fig,axes = plt.subplots(1,2,figsize=(10,4))
    for ax,metric,title in zip(axes,('nme_diagonal','pck_005'),('NME / image diagonal (lower better)','PCK at 5% diagonal (higher better)')):
        for offset,suffix,label,color in ((-.18,'metrics','Selected CNN','#a6428e'),(.18,'baseline','Training mean baseline','#3897cb')):
            values = [read_json(first/f'{s}_{suffix}.json')['coordinates'][metric] for s in rows_by_split]
            bars = ax.bar(np.arange(3)+offset,values,width=.36,label=label,color=color)
            ax.bar_label(bars,fmt='%.3f',fontsize=9)
        ax.set_xticks(range(3),['train (214 points)','validation (20)','test (8)'])
        ax.set_title(title)
        ax.set_ylim(0,1 if metric=='pck_005' else .3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output/'baseline_metrics.png',dpi=160)
    plt.close(fig)
    selected = [r for r in records if r['split']=='test' and any(r['targets']['coordinate_mask'])]
    fig,axes = plt.subplots(len(selected),1,figsize=(11,10))
    for ax,record in zip(np.atleast_1d(axes),selected):
        im = read_image(project_path(record['image_path']))
        ax.imshow(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
        for row in [r for r in rows_by_split['test'] if r['image_id']==record['image_id']]:
            for xy,color,marker,prefix in ((row['gt_xy'],'#20f020','o','GT'),
                    (row['predicted_xy'],'magenta','x','CNN'),
                    (np.array(prior['xy_normalized'][row['landmark']])*[record['width'],record['height']],'cyan','s','mean')):
                if xy is not None:
                    ax.plot(*xy,marker=marker,color=color,markersize=6,fillstyle='none')
                    ax.annotate(prefix+' '+row['landmark'],xy,xytext=(5,-10),textcoords='offset points',
                                fontsize=9,color=color,bbox=dict(facecolor='black',alpha=.6,pad=1))
        ax.set_title(source_name(record)+' | green GT, magenta CNN, cyan training mean')
        # Include raw outside-image candidates instead of hiding model errors.
        ax.set_xlim(0,record['width'])
        ax.set_ylim(record['height']*1.06,0)
    fig.tight_layout()
    fig.savefig(output/'baseline_test_comparison.png',dpi=160)
    plt.close(fig)
    selected = [next(r for r in records if source_name(r)=='IMG_3110.MOV frame 0')]
    selected += [next(r for r in records if r['source_kind']=='external' and r['target_basket']==side) for side in ('left','right')]
    fig,axes = plt.subplots(1,3,figsize=(15,6))
    colors = ['#ffd050','#60f060','#40dcff','#fa80ff']
    for ax,record in zip(axes,selected):
        im = read_image(project_path(record['image_path']))
        doc = read_json(project_path(record['label_path']))
        ax.imshow(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
        xy = np.array([p['xy'] for p in doc['landmarks']])
        ax.plot(*np.vstack([xy,xy[0]]).T,'w-',linewidth=1)
        for p,color in zip(doc['landmarks'],colors):
            ax.plot(*p['xy'],'o',color=color)
            name = p['id']+(f" / original {p['external_id']}" if 'external_id' in p else '')
            ax.annotate(name,p['xy'],xytext=(6,-7),textcoords='offset points',color=color,fontsize=9,
                        bbox=dict(facecolor='black',alpha=.75,pad=1))
        ax.set_title(source_name(record)+'\n'+str(record['target_basket']),fontsize=9)
        ax.axis('off')
    fig.suptitle('Saved labels: A-D baseline, B-C free-throw edge; A-B and D-C lane sides')
    fig.tight_layout()
    fig.savefig(output/'identity_comparison.png',dpi=180)
    plt.close(fig)
    fig,axes = plt.subplots(1,4,figsize=(12,4),sharey=True)
    for k,(ax,name) in enumerate(zip(axes,IDS)):
        for target,color,label in ((False,'#d33b30','not visible'),(True,'#237bcc','visible')):
            values = [r['visibility_probability'] for r in rows_by_split['test'] if r['landmark']==name and r['gt_visible']==target]
            ax.scatter(np.arange(len(values))*.1+(1 if target else 0),values,c=color,label=label,s=50)
        ax.axhline(.5,ls='--',color='grey')
        ax.set_ylim(0,1.05)
        ax.set_xticks([0,1],['GT hidden','GT visible'])
        ax.set_title(name)
    axes[0].set_ylabel('Visibility head probability (uncalibrated)')
    fig.suptitle('Hidden and visible test points receive similar scores; threshold was fixed at 0.5')
    fig.tight_layout()
    fig.savefig(output/'visibility_scores.png',dpi=160)
    plt.close(fig)


def sanity_overfit(records, output, config, max_steps):
    """Four images from TRAIN only; no val/test examples or selection in this probe."""
    eligible = [r for r in records if r['split']=='train']
    chosen = [next(r for r in eligible if source_name(r)==name)
              for name in ('candidate_010','IMG_3110.MOV frame 0')]
    chosen += [next(r for r in eligible if r['source_kind']=='external' and r['target_basket']==side)
               for side in ('left','right')]
    seed_everything(20261103,4)
    data = LandmarkDataset(chosen,config['input_size'],False,config['sigma'])
    model = LandmarkUNet(config['base_channels'])
    optimizer = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=0.)
    batch = next(iter(DataLoader(data,batch_size=4,shuffle=False)))
    trace, best, best_metrics, best_predictions = [],float('inf'),None,None
    streak = 0
    started = time.perf_counter()
    for step in range(1,max_steps+1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits,visible = model(batch['image'])
        a,b = masked_losses(logits,visible,batch,negative_weight=10.)
        loss = a+.25*b
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        optimizer.step()
        if step==1 or step%10==0 or step==max_steps:
            metrics,predictions,_ = evaluate(model,data,torch.device('cpu'),config,10.)
            errors = []
            for sample,points in zip(data.samples,predictions):
                for k,name in enumerate(IDS):
                    if sample['coordinate_mask'][k]:
                        errors.append(float(np.linalg.norm(to_canvas(points[name]['candidate_xy'],sample['transform'])-
                                                           to_canvas(sample['xy'][k],sample['transform']))))
            score = float(np.mean(errors))
            trace.append(dict(step=step,heatmap_loss=float(a.detach()),visibility_loss=float(b.detach()),
                mean_input_error_px=score,max_input_error_px=max(errors),
                nme=metrics['coordinates']['nme_diagonal'],pck_005=metrics['coordinates']['pck_005']))
            if score<best:
                best,best_metrics,best_predictions = score,metrics,predictions
                torch.save(dict(model_state=model.state_dict(),config=config,schema=read_json(project_path(chosen[0]['label_path']))['landmark_schema'],
                    step=step,purpose='Four TRAIN-image memorization sanity check; not a generalization model.'),output/'sanity_only.pt')
            print(f'Sanity step {step:03d}/{max_steps}: mean input error={score:.3f}px, max={max(errors):.3f}px, '
                  f"PCK@.05={metrics['coordinates']['pck_005']:.3f}",flush=True)
            streak = streak+1 if score<=.75 and max(errors)<=1.5 else 0
            if streak>=3:
                break
    selected = torch.load(output/'sanity_only.pt',map_location='cpu',weights_only=True)
    results = dict(selected_images=[dict(image_id=r['image_id'],source=source_name(r),split=r['split']) for r in chosen],
        seed=20261103,steps_completed=step,max_steps=max_steps,best_step=selected['step'],
        seconds=time.perf_counter()-started,augment=False,optimizer='AdamW lr=0.003 weight_decay=0',
        same_original_architecture_and_targets=True,metrics=best_metrics,
        criterion='Mean input error <=0.75px and max <=1.5px on 16 supervised points for three 10-step checks.',
        passed=streak>=3,history=trace,note='Memorization only; no claim about new images. All four targets are fully visible.')
    per_point,items = [],[]
    for r,sample,points in zip(data.records,data.samples,best_predictions):
        doc = read_json(project_path(r['label_path']))
        image = read_image(project_path(r['image_path']))
        path = output/f"sanity_{r['image_id']}.png"
        write_png(path,draw_prediction(image,points,doc,title='Four-image sanity | '+source_name(r)))
        items.append((path,[source_name(r),'TRAIN only | memorization probe | no augmentation','Original resolution overlay']))
        for k,name in enumerate(IDS):
            pixel = float(np.linalg.norm(np.array(points[name]['candidate_xy'])-sample['xy'][k]))
            inp = float(np.linalg.norm(to_canvas(points[name]['candidate_xy'],sample['transform'])-to_canvas(sample['xy'][k],sample['transform'])))
            per_point.append(dict(image_id=r['image_id'],source=source_name(r),landmark=name,error_native_px=pixel,error_input_px=inp))
    results['best_max_input_error_px'] = max(r['error_input_px'] for r in per_point)
    results['best_mean_input_error_px'] = float(np.mean([r['error_input_px'] for r in per_point]))
    write_json(output/'sanity.json',results)
    csv_rows(output/'sanity_per_point.csv',per_point)
    contact_sheet(items,output/'sanity_comparison.png')
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',default='outputs/court_landmark_cnn/first_20261102')
    parser.add_argument('--dataset',default='data/court_landmark_training/first_experiment_20261102')
    parser.add_argument('--output',default='outputs/court_landmark_diagnostics/first_20261103')
    parser.add_argument('--sanity-steps',type=int,default=400)
    args = parser.parse_args()
    root,first,data,output = project_path('.'),project_path(args.run),project_path(args.dataset),project_path(args.output)
    if output.exists() or not output.is_relative_to(root/'outputs') or not 10<=args.sanity_steps<=400:
        raise ValueError('Use a new outputs directory and a bounded 10–400-step sanity check.')
    output.mkdir(parents=True)
    before = read_json(first/'input_hashes.json')
    paths = [p for p in first.rglob('*') if p.is_file()]+[root/'courtvision/landmark_cnn.py',root/'tools/train_court_landmarks.py']
    before.update({p.relative_to(root).as_posix():digest_file(p) for p in paths})
    if any(digest_file(root/n)!=sha for n,sha in before.items()):
        raise ValueError('Protected first-run inputs changed before diagnosis.')
    write_json(output/'input_hashes.json',before)
    config = read_json(first/'config.json')
    seed_everything(20261103,4)
    records = read_json(data/'training_index.json')['records']
    rows = {split:typed_rows(first/f'{split}_per_landmark.csv') for split in ('train','validation','test')}
    write_json(output/'source_performance.json',summary_by_source(records,rows))
    negative_weight = read_json(first/'training_supervision.json')['negative_visibility_weight']
    write_json(output/'visibility.json',visibility_analysis(records,rows,config,
        read_json(first/'selection.json')['best_epoch'],negative_weight))
    collapse = collapse_analysis(records,rows,read_json(first/'mean_position_prior.json'))
    write_json(output/'collapse.json',collapse)
    csv_rows(output/'pair_separation.csv',collapse['pair_separation'])
    dataset = LandmarkDataset(records,config['input_size'],False,config['sigma'])
    transforms = transform_audit(dataset)
    write_json(output/'transforms.json',transforms)
    csv_rows(output/'coordinate_roundtrip.csv',transforms['points'])
    write_json(output/'identities.json',identity_audit(records,data))
    write_json(output/'overlay_pages.json',overlay_review(records,first,output))
    predictor = LandmarkPredictor(first/'best.pt','cpu')
    diagnostic_figures(output,records,rows,predictor,read_json(first/'mean_position_prior.json'))
    supporting_figures(first,output,records,rows)
    # Last checkpoint training performance distinguishes channel underfitting at
    # selection from inability to learn; no new held-out model evaluation is used.
    train = LandmarkDataset([r for r in records if r['split']=='train'],config['input_size'],False,config['sigma'])
    last = LandmarkPredictor(first/'last.pt','cpu')
    last_metrics,_,last_rows = evaluate(last.model,train,torch.device('cpu'),config,negative_weight)
    write_json(output/'last_checkpoint_train_metrics.json',last_metrics)
    csv_rows(output/'last_checkpoint_train_per_point.csv',last_rows)
    sanity = sanity_overfit(records,output,config,args.sanity_steps)
    changed = [n for n,sha in before.items() if digest_file(root/n)!=sha]
    write_json(output/'preservation.json',dict(checked=len(before),changed=changed))
    if changed:
        raise ValueError('Protected input mutation: '+str(changed))
    print(json.dumps(dict(sanity_passed=sanity['passed'],sanity_best_input_error=sanity['best_mean_input_error_px'],
        max_roundtrip_px=transforms['maximum_roundtrip_native_px'],max_oracle_input_px=transforms['maximum_oracle_input_px'],
        protected_unchanged=len(before)),indent=2))


if __name__=='__main__':
    main()
