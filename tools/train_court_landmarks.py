"""Train one isolated landmark experiment, select on validation, then test once.

No pipeline integration, calibration fitting, pretrained downloads or split edits.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import argparse
import csv
import json
import platform
import random
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from courtvision.landmark_annotations import (digest_file,project_path,read_image,read_json,write_json,write_png)
from courtvision.landmark_cnn import (IDS,LandmarkDataset,LandmarkPredictor,LandmarkUNet,
    decode_predictions,masked_losses)
from courtvision.video_paths import resolve_video_path
from tools.validate_court_landmarks import check_split_leakage


def csv_rows(path, rows):
    if not rows:
        return
    with path.open('w',newline='',encoding='utf-8') as handle:
        writer = csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row.items()} for row in rows)


def seed_everything(seed, threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def confusion(rows, field):
    counts = {key:0 for key in ('tp','tn','fp','fn')}
    for row in rows:
        if not row['visibility_mask']:
            continue
        expected, predicted = row['gt_visible'], row[field]
        counts['tp' if expected and predicted else 'fn' if expected else 'fp' if predicted else 'tn'] += 1
    tp,tn,fp,fn = (counts[k] for k in ('tp','tn','fp','fn'))
    ratio = lambda a,b: a/b if b else None
    return dict(**counts,known=tp+tn+fp+fn,accuracy=ratio(tp+tn,tp+tn+fp+fn),
        precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),specificity=ratio(tn,tn+fp),f1=ratio(2*tp,2*tp+fp+fn))


def prediction_rows(dataset, predictions, threshold):
    rows = []
    for record,sample,predicted in zip(dataset.records,dataset.samples,predictions):
        diagonal = float(np.hypot(record['width'],record['height']))
        for k,name in enumerate(IDS):
            point = predicted[name]
            measured = bool(sample['coordinate_mask'][k])
            actual = sample['xy'][k].tolist() if measured else None
            error = float(np.linalg.norm(np.asarray(point['candidate_xy'])-actual)) if measured else None
            rows.append(dict(image_id=record['image_id'],landmark=name,source_kind=record['source_kind'],
                width=record['width'],height=record['height'],gt_xy=actual,
                coordinate_mask=measured,visibility_mask=bool(sample['visibility_mask'][k]),
                gt_visible=bool(sample['visibility_target'][k]),predicted_xy=point['candidate_xy'],
                predicted_visible=point['visible'],head_visible=point['visibility_probability']>=threshold,
                visibility_probability=point['visibility_probability'],in_image=point['in_image'],
                heatmap_peak_probability=point.get('heatmap_peak_probability'),
                heatmap_normalized_entropy=point.get('heatmap_normalized_entropy'),
                error_px=error,error_diagonal=error/diagonal if measured else None,
                pck_005=(error/diagonal<=.05) if measured else None,
                pck_010=(error/diagonal<=.10) if measured else None))
    return rows


def aggregate_metrics(rows):
    def coordinates(subset):
        measured = [r for r in subset if r['coordinate_mask']]
        if not measured:
            return dict(points=0,mean_error_px=None,median_error_px=None,nme_diagonal=None,pck_005=None,pck_010=None)
        return dict(points=len(measured),mean_error_px=float(np.mean([r['error_px'] for r in measured])),
            median_error_px=float(np.median([r['error_px'] for r in measured])),
            nme_diagonal=float(np.mean([r['error_diagonal'] for r in measured])),
            pck_005=float(np.mean([r['pck_005'] for r in measured])),
            pck_010=float(np.mean([r['pck_010'] for r in measured])),
            visible_and_pck_005=float(np.mean([r['pck_005'] and r['predicted_visible'] for r in measured])))
    return dict(coordinates=coordinates(rows),per_landmark={name:coordinates([r for r in rows if r['landmark']==name]) for name in IDS},
        visibility_head=confusion(rows,'head_visible'),returned_visibility=confusion(rows,'predicted_visible'),
        image_count=len({r['image_id'] for r in rows}),
        coordinate_image_count=len({r['image_id'] for r in rows if r['coordinate_mask']}),
        normalized_metric='Euclidean native-pixel error / original image diagonal. PCK uses fixed 0.05 and 0.10 thresholds.',
        evaluation_mask='All GT-visible locations count, even if the model predicts hidden or padding; no confidence filtering.')


def move_batch(batch, device):
    return {k:v.to(device) if torch.is_tensor(v) else v for k,v in batch.items()}


@torch.inference_mode()
def evaluate(model, dataset, device, config, negative_weight):
    model.eval()
    predictions = []
    heat_sum = vis_sum = coordinate_count = visibility_weight = 0.
    for batch in DataLoader(dataset,batch_size=config['batch_size'],shuffle=False,num_workers=0):
        indexes = batch['index'].tolist()
        moved = move_batch(batch,device)
        logits, visibility = model(moved['image'])
        heat_loss,vis_loss = masked_losses(logits,visibility,moved,negative_weight)
        nc = float(moved['coordinate_mask'].sum())
        nv = float((torch.where(moved['visibility_target']>0,1.,negative_weight)*moved['visibility_mask']).sum())
        heat_sum += float(heat_loss)*nc
        vis_sum += float(vis_loss)*nv
        coordinate_count += nc
        visibility_weight += nv
        predictions.extend(decode_predictions(logits,visibility,
            [dataset.samples[i]['transform'] for i in indexes],config['visibility_threshold']))
    rows = prediction_rows(dataset,predictions,config['visibility_threshold'])
    metrics = aggregate_metrics(rows)
    metrics['heatmap_loss'] = heat_sum/max(coordinate_count,1)
    metrics['visibility_loss'] = vis_sum/max(visibility_weight,1)
    return metrics,predictions,rows


def mean_position_prior(train):
    """A no-image baseline fitted exclusively on training annotations."""
    positions, visibility = {}, {}
    for k,name in enumerate(IDS):
        observed = [s['xy'][k]/[r['width'],r['height']] for r,s in zip(train.records,train.samples) if s['coordinate_mask'][k]]
        known = [s['visibility_target'][k] for s in train.samples if s['visibility_mask'][k]]
        if not observed:
            raise ValueError('Training set has no coordinates for '+name)
        positions[name] = np.mean(observed,axis=0).tolist()
        visibility[name] = float(np.mean(known)) if known else .5
    return dict(xy_normalized=positions,visibility_probability=visibility)


def prior_predictions(prior, dataset, threshold):
    predictions = []
    for row in dataset.records:
        points = {}
        for name in IDS:
            xy = (np.asarray(prior['xy_normalized'][name])*[row['width'],row['height']]).tolist()
            probability = prior['visibility_probability'][name]
            points[name] = dict(candidate_xy=xy,xy=xy,visible=probability>=threshold,in_image=True,visibility_probability=probability)
        predictions.append(points)
    return predictions


def draw_prediction(image, points, document=None, title=''):
    """Write only to a copy, at original resolution; GT circles vs predicted crosses."""
    out = image.copy()
    height,width = out.shape[:2]
    scale = max(.5,width/1300)
    thick = max(1,round(scale*2))
    font = cv2.FONT_HERSHEY_SIMPLEX
    ground_truth = {p['id']:p for p in document['landmarks']} if document else {}
    for name in IDS:
        p = points[name]
        xy = np.rint(p['candidate_xy']).astype(int)
        gt = ground_truth.get(name)
        if gt and gt['state']=='visible':
            actual = tuple(np.rint(gt['xy']).astype(int))
            if p['in_image']:
                cv2.line(out,actual,tuple(xy),(150,150,150),thick,cv2.LINE_AA)
            cv2.circle(out,actual,max(4,round(6*scale)),(40,230,50),thick,cv2.LINE_AA)
            cv2.putText(out,name+' GT',(actual[0]+6,actual[1]-6),font,.55*scale,(40,230,50),thick,cv2.LINE_AA)
        if p['in_image']:
            color = (220,40,230) if p['visible'] else (0,165,255)
            cv2.drawMarker(out,tuple(xy),color,cv2.MARKER_TILTED_CROSS,max(8,round(12*scale)),thick)
            label = f"{name} pred {p['visibility_probability']:.2f}"
            tx = max(0,min(int(xy[0])+7,width-round(145*scale)))
            ty = max(round(18*scale),min(int(xy[1])+round(18*scale),height-3))
            cv2.putText(out,label,(tx,ty),font,.5*scale,(0,0,0),thick+2,cv2.LINE_AA)
            cv2.putText(out,label,(tx,ty),font,.5*scale,color,thick,cv2.LINE_AA)
    header = 'GT green circles | pred magenta X | orange X = hidden candidate' if document else 'UNLABELED: predictions only; accuracy unknown'
    states = 'GT: '+' '.join(f"{n}={ground_truth[n]['state']}" for n in IDS) if document else 'Qualitative inference; not independent validation'
    for i,line in enumerate([title,header,states]):
        y = round((20+i*24)*scale)
        cv2.putText(out,line,(8,y),font,.5*scale,(0,0,0),thick+3,cv2.LINE_AA)
        cv2.putText(out,line,(8,y),font,.5*scale,(255,255,255),thick,cv2.LINE_AA)
    return out


def save_evaluation(output, name, dataset, metrics, predictions, rows, prior):
    folder = output/'predictions'/name
    folder.mkdir(parents=True)
    write_json(output/f'{name}_metrics.json',metrics)
    write_json(output/f'{name}_predictions.json',dict(records=[dict(image_id=r['image_id'],landmarks=p) for r,p in zip(dataset.records,predictions)]))
    csv_rows(output/f'{name}_per_landmark.csv',rows)
    baseline = aggregate_metrics(prediction_rows(dataset,prior_predictions(prior,dataset,.5),.5))
    write_json(output/f'{name}_baseline.json',baseline)
    for record,points in zip(dataset.records,predictions):
        doc = read_json(project_path(record['label_path']))
        im = read_image(project_path(record['image_path']))
        write_png(folder/f"{record['image_id']}.png",draw_prediction(im,points,doc,title=name+' | '+record['image_id']))


def unlabeled_demos(output, predictor, records):
    """Extract new frames only after checkpoint selection/test, never training inputs."""
    requested = [('IMG_3110.MOV',9000),('IMG_3111.MOV',900),('video_test_5.mp4',300)]
    known_pixels = {r['pixel_sha256'] for r in records}
    folder = output/'unlabeled'
    folder.mkdir()
    reports = []
    import hashlib
    for name,frame in requested:
        try:
            path = resolve_video_path(name)
            cap = cv2.VideoCapture(str(path))
            try:
                total,fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),float(cap.get(cv2.CAP_PROP_FPS))
                if frame>=total:
                    raise ValueError(f'Requested frame {frame}, video has {total}.')
                cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
                ok,im = cap.read()
                if not ok:
                    raise ValueError('Could not decode requested video frame.')
            finally:
                cap.release()
            pixels = hashlib.sha256(im.tobytes()+str(im.shape).encode()).hexdigest()
            if pixels in known_pixels:
                raise ValueError('Demo duplicates a labeled release image; not called unlabeled.')
            key = f'{path.stem}_frame_{frame}'
            write_png(folder/f'{key}_original.png',im)
            points = predictor(im)
            write_png(folder/f'{key}_predicted.png',draw_prediction(im,points,title=key))
            reports.append(dict(video=path.relative_to(project_path('.')).as_posix(),frame_index=frame,
                fps=fps,total_frames=total,resolution=[im.shape[1],im.shape[0]],pixel_sha256=pixels,
                landmarks=points,ground_truth=None,independent_new_court=False,
                note='New unlabeled frame from an existing source video/court. Qualitative only; no accuracy claim.'))
        except (ValueError,OSError) as exc:
            reports.append(dict(video=name,frame_index=frame,error=str(exc)))
    write_json(output/'unlabeled_predictions.json',reports)


def plot_history(output, history, best_epoch):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    epochs = [r['epoch'] for r in history]
    fig,axes = plt.subplots(1,3,figsize=(13,3.6))
    axes[0].plot(epochs,[r['train_heatmap_loss'] for r in history],label='Train (augmented)')
    axes[0].plot(epochs,[r['validation_heatmap_loss'] for r in history],label='Validation')
    axes[0].set_title('Masked heatmap cross-entropy')
    axes[0].legend()
    axes[1].plot(epochs,[r['validation_nme_diagonal']*100 for r in history])
    axes[1].set_title('Validation error (% native diagonal)')
    axes[2].plot(epochs,[r['train_visibility_loss'] for r in history],label='Train')
    axes[2].plot(epochs,[r['validation_visibility_loss'] for r in history],label='Validation')
    axes[2].set_title('Masked weighted visibility BCE')
    for ax in axes:
        ax.axvline(best_epoch,color='gray',linestyle='--',alpha=.6)
        ax.set_xlabel('Epoch')
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output/'training_curves.png',dpi=160)
    plt.close(fig)


def protected_inputs(dataset, root):
    paths = list(p for p in dataset.rglob('*') if p.is_file())
    paths += [p for p in (root/'data/court_landmarks').rglob('*') if p.is_file()]
    paths += list((root/'courtvision').glob('*.py'))
    paths += [root/'notebooks/integration/11_Video_to_2D_Shot_Chart_Prototype.ipynb']
    paths += list((root/'models').rglob('*.pt'))
    return {p.relative_to(root).as_posix():digest_file(p) for p in paths}


def run(config, dataset, output, *, evaluate_test=True, export_unlabeled=True):
    root = project_path('.')
    if output.exists() or not output.is_relative_to(root/'outputs'):
        raise ValueError('Choose a new output directory under outputs/; existing runs are never overwritten.')
    if config['input_size']%16 or config['input_size']<64:
        raise ValueError('input_size must be a multiple of 16 and at least 64.')
    seed_everything(config['seed'],config['cpu_threads'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    partitions = {name:read_json(dataset/'splits'/f'{name}.json')['records'] for name in ('train','validation','test')}
    all_records = read_json(dataset/'training_index.json')['records']
    for name,records in partitions.items():
        if records != [r for r in all_records if r['split']==name]:
            raise ValueError('Split manifest differs from validated release index.')
    check_split_leakage(all_records)
    if len({r['image_id'] for r in all_records}) != len(all_records):
        raise ValueError('Duplicate images in release index.')
    schema = read_json(dataset/'landmark_schema.json')
    fingerprints = {f'splits/{n}.json':digest_file(dataset/'splits'/f'{n}.json') for n in partitions}
    fingerprints['training_index.json'] = digest_file(dataset/'training_index.json')
    before = protected_inputs(dataset,root)
    output.mkdir(parents=True)
    (output/'source').mkdir()
    for filename in ('courtvision/landmark_cnn.py','tools/train_court_landmarks.py'):
        shutil.copyfile(root/filename,output/'source'/Path(filename).name)
    if config.get('augmentation'):
        shutil.copyfile(root/'courtvision/landmark_augmentation.py',output/'source/landmark_augmentation.py')
    write_json(output/'input_hashes.json',before)
    write_json(output/'config.json',config)
    environment = dict(python=sys.version,platform=platform.platform(),torch=str(torch.__version__),
        numpy=np.__version__,opencv=cv2.__version__,cuda_available=torch.cuda.is_available(),
        torch_cuda_version=torch.version.cuda,device=str(device),cpu_threads=torch.get_num_threads(),seed=config['seed'],
        deterministic_algorithms=True,initialization='random; no pretrained weights',manifest_sha256=fingerprints)
    if device.type=='cuda':
        environment['gpu'] = torch.cuda.get_device_name(0)
    else:
        try:
            gpu = subprocess.run(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],capture_output=True,text=True,timeout=10)
            environment['hardware_gpu'] = gpu.stdout.strip()
        except (OSError,subprocess.TimeoutExpired):
            environment['hardware_gpu'] = None
    write_json(output/'environment.json',environment)
    if config.get('augmentation'):
        from courtvision.landmark_augmentation import AugmentedLandmarkDataset
        train = AugmentedLandmarkDataset(partitions['train'],config['input_size'],True,config['sigma'],
            geometry=config['augmentation'],seed=config['seed'])
    else:
        train = LandmarkDataset(partitions['train'],config['input_size'],True,config['sigma'])
    validation = LandmarkDataset(partitions['validation'],config['input_size'],False,config['sigma'])
    positives = sum(float((s['visibility_target']*s['visibility_mask']).sum()) for s in train.samples)
    negatives = sum(float(((1-s['visibility_target'])*s['visibility_mask']).sum()) for s in train.samples)
    negative_weight = min(config['max_negative_weight'],positives/max(negatives,1)) if negatives else 1.
    write_json(output/'training_supervision.json',dict(visible_points=positives,not_visible_points=negatives,
        negative_visibility_weight=negative_weight,visibility_threshold=config['visibility_threshold'],
        threshold_policy='Fixed before training; validation contains no negative visibility labels, so no calibration attempted.'))
    prior = mean_position_prior(train)
    write_json(output/'mean_position_prior.json',prior)
    model = LandmarkUNet(config['base_channels']).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    environment['parameters'] = parameters
    write_json(output/'environment.json',environment)
    optimizer = torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.5,patience=5)
    generator = torch.Generator().manual_seed(config['seed'])
    loader = DataLoader(train,batch_size=config['batch_size'],shuffle=True,generator=generator,num_workers=0)
    print(f'Device {device}; {parameters:,} parameters; train={len(train)}, validation={len(validation)}. Test evaluation deferred.',flush=True)
    best, best_epoch, stale = float('inf'),0,0
    history = []
    started = time.perf_counter()
    for epoch in range(1,config['epochs']+1):
        epoch_started = time.perf_counter()
        model.train()
        heat_sum = vis_sum = nc_sum = nv_sum = 0.
        for batch in loader:
            batch = move_batch(batch,device)
            optimizer.zero_grad(set_to_none=True)
            logits,visibility = model(batch['image'])
            heat_loss,vis_loss = masked_losses(logits,visibility,batch,negative_weight)
            loss = heat_loss+config['visibility_loss_weight']*vis_loss
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss; stopping rather than saving an invalid model.')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            optimizer.step()
            nc = float(batch['coordinate_mask'].sum())
            nv = float((torch.where(batch['visibility_target']>0,1.,negative_weight)*batch['visibility_mask']).sum())
            heat_sum += float(heat_loss.detach())*nc
            vis_sum += float(vis_loss.detach())*nv
            nc_sum += nc
            nv_sum += nv
        val,_,_ = evaluate(model,validation,device,config,negative_weight)
        score = val['coordinates']['nme_diagonal']
        if score is None or not np.isfinite(score):
            raise RuntimeError('Validation has no finite coordinate metric for model selection.')
        scheduler.step(score)
        improved = score<best-config['min_delta']
        if improved:
            best,best_epoch,stale = score,epoch,0
            torch.save(dict(model_state={k:v.detach().cpu() for k,v in model.state_dict().items()},
                config=config,schema=schema,best_epoch=epoch,validation_nme_diagonal=score,
                manifest_sha256=fingerprints,initialization='random'),output/'best.pt')
        else:
            stale += 1
        history.append(dict(epoch=epoch,train_heatmap_loss=heat_sum/max(nc_sum,1),
            train_visibility_loss=vis_sum/max(nv_sum,1),validation_heatmap_loss=val['heatmap_loss'],
            validation_visibility_loss=val['visibility_loss'],validation_nme_diagonal=score,
            validation_mean_error_px=val['coordinates']['mean_error_px'],validation_pck_005=val['coordinates']['pck_005'],
            learning_rate=optimizer.param_groups[0]['lr'],seconds=time.perf_counter()-epoch_started,best=improved))
        csv_rows(output/'history.csv',history)
        write_json(output/'history.json',history)
        print(f"Epoch {epoch:02d}/{config['epochs']}: heatmap={history[-1]['train_heatmap_loss']:.4f} "
            f"val NME={score:.4f}, PCK@.05={val['coordinates']['pck_005']:.3f}; "
            f"{history[-1]['seconds']:.1f}s{' BEST' if improved else ''}",flush=True)
        if stale>=config['patience']:
            print(f'Early stopping after {stale} epochs without validation improvement.',flush=True)
            break
    torch.save(dict(model_state={k:v.detach().cpu() for k,v in model.state_dict().items()},config=config,schema=schema,
        epoch=history[-1]['epoch'],optimizer_state=optimizer.state_dict()),output/'last.pt')
    selection = dict(best_epoch=best_epoch,validation_nme_diagonal=best,epochs_completed=len(history),
        criterion='Lowest validation mean error / native image diagonal, with min_delta; fixed before test.',
        selected_at_utc=datetime.now(timezone.utc).isoformat(),checkpoint_sha256=digest_file(output/'best.pt'),
        training_seconds=time.perf_counter()-started,test_used_for_selection=False,manifest_sha256=fingerprints)
    write_json(output/'selection.json',selection)
    # Multi-seed callers defer test until selection across all validation runs.
    if hasattr(train,'augmentation_stats'):
        write_json(output/'augmentation_stats.json',train.augmentation_stats)
    predictor = LandmarkPredictor(output/'best.pt',str(device))
    train.augment = False
    evaluations = [('train',train),('validation',validation)]
    if evaluate_test:
        evaluations.append(('test',LandmarkDataset(partitions['test'],config['input_size'],False,config['sigma'])))
    for name,data in evaluations:
        metrics,predictions,rows = evaluate(predictor.model,data,device,config,negative_weight)
        save_evaluation(output,name,data,metrics,predictions,rows,prior)
        print(f"Selected checkpoint {name}: mean error={metrics['coordinates']['mean_error_px']:.2f}px, "
            f"NME={metrics['coordinates']['nme_diagonal']:.4f}, PCK@.05={metrics['coordinates']['pck_005']:.3f}",flush=True)
    if evaluate_test:
        write_json(output/'test_evaluation_protocol.json',dict(selection_sha256=digest_file(output/'selection.json'),
            checkpoint_sha256=digest_file(output/'best.pt'),evaluated_at_utc=datetime.now(timezone.utc).isoformat(),
            test_manifest_sha256=fingerprints['splits/test.json'],test_evaluations_for_model_selection=0,
            note='Test predictions produced once after validation selection. No tuning/retraining based on test.'))
    else:
        write_json(output/'deferred_test.json',dict(test_inference_performed=False,
            reason='Validation-only candidate; caller must freeze cross-run selection before test inference.'))
    plot_history(output,history,best_epoch)
    if export_unlabeled:
        unlabeled_demos(output,predictor,all_records)
    changed = [name for name,sha in before.items() if not (root/name).is_file() or digest_file(root/name)!=sha]
    write_json(output/'preservation.json',dict(checked=len(before),changed=changed))
    if changed:
        raise RuntimeError('Protected inputs changed: '+str(changed))
    print('Experiment complete. Checkpoint:',output/'best.pt',flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/court_landmark_cnn_first.json')
    parser.add_argument('--dataset',default='data/court_landmark_training/first_experiment_20261102')
    parser.add_argument('--output',default=None)
    args = parser.parse_args()
    output = args.output or f"outputs/court_landmark_cnn/{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    run(read_json(project_path(args.config)),project_path(args.dataset),project_path(output))


if __name__=='__main__':
    main()
