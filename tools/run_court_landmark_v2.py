"""Run a fixed conservative augmentation experiment with validation-only selection.

Three V2 seeds plus two new matched V1 controls (the original V1 seed is reused).
Only the validation-selected V2 winner is evaluated on test. No sweep or tuning.
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import json
import shutil
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from courtvision.landmark_annotations import digest_file,project_path,read_image,read_json,write_json,write_png
from courtvision.landmark_cnn import IDS,LandmarkDataset,LandmarkPredictor
from courtvision.landmark_augmentation import geometric_sample,validate_geometry
from tools.train_court_landmarks import run,evaluate,save_evaluation,draw_prediction,csv_rows,seed_everything
from tools.report_court_landmark_experiment import contact_sheet
from tools.validate_court_landmarks import check_split_leakage

SEEDS = (20261102,20261103,20261104)


def augmentation_preview(records, output, config):
    """A fixed TRAIN-only preview; these draws do not advance any run's RNG."""
    selected = [records[0],next(r for r in records if r['width']>640),
                next(r for r in records if r['source_kind']=='external')]
    dataset = LandmarkDataset(selected,config['input_size'],False,config['sigma'])
    items,checks = [],[]
    for i,(record,sample) in enumerate(zip(dataset.records,dataset.samples)):
        for j,(scale,dx,dy) in enumerate(((1.,0.,0.),(.9,-.05,.05),(1.1,.05,-.05))):
            result = geometric_sample(sample,scale,dx,dy,config['sigma'])
            # Enlarge only the review display; point coordinates remain on the input canvas.
            canvas = cv2.resize(result['image'],(576,576),interpolation=cv2.INTER_NEAREST)
            for k,name in enumerate(IDS):
                if result['coordinate_mask'][k]:
                    xy = tuple(np.rint((result['xy_canvas'][k]+.5)*3-.5).astype(int))
                    cv2.circle(canvas,xy,5,(40,255,40),2)
                    cv2.putText(canvas,name,(xy[0]+7,xy[1]-7),cv2.FONT_HERSHEY_SIMPLEX,.6,(40,255,40),2)
            path = output/f'augmentation_{i}_{j}.png'
            write_png(path,canvas)
            items.append((path,[record['image_id'],f'scale={scale} dx={dx} dy={dy}',
                               f"Crop masks: {result['cropped'].tolist()} | no synthetic negatives"]))
            checks.append(dict(image_id=record['image_id'],scale=scale,dx=dx,dy=dy,
                xy_canvas=result['xy_canvas'].tolist(),coordinate_mask=result['coordinate_mask'].tolist(),
                visibility_mask=result['visibility_mask'].tolist(),cropped=result['cropped'].tolist()))
    contact_sheet(items,output/'augmentation_preview.png',columns=3)
    write_json(output/'augmentation_preview.json',checks)


def record_metrics(kind,seed,folder,root):
    selected = read_json(folder/'selection.json')
    val = read_json(folder/'validation_metrics.json')['coordinates']
    train = read_json(folder/'train_metrics.json')['coordinates']
    return dict(kind=kind,seed=seed,run=folder.relative_to(root).as_posix(),
        best_epoch=selected['best_epoch'],epochs_completed=selected['epochs_completed'],
        training_seconds=selected['training_seconds'],validation_nme=val['nme_diagonal'],
        validation_pck_005=val['pck_005'],validation_mean_px=val['mean_error_px'],
        train_nme=train['nme_diagonal'],train_pck_005=train['pck_005'])


def verify_preservation(output,root):
    before = read_json(output/'protected_inputs.json')
    changed = [n for n,sha in before.items() if not (root/n).is_file() or digest_file(root/n)!=sha]
    write_json(output/'preservation.json',dict(checked=len(before),changed=changed))
    if changed:
        raise RuntimeError('Protected input changed: '+str(changed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/court_landmark_cnn_v2.json')
    parser.add_argument('--dataset',default='data/court_landmark_training/first_experiment_20261102')
    parser.add_argument('--v1',default='outputs/court_landmark_cnn/first_20261102')
    parser.add_argument('--output',default='outputs/court_landmark_cnn/v2_20261103')
    args = parser.parse_args()
    root,data,v1,output = (project_path(p) for p in ('.',args.dataset,args.v1,args.output))
    if not output.is_relative_to(root/'outputs'):
        raise ValueError('Output must be under project outputs/.')
    if output.exists() and any(p.name not in ('protected_inputs.json','tests.log') for p in output.iterdir()):
        raise ValueError('Use a fresh output directory; completed/partial runs are never overwritten.')
    output.mkdir(parents=True,exist_ok=True)
    if not (output/'protected_inputs.json').exists():
        from tools.train_court_landmarks import protected_inputs
        protected = protected_inputs(data,root)
        protected.update({p.relative_to(root).as_posix():digest_file(p) for p in v1.rglob('*') if p.is_file()})
        write_json(output/'protected_inputs.json',protected)
    verify_preservation(output,root)
    config,base = read_json(project_path(args.config)),read_json(v1/'config.json')
    validate_geometry(config['augmentation'])
    if {k:v for k,v in config.items() if k!='augmentation'} != base:
        raise ValueError('V2 may change only augmentation; base hyperparameters must match V1.')
    if base['seed']!=SEEDS[0]:
        raise ValueError('The first paired control must be the original V1 seed.')
    records = read_json(data/'training_index.json')['records']
    partitions = {s:read_json(data/'splits'/f'{s}.json')['records'] for s in ('train','validation','test')}
    if [len(partitions[s]) for s in partitions] != [54,5,4]:
        raise ValueError('Expected the unchanged validated 54/5/4 release.')
    for s,rs in partitions.items():
        if rs != [r for r in records if r['split']==s]:
            raise ValueError('Manifest records disagree with release index.')
    fingerprints = {f'splits/{s}.json':digest_file(data/'splits'/f'{s}.json') for s in partitions}
    fingerprints['training_index.json'] = digest_file(data/'training_index.json')
    if fingerprints != read_json(v1/'selection.json')['manifest_sha256']:
        raise ValueError('Release differs from the exact V1 manifests.')
    check_split_leakage(records)
    source = output/'source'
    source.mkdir()
    for name in ('tools/run_court_landmark_v2.py','tools/train_court_landmarks.py',
                 'courtvision/landmark_augmentation.py','courtvision/landmark_cnn.py'):
        shutil.copyfile(root/name,source/Path(name).name)
    write_json(output/'config.json',config)
    write_json(output/'protocol.json',dict(created_at_utc=datetime.now(timezone.utc).isoformat(),
        seeds=list(SEEDS),config=config,manifest_sha256=fingerprints,
        new_factor='Translation +/-5% of native width/height, isotropic scale 0.9-1.1; V1 photometric unchanged.',
        selection='Minimum validation diagonal NME among V2 best checkpoints; ties use lower seed.',
        test_policy='Only the frozen V2 winner receives test inference, after cross-seed selection.',
        caveat='Test is held out from V2 selection, but was inspected in V1 diagnosis; not a pristine final benchmark.',
        paired_controls='Original V1 seed reused; two additional V1 seeds receive train/validation only.',
        visibility='Unvalidated; augmentation crops mask both losses and do not create negative labels.'))
    seed_everything(config['seed'],config['cpu_threads'])
    augmentation_preview(partitions['train'],output,config)
    metrics = [record_metrics('V1',SEEDS[0],v1,root)]
    for seed in SEEDS:
        if seed!=SEEDS[0]:
            print(f'V1 matched control seed {seed}; NO test inference',flush=True)
            folder = output/'controls'/str(seed)
            run(dict(base,seed=seed),data,folder,evaluate_test=False,export_unlabeled=False)
            metrics.append(record_metrics('V1',seed,folder,root))
        print(f'V2 candidate seed {seed}; NO test inference',flush=True)
        folder = output/'seeds'/str(seed)
        run(dict(config,seed=seed),data,folder,evaluate_test=False,export_unlabeled=False)
        metrics.append(record_metrics('V2',seed,folder,root))
        csv_rows(output/'seed_comparison.csv',metrics)
        write_json(output/'seed_comparison.json',metrics)
    winner = min((r for r in metrics if r['kind']=='V2'),key=lambda r:(r['validation_nme'],r['seed']))
    chosen = root/winner['run']
    # This record exists before any V2 test dataset is constructed or inferred.
    write_json(output/'selection.json',dict(**winner,selected_at_utc=datetime.now(timezone.utc).isoformat(),
        checkpoint_sha256=digest_file(chosen/'best.pt'),test_used_for_selection=False,
        criterion='Minimum validation NME, tie lower seed; frozen before test inference.',
        manifest_sha256=fingerprints))
    selected = output/'selected'
    shutil.copytree(chosen,selected)
    # Preserve the candidate-phase record without implying selected test is still deferred.
    (selected/'deferred_test.json').rename(selected/'candidate_deferred_test.json')
    predictor = LandmarkPredictor(selected/'best.pt')
    selected_config = read_json(selected/'config.json')
    test = LandmarkDataset(partitions['test'],selected_config['input_size'],False,selected_config['sigma'])
    negative_weight = read_json(selected/'training_supervision.json')['negative_visibility_weight']
    result,predictions,rows = evaluate(predictor.model,test,predictor.device,selected_config,negative_weight)
    save_evaluation(selected,'test',test,result,predictions,rows,read_json(selected/'mean_position_prior.json'))
    write_json(output/'test_evaluation_protocol.json',dict(evaluated_at_utc=datetime.now(timezone.utc).isoformat(),
        selection_sha256=digest_file(output/'selection.json'),checkpoint_sha256=digest_file(selected/'best.pt'),
        selected_seed=winner['seed'],test_used_for_selection=False,test_forward_evaluations=1,
        test_manifest_sha256=fingerprints['splits/test.json'],
        caveat='Previously inspected V1 test; reused for descriptive V2 comparison only.'))
    # Compare the same unlabeled frames, using original cached pixels, after selection.
    unlabeled = selected/'unlabeled'
    unlabeled.mkdir()
    demos = []
    for entry in read_json(v1/'unlabeled_predictions.json'):
        if 'error' in entry:
            continue
        key = f"{Path(entry['video']).stem}_frame_{entry['frame_index']}"
        original = v1/'unlabeled'/f'{key}_original.png'
        im = read_image(original)
        points = predictor(im)
        write_png(unlabeled/f'{key}_predicted.png',draw_prediction(im,points,title='V2 '+key))
        demos.append(dict(video=entry['video'],frame_index=entry['frame_index'],original_path=original.relative_to(root).as_posix(),
                          landmarks=points,ground_truth=None,independent_new_court=False))
    write_json(selected/'unlabeled_predictions.json',demos)
    verify_preservation(output,root)
    print(json.dumps(dict(selected=winner,test=result['coordinates']),indent=2),flush=True)


if __name__=='__main__':
    main()
