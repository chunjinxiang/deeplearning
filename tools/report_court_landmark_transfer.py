"""Render saved transfer-learning results, without inference or model selection."""
from pathlib import Path
from collections import defaultdict
import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from courtvision.landmark_annotations import project_path,read_json,write_json,digest_file
from tools.train_court_landmarks import csv_rows
from tools.report_court_landmark_experiment import contact_sheet


def report(output, dataset):
    root=project_path('.')
    selection=read_json(output/'selection.json')
    paired=read_json(output/'paired_results.json')
    decision=read_json(output/'fine_tuning_decision.json')
    environment=read_json(output/'environment.json')
    protocol=read_json(output/'protocol.json')
    selected={name:root/selection[name]['run'] for name in ('transfer','control')}
    metrics={name:read_json(path/'validation_metrics.json') for name,path in selected.items()}
    baseline=read_json(selected['transfer']/'validation_baseline.json')
    rel=lambda p:Path(os.path.relpath(p,output)).as_posix()
    summary={}
    for kind in ('resnet18','unet'):
        rows=[r for r in paired if r['kind']==kind]
        summary[kind]=dict(seeds=len(rows),mean_validation_nme=float(np.mean([r['validation_nme'] for r in rows])),
            std_validation_nme=float(np.std([r['validation_nme'] for r in rows],ddof=1)),
            mean_validation_pck=float(np.mean([r['validation_pck_005'] for r in rows])),
            std_validation_pck=float(np.std([r['validation_pck_005'] for r in rows],ddof=1)))
    write_json(output/'comparison_summary.json',dict(paired=summary,selected_metrics=metrics,mean_position_baseline=baseline))

    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for kind,color in (('resnet18','#2563eb'),('unet','#ea580c')):
        rows=[r for r in paired if r['kind']==kind]
        x=np.arange(len(rows))
        axes[0].plot(x,[r['validation_nme']*100 for r in rows],'o-',color=color,label=kind)
        axes[1].plot(x,[r['validation_pck_005']*100 for r in rows],'o-',color=color,label=kind)
    for ax,title in zip(axes,('Validation NME (% image diagonal)','Validation PCK@5% (%)')):
        ax.set_title(title);ax.set_xticks(x,[str(s) for s in protocol['config']['seeds']]);ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(output/'paired_seed_comparison.png',dpi=160);plt.close(fig)
    curves=list(paired)
    if (output/'fine_tuned/selection.json').exists():
        curves.append(read_json(output/'fine_tuned/selection.json'))
    for row in curves:
        path=root/row['run'];history=read_json(path/'history.json');epochs=[r['epoch'] for r in history]
        fig,axes=plt.subplots(1,3,figsize=(12,3.8))
        axes[0].plot(epochs,[r['train_heatmap_loss'] for r in history],label='Train (no augmentation)')
        axes[0].plot(epochs,[r['validation_heatmap_loss'] for r in history],label='Validation')
        axes[0].set_title('Masked heatmap loss');axes[0].legend(fontsize=8)
        axes[1].plot(epochs,[100*r['validation_nme_diagonal'] for r in history]);axes[1].set_title('Validation NME (%)')
        axes[2].plot(epochs,[100*r['validation_pck_005'] for r in history]);axes[2].set_title('Validation PCK@5% (%)')
        for ax in axes:
            ax.axvline(row['best_epoch'],color='gray',linestyle='--');ax.set_xlabel('Epoch');ax.grid(alpha=.2)
        fig.suptitle(f"{row['kind']} / {row['stage']} / seed {row['seed']}")
        fig.tight_layout();fig.savefig(path/'training_curves.png',dpi=150);plt.close(fig)

    points=[]
    for landmark in 'ABCD':
        entry=dict(landmark=landmark)
        for name in selected:
            m=metrics[name]['per_landmark'][landmark]
            entry.update({f'{name}_mean_px':m['mean_error_px'],f'{name}_nme':m['nme_diagonal'],f'{name}_pck_005':m['pck_005']})
        points.append(entry)
    csv_rows(output/'per_landmark_validation_comparison.csv',points)
    records=read_json(dataset/'splits/validation.json')['records']
    assert protocol['manifest_sha256']['splits/validation.json'] == digest_file(dataset/'splits/validation.json')
    items=[];failures=[]
    for record in records:
        doc=read_json(root/record['label_path'])
        source=doc['image']['source'];name=f"candidate_{source['candidate_id']:03d}" if 'candidate_id' in source else record['image_id']
        for model,path in selected.items():
            with (path/'validation_per_landmark.csv').open(encoding='utf-8') as f:
                rows=[r for r in csv.DictReader(f) if r['image_id']==record['image_id']]
            mean=float(np.mean([float(r['error_px']) for r in rows if r['error_px']]))
            correct=sum(r['pck_005']=='True' for r in rows)
            failures.append(dict(image_id=record['image_id'],source=name,model=model,mean_error_px=mean,pck_005=correct/4))
            items.append((path/'predictions/validation'/f"{record['image_id']}.png",
                          [f'{model}: {name}',f'Mean {mean:.1f}px | PCK@5% {correct}/4','GT green circles | predictions magenta/orange X']))
    contact_sheet(items,output/'validation_comparison.png',columns=2)
    csv_rows(output/'validation_per_image_comparison.csv',failures)
    padding={}
    for model,path in selected.items():
        with (path/'train_per_landmark.csv').open(encoding='utf-8') as f:
            rows=list(csv.DictReader(f))
        observed=[r for r in rows if r['coordinate_mask']=='True']
        padding[model]=dict(gt_visible_points=len(observed),predicted_outside_image=sum(r['in_image']=='False' for r in observed))
    write_json(output/'padding_diagnostics.json',padding)

    model_info={name:read_json(path/'model_info.json') for name,path in selected.items()}
    frozen_info=read_json(root/next(r['run'] for r in paired if r['kind']=='resnet18')/'model_info.json')
    verification_note='No post-run verification file is recorded yet.'
    if (output/'final_verification.json').exists():
        checks=read_json(output/'final_verification.json')
        delta=max(checks['selected_inference_matches_saved_predictions_max_pixel_delta'].values())
        verification_note=(f"Final checks cover identical spatial preprocessing/targets on {checks['images_checked']} train/validation records. "
                           f"Checkpoint inference reproduces saved predictions within {delta:.8f} native pixels. "
                           f"{checks['protected_files_unchanged']:,} protected files remain unchanged. "
                           'See [final checks](final_verification.json) for the backbone/BatchNorm and release-hash checks.')
    test_note='No focused-test summary is recorded in this run directory.'
    if (output/'tests_summary.json').exists():
        test_note=f"{read_json(output/'tests_summary.json')['total_passed']} focused tests passed; see [test summary](tests_summary.json)."
    visual_note=('[Visual review](visual_review.md) records the court-feature and identity errors observed in these overlays.'
                 if (output/'visual_review.md').exists() else 'Visual review is pending; inspect the saved overlays before drawing a conclusion.')
    lines=['# CourtVision: pretrained ResNet18 landmark experiment','',
        'This is a limited pixel-keypoint experiment. No integration, homography fitting or test-set inference occurred.','',
        '## Main comparison','',
        '| Three paired seeds | Frozen ImageNet ResNet18 | Random U-Net control |',
        '|---|---:|---:|',
        f"| Mean validation NME | {summary['resnet18']['mean_validation_nme']:.5f} | {summary['unet']['mean_validation_nme']:.5f} |",
        f"| Sample SD of validation NME | {summary['resnet18']['std_validation_nme']:.5f} | {summary['unet']['std_validation_nme']:.5f} |",
        f"| Mean validation PCK@5% | {summary['resnet18']['mean_validation_pck']:.2%} | {summary['unet']['mean_validation_pck']:.2%} |",
        f"| Sample SD of PCK@5% | {summary['resnet18']['std_validation_pck']:.2%} | {summary['unet']['std_validation_pck']:.2%} |",'',
        f"Frozen transfer had lower validation NME in **{decision['paired_wins']}/3 paired seeds**. "
        f"Mean NME improvement was **{decision['mean_validation_nme_improvement']:.5f}** (positive favors transfer). "
        'Three seeds measure initialization variance on the same five images; they do not create independent validation samples.','',
        '| Model/run | Seed | Selected epoch | Validation NME | Validation PCK@5% | Train PCK@5% |',
        '|---|---:|---:|---:|---:|---:|']
    for row in curves:
        lines.append(f"| {row['kind']} {row['stage']} | {row['seed']} | {row['best_epoch']} | {row['validation_nme']:.5f} | {row['validation_pck_005']:.2%} | {row['train_pck_005']:.2%} |")
    lines+=['','## Selected checkpoints','',
        '[ResNet18 weights](selected/resnet18_best.pt) and [matched U-Net weights](selected/unet_control_best.pt). '
        '[Selection record](selection.json), [paired results](paired_results.csv), [paired-seed graph](paired_seed_comparison.png).','',
        '| Selected model | Validation PCK@5% | NME | Mean error (native px) |',
        '|---|---:|---:|---:|']
    for name,m in metrics.items():
        c=m['coordinates'];lines.append(f"| {name} | {c['pck_005']:.2%} | {c['nme_diagonal']:.5f} | {c['mean_error_px']:.2f} |")
    b=baseline['coordinates'];lines.append(f"| Training-only mean-position baseline | {b['pck_005']:.2%} | {b['nme_diagonal']:.5f} | {b['mean_error_px']:.2f} |")
    lines+=['','| Landmark (5 visible targets each) | ResNet mean px | ResNet NME | ResNet PCK | U-Net mean px | U-Net NME | U-Net PCK |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for p in points:
        lines.append(f"| {p['landmark']} | {p['transfer_mean_px']:.2f} | {p['transfer_nme']:.5f} | {p['transfer_pck_005']:.0%} | {p['control_mean_px']:.2f} | {p['control_nme']:.5f} | {p['control_pck_005']:.0%} |")
    lines+=['',
        'PCK counts every GT-visible point whose Euclidean error is at most 5% of the original image diagonal. '
        'NME is mean Euclidean error divided by that diagonal. All five validation images are 640×640, so the PCK tolerance is about 45.25 px. '
        'There are only 20 measured points: one point changes pooled PCK by five percentage points. Hidden predictions are not dropped from coordinate scoring.','',
        '## Fine-tuning decision','',
        f"Fine-tuning executed: **{decision['executed']}**. Predeclared rule: {decision['rule']}. "
        'If triggered, only the lowest-NME frozen seed receives one 12-epoch maximum layer4 run. '
        'Decoder LR is 1e-4 and layer4 LR is 1e-5. Earlier layers and every BatchNorm running statistic remain fixed. '
        'The selected frozen checkpoint is retained as epoch zero, so an unhelpful fine-tune cannot replace it. '
        f"The final selected transfer stage is **{selection['transfer']['stage']}**, seed **{selection['transfer']['seed']}**, epoch **{selection['transfer']['best_epoch']}**. "
        'No test score affected this decision.','',
        '## Frozen dataset and matched protocol','',
        'The proposed labels, source fingerprints, review findings, masks and court aliases were revalidated before copying anything. '
        'The frozen release is `data/court_landmark_training/expanded75_20261108/`: **66 train / 5 validation / 4 test**. '
        'Image/label bytes are copied unchanged; paths are rebased to the snapshot, with source paths/hashes retained. '
        'The original 54/5/4 V1/V2 dataset and all original annotations remain unchanged. '
        'Twelve accepted new samples are included; near-duplicate images 07 and 14 remain deferred. '
        'All new recordings and IMG_3110/IMG_3111 stay in the same conservative training-court group.','',
        'Both models use identical 192×192 aspect-preserving letterboxing, pixel-center coordinate transforms, 96×96 Gaussian heatmaps '
        '(sigma 1.75), coordinate/visibility masks, seed-paired shuffling and ImageNet RGB mean/std normalization. '
        'The spatial preprocessing, heatmap generation, decoding and metrics reuse the validated code. '
        'Only normalization changes from V1/V2 RGB [-1,1], and it changes identically for the matched control. '
        'The classification preset center crop is deliberately not used: it would discard image/landmark content. '
        'No geometric or photometric augmentation is applied to either arm.','',
        'Both initial arms use AdamW (LR 1e-3, weight decay 1e-4), batch size 6, gradient clipping 5, '
        'maximum 60 epochs, early-stop patience 12/min_delta 1e-4, and ReduceLROnPlateau factor 0.5/patience 5. '
        'Masked heatmap cross-entropy and weighted visibility BCE are unchanged; visibility weight 0.25 and capped negative weight 10. '
        'Checkpoint selection minimizes validation NME, not training loss or visibility accuracy.','',
        f"Runtime: **{environment['device']}**, PyTorch {environment['torch']}, torchvision {environment['torchvision']}, "
        f"{environment['cpu_threads']} CPU threads, deterministic algorithms. CUDA available: {environment['cuda_available']}. "
        f"Summed training/model-selection time: **{sum(r['training_seconds'] for r in curves):.2f}s**, excluding dataset copying, feature caching, exports and checks. "
        'Frozen backbone features are cached in RAM; no data augmentation makes this equivalent to repeated frozen inference. '
        'Fine-tuning recomputes layer4 from cached unchanged layer3 features, never stale layer4 features.','',
        '## Pretrained weights and architecture','',
        '`ResNet18_Weights.IMAGENET1K_V1` loaded from the existing official cached artifact. '
        f"Full artifact SHA-256: `{protocol['weights_sha256']}`. The official filename prefix is checked, and initial tensors were checked against the artifact. "
        'There is no random fallback when pretrained weights are missing. '
        '[Official torchvision ResNet18 weights and normalization](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).','',
        'The 1000-class classifier and final pooling are removed. Feature maps at strides 2, 4, 8, 16 and 32 feed '
        'new 1×1 projections and a top-down 16-channel convolutional decoder. It outputs four 96×96 heatmaps. '
        'A separate new visibility head reads the deepest feature map. The original U-Net architecture remains unchanged.','',
        f"ResNet model has **{model_info['transfer']['total_parameters']:,}** parameters. "
        f"The frozen stage trains **{frozen_info['trainable_parameters']:,}** newly initialized decoder/visibility parameters; "
        f"all {frozen_info['total_parameters']-frozen_info['trainable_parameters']:,} backbone parameters stay fixed. "
        f"The U-Net control trains **{model_info['control']['trainable_parameters']:,}** random parameters. "
        'This comparison changes architecture/capacity as well as pretraining; it cannot isolate the causal effect of ImageNet weights alone. '
        'A same-architecture random-ResNet ablation would be a separate later experiment.','',
        '## Visibility, test set and limits','',
        'Visibility is **experimental and unvalidated**. Training contains 260 positive and only 3 negative targets (A/B/C one each; D zero). '
        'Validation contains no negatives. The uncertain D contributes to neither loss; the hidden B contributes only to visibility loss. '
        'Any high visibility accuracy on these all-positive validation images is not evidence of a useful visibility detector. '
        'The head threshold remains fixed at 0.5; no threshold tuning occurred.','',
        '**No test inference was run.** The four test entries were inspected only for dataset hashes/group membership; '
        'the runner never constructs a test inference dataset. These images had already been inspected in earlier experiments and include '
        'only two coordinate-labeled examples. They are unsuitable as a fresh final benchmark.','',
        'More recordings/angles of the same court do not establish cross-court generalization. '
        'The five validation photos cover very few court groups; repeated seed selection on them remains uncertain. '
        'Physical court dimensions are unverified, so no metric homography or calibration accuracy is claimed. '
        'Compare this experiment with its matched expanded-data U-Net control; V1/V2 differ in data, normalization and augmentation.','',
        '## Visual evidence and failure review','',
        '[Validation comparison](validation_comparison.png), [per-image errors](validation_per_image_comparison.csv), '
        '[per-landmark errors](per_landmark_validation_comparison.csv). Individual original-resolution overlays are under each selected run\'s `predictions/validation/` folder. '
        'Every run has `training_curves.png`, `history.csv`, metrics and its best checkpoint.','',
        f"On GT-visible training points, predictions fell outside the original image {padding['transfer']['predicted_outside_image']}/{padding['transfer']['gt_visible_points']} times for transfer "
        f"and {padding['control']['predicted_outside_image']}/{padding['control']['gt_visible_points']} for U-Net. "
        'All validation images are square and have no letterbox padding, so validation overlays alone cannot test padding-boundary failures. '
        +visual_note,'',
        '## Verification and presentation guide','',
        test_note,verification_note,'[Preservation check](preservation.json).','',
        '[Frozen Backbone vs Fine-tuning: student presentation explanation](../../../docs/court_landmark_transfer_learning.md).','',
        '## Reproduce and infer','',
        'Use new output/dataset directory names when repeating; existing runs are refused.', '',
        '```powershell',
        r'.\.venv\Scripts\python.exe -B tools\freeze_court_landmark_expansion.py --output data/court_landmark_training/expanded75_repeat',
        r'.\.venv\Scripts\python.exe -B tools\run_court_landmark_transfer.py --dataset data/court_landmark_training/expanded75_repeat --output outputs/court_landmark_cnn/transfer_repeat',
        r'.\.venv\Scripts\python.exe -B tools\report_court_landmark_transfer.py --dataset data/court_landmark_training/expanded75_repeat --run outputs/court_landmark_cnn/transfer_repeat',
        '```','',
        '```python',
        'from courtvision.landmark_transfer import TransferPredictor',
        'predict = TransferPredictor("outputs/court_landmark_cnn/resnet18_transfer_20261108/selected/resnet18_best.pt")',
        'points = predict("path/to/image.png")',
        '# candidate_xy is in native pixels. Visibility and score fields are uncalibrated.',
        '```','',
        'Source snapshots, configuration, environment, protocol, artifact hashes and preservation checks are saved beside this report. '
        'The integration notebook, homography, player association and teammate scoring/model code were not changed. No commit/push occurred.','']
    (output/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print('Report and visual comparisons:',output/'REPORT.md')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',default='outputs/court_landmark_cnn/resnet18_transfer_20261108')
    parser.add_argument('--dataset',default='data/court_landmark_training/expanded75_20261108')
    args=parser.parse_args()
    report(project_path(args.run),project_path(args.dataset))
