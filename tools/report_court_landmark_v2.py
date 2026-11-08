"""Compare completed V1/V2 artifacts without training, inference or reselection."""
from collections import defaultdict
from pathlib import Path
import argparse
import os
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from courtvision.landmark_annotations import project_path,read_json,write_json
from tools.diagnose_court_landmark_cnn import source_name,typed_rows
from tools.report_court_landmark_experiment import contact_sheet
from tools.train_court_landmarks import aggregate_metrics,csv_rows


def compare(output,v1,data):
    root = project_path('.')
    selected = output/'selected'
    selection = read_json(output/'selection.json')
    seeds = read_json(output/'seed_comparison.json')
    records = read_json(data/'training_index.json')['records']
    lookup = {r['image_id']:r for r in records}
    metrics = {version:{split:read_json(folder/f'{split}_metrics.json') for split in ('train','validation','test')}
               for version,folder in (('V1',v1),('V2',selected))}
    rows = {version:{split:typed_rows(folder/f'{split}_per_landmark.csv') for split in ('train','validation','test')}
            for version,folder in (('V1',v1),('V2',selected))}
    summaries = {}
    for version in ('V1','V2'):
        subset = sorted([r for r in seeds if r['kind']==version],key=lambda r:r['seed'])
        summaries[version] = {metric:dict(mean=float(np.mean([r[metric] for r in subset])),
             sample_std=float(np.std([r[metric] for r in subset],ddof=1)),
             minimum=min(r[metric] for r in subset),maximum=max(r[metric] for r in subset))
             for metric in ('validation_nme','validation_pck_005')}
    paired = []
    for seed in sorted({r['seed'] for r in seeds}):
        a = next(r for r in seeds if r['seed']==seed and r['kind']=='V1')
        b = next(r for r in seeds if r['seed']==seed and r['kind']=='V2')
        paired.append(dict(seed=seed,nme_delta_v2_minus_v1=b['validation_nme']-a['validation_nme'],
                           pck_delta_v2_minus_v1=b['validation_pck_005']-a['validation_pck_005']))
    write_json(output/'variance.json',dict(summary=summaries,paired=paired,
        warning='Only three seeds and five validation images; sample SD is descriptive, not a significance test.'))
    per_point,per_image,sources,boundaries = [],[],[],[]
    for version in ('V1','V2'):
        for split in ('train','validation','test'):
            for name,record in metrics[version][split]['per_landmark'].items():
                per_point.append(dict(version=version,split=split,landmark=name,**record))
            grouped = defaultdict(list)
            for row in rows[version][split]:
                grouped[row['image_id']].append(row)
            for image_id,rs in grouped.items():
                m = aggregate_metrics(rs)
                per_image.append(dict(version=version,split=split,image_id=image_id,source=source_name(lookup[image_id]),
                    **m['coordinates'],head_fp=m['visibility_head']['fp'],head_tn=m['visibility_head']['tn']))
            for source in sorted({r['source_kind'] for r in rows[version][split]}):
                rs = [r for r in rows[version][split] if r['source_kind']==source]
                sources.append(dict(version=version,split=split,source=source,**aggregate_metrics(rs)))
            visible = [r for r in rows[version][split] if r['coordinate_mask']]
            outside = sum(not r['in_image'] for r in visible)
            near_edge = sum(min(r['predicted_xy'][0]/r['width'],1-r['predicted_xy'][0]/r['width'],
                                 r['predicted_xy'][1]/r['height'],1-r['predicted_xy'][1]/r['height'])<=.03 for r in visible)
            bottom = sum(r['predicted_xy'][1]/r['height']>=.95 for r in visible)
            collisions = sum(np.linalg.norm(np.array(rs[1]['predicted_xy'])-rs[2]['predicted_xy'])<.02*np.hypot(rs[0]['width'],rs[0]['height'])
                             for rs in grouped.values())
            boundaries.append(dict(version=version,split=split,visible_points=len(visible),
                outside_native_image=outside,within_3_percent_of_any_edge_or_outside=near_edge,
                at_or_below_bottom_5_percent=bottom,bc_predicted_separation_under_2_percent_diagonal=int(collisions),
                note='Edge counts use GT-visible points; B/C separation includes all images and is descriptive, not a geometry acceptance rule.'))
    csv_rows(output/'per_keypoint_comparison.csv',per_point)
    csv_rows(output/'per_image_comparison.csv',per_image)
    write_json(output/'source_comparison.json',sources)
    write_json(output/'boundary_diagnostics.json',boundaries)
    for split in ('validation','test'):
        items = []
        for record in [r for r in records if r['split']==split]:
            for version,folder in (('V1',v1),('V2',selected)):
                entry = next(r for r in per_image if r['version']==version and r['image_id']==record['image_id'])
                detail = f"Mean error {entry['mean_error_px']:.1f}px; PCK@5% {entry['pck_005']:.0%}" if entry['points'] else 'Visibility only; no coordinate ground truth'
                items.append((folder/'predictions'/split/f"{record['image_id']}.png",
                    [version+' | '+source_name(record),detail,'GT green circles; predicted magenta/orange X']))
        contact_sheet(items,output/f'{split}_comparison.png')
    items = []
    for entry in read_json(selected/'unlabeled_predictions.json'):
        key = f"{Path(entry['video']).stem}_frame_{entry['frame_index']}"
        for version,folder in (('V1',v1),('V2',selected)):
            items.append((folder/'unlabeled'/f'{key}_predicted.png',[version+' | '+key,
                'Same original pixels; existing court; no ground truth','Qualitative only; no accuracy claim']))
    contact_sheet(items,output/'unlabeled_comparison.png')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,2,figsize=(10,4))
    for ax,metric,title in zip(axes,('validation_nme','validation_pck_005'),('Validation NME (lower better)','Validation PCK@5% (higher better)')):
        for version,color in (('V1','#777777'),('V2','#1976b9')):
            rs = sorted([r for r in seeds if r['kind']==version],key=lambda r:r['seed'])
            ax.plot([str(r['seed']) for r in rs],[r[metric] for r in rs],'o-',label=version,color=color)
        ax.set_title(title)
        ax.legend()
        ax.grid(alpha=.2)
    fig.suptitle('Matched seeds; each checkpoint selected by validation NME')
    fig.tight_layout()
    fig.savefig(output/'seed_comparison.png',dpi=160)
    plt.close(fig)
    fig,axes = plt.subplots(1,3,figsize=(14,4))
    for ax,seed in zip(axes,sorted({r['seed'] for r in seeds})):
        for version,color in (('V1','#777777'),('V2','#1976b9')):
            record = next(r for r in seeds if r['seed']==seed and r['kind']==version)
            history = read_json(root/record['run']/'history.json')
            ax.plot([r['epoch'] for r in history],[r['validation_nme_diagonal'] for r in history],label=version,color=color)
            ax.scatter([record['best_epoch']],[record['validation_nme']],color=color,marker='*',s=90)
        ax.set_title(str(seed))
        ax.set_xlabel('Epoch')
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Validation error / native image diagonal')
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(output/'validation_curves.png',dpi=160)
    plt.close(fig)
    rel = lambda path:Path(os.path.relpath(path,output)).as_posix()
    lines = ['# Court Landmark CNN Experiment V2', '',
        'A fixed augmentation configuration was tested with three seeds. Model, exact 54/5/4 release, loss design, '
        'validation/test preprocessing and selection rules match V1. Only training translation/scale augmentation was added. '
        'No model was integrated into CourtVision.', '',
        f"Selected seed **{selection['seed']}**, epoch **{selection['best_epoch']}**, by minimum validation NME. "
        '[Checkpoint](selected/best.pt), [selection record](selection.json), [protocol fixed before training](protocol.json).', '',
        '**Test caveat:** test remained excluded from every V2/control training and selection step. Only the selected V2 '
        'checkpoint received test evaluation. These same four images had already been inspected in V1 diagnosis, '
        'so they are not a pristine final benchmark. [Evaluation protocol](test_evaluation_protocol.json).', '',
        '## What changed', '',
        'Training-only translations are sampled uniformly within +/-5% of native width/height; isotropic scale is uniform '
        'in 0.9-1.1 about the image center. The equivalent affine transform is applied to the cached resized content. '
        'Original letterbox padding remains padding. A/B/C/D pixels follow the same transform and Gaussian targets are '
        'recomputed. No flips, rotations, shear or geometry distortions are enabled.', '',
        'The V1 photometric path is retained: contrast 0.85-1.15, brightness +/-12 on the 0-255 scale, '
        'and the already-existing 20% mild blur. Its RNG stream is separate from spatial draws. '
        'No capacity, optimizer, loss-weight, confidence-threshold or decoder changes were introduced.', '',
        'A visible point cropped outside the native viewport loses both coordinate and visibility supervision for that '
        'augmented sample. Its visibility target is not changed to zero. Genuine not-visible/unknown labels retain their '
        'original semantics; originals are never mutated. Validation/test use the original V1 dataset/preprocessing.', '',
        '[Augmentation preview](augmentation_preview.png); pixel alignment, crop gradients, unknown states, deterministic '
        'sequences, unchanged cache and exact V1 evaluation tensors are tested.', '',
        '## Validation and seed variance', '',
        '| Method | Seed | Best epoch / epochs run | Validation NME | PCK@5% | Train PCK@5% | Training seconds |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for row in sorted(seeds,key=lambda r:(r['seed'],r['kind'])):
        lines.append(f"| {row['kind']} | {row['seed']} | {row['best_epoch']} / {row['epochs_completed']} | "
            f"{row['validation_nme']:.5f} | {row['validation_pck_005']:.2%} | {row['train_pck_005']:.2%} | {row['training_seconds']:.2f} |")
    lines += ['', 'The original V1 run supplies seed 20261102; the other two V1 controls were newly trained with test evaluation '
        'disabled. Paired comparisons reduce the bias of comparing a three-seed V2 winner with only one V1 run. '
        'There is one V2 augmentation configuration, not a hyperparameter sweep.', '',
        '| Method, three validation-selected seeds | Mean NME +/- sample SD | Mean PCK@5% +/- sample SD |',
        '|---|---:|---:|']
    for version,s in summaries.items():
        lines.append(f"| {version} | {s['validation_nme']['mean']:.5f} +/- {s['validation_nme']['sample_std']:.5f} | "
                     f"{s['validation_pck_005']['mean']:.2%} +/- {s['validation_pck_005']['sample_std']:.2%} |")
    lines += ['',f"V2 has lower validation NME in **{sum(r['nme_delta_v2_minus_v1']<0 for r in paired)}/3** matched seeds. "
        'Three seeds and five images do not support a significance claim. [All metrics](seed_comparison.csv), '
        '[paired deltas](variance.json), [seed comparison plot](seed_comparison.png), [validation curves](validation_curves.png).', '',
        '## Original V1 versus selected V2', '',
        '| Method / partition | Points | Mean native px | NME | PCK@5% | PCK@10% |',
        '|---|---:|---:|---:|---:|---:|']
    for split in ('train','validation','test'):
        for version in ('V1','V2'):
            m = metrics[version][split]['coordinates']
            lines.append(f"| {version} {split} | {m['points']} | {m['mean_error_px']:.2f} | {m['nme_diagonal']:.5f} | {m['pck_005']:.2%} | {m['pck_010']:.2%} |")
    lines += ['', 'NME is Euclidean native-pixel error divided by the original-image diagonal. Raw candidates count even '
        'when predicted invisible/outside. Two test images provide only visibility; coordinate metrics use eight points '
        'on the other two. A higher PCK alone does not establish calibration quality.', '',
        '## Per-landmark errors', '',
        '| Partition / landmark | V1 mean px | V2 mean px | V1 NME | V2 NME | V1 PCK@5% | V2 PCK@5% |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for split in ('validation','test'):
        for name in ('A','B','C','D'):
            a,b = (metrics[v][split]['per_landmark'][name] for v in ('V1','V2'))
            lines.append(f"| {split} {name} | {a['mean_error_px']:.2f} | {b['mean_error_px']:.2f} | {a['nme_diagonal']:.5f} | {b['nme_diagonal']:.5f} | {a['pck_005']:.2%} | {b['pck_005']:.2%} |")
    lines += ['', '[Per-keypoint CSV](per_keypoint_comparison.csv), [per-image CSV](per_image_comparison.csv), '
        '[source-specific metrics](source_comparison.json). All 37 external images remain in training; '
        'external validation/test generalization cannot be measured.', '',
        '## Visibility and boundary behavior', '',
        '**Visibility remains unvalidated.** The release still has 214 visible and only two not-visible training targets; '
        'B/D have no genuine negatives and validation has none. Augmentation supplies no new visibility-negative labels.', '',
        '| Method | Test head TP / FP / TN / FN | Head accuracy | Specificity | Returned visibility accuracy |',
        '|---|---|---:|---:|---:|']
    for version in ('V1','V2'):
        head = metrics[version]['test']['visibility_head']
        lines.append(f"| {version} | {head['tp']} / {head['fp']} / {head['tn']} / {head['fn']} | "
            f"{head['accuracy']:.2%} | {head['specificity']:.2%} | {metrics[version]['test']['returned_visibility']['accuracy']:.2%} |")
    lines += ['', '| Method / partition | GT-visible predictions outside image | Near any edge or outside (3%) | At/below lower 5% |',
        '|---|---:|---:|---:|']
    for row in boundaries:
        if row['split']!='train':
            lines.append(f"| {row['version']} {row['split']} | {row['outside_native_image']} / {row['visible_points']} | "
                f"{row['within_3_percent_of_any_edge_or_outside']} | {row['at_or_below_bottom_5_percent']} |")
    lines += ['', 'These position counts are diagnostics, not acceptance thresholds. Correct features and point identities must '
        'also be judged visually. [Validation comparison](validation_comparison.png), [test comparison](test_comparison.png), '
        '[same unlabeled frames](unlabeled_comparison.png), [boundary diagnostics](boundary_diagnostics.json). '
        'Native-resolution overlays are under `selected/predictions/`.', '',
        '## Reproducibility and preservation', '',
        'The model remains the same 276,584-parameter U-Net with 192px input, 96px Gaussian heatmaps (sigma 1.75), '
        'masked spatial cross-entropy and weighted visibility BCE (weight 0.25; negative-weight cap 10). '
        'AdamW lr 0.001 / weight decay 0.0001, batch six, maximum 60 epochs, early-stopping patience 12 / min delta '
        '0.0001, and the original validation-NME learning-rate scheduler are unchanged.', '',
        '[Selected configuration](selected/config.json), [environment/device](selected/environment.json), '
        '[source snapshots](source/), [training graph](selected/training_curves.png), '
        '[augmentation exposure counts](selected/augmentation_stats.json), [preservation hashes](preservation.json), '
        '[automated test log](tests.log). All original dataset/annotation/V1/integration files remain protected.', '',
        'Training command from the project-root PowerShell terminal (choose a new output folder):', '',
        '```powershell', '.\\.venv\\Scripts\\python.exe tools/run_court_landmark_v2.py --output outputs/court_landmark_cnn/v2_repeat',
        '.\\.venv\\Scripts\\python.exe tools/report_court_landmark_v2.py --run outputs/court_landmark_cnn/v2_repeat', '```', '',
        f"Original V1 artifacts: [{rel(v1)}]({rel(v1/'REPORT.md')}). No commit, push, dataset rewrite or pipeline integration was performed.", '']
    wins = sum(r['nme_delta_v2_minus_v1']<0 for r in paired)
    overall = ('Conservative augmentation did not demonstrate improved generalization in this fixed experiment.'
        if summaries['V2']['validation_nme']['mean']>=summaries['V1']['validation_nme']['mean']
        else 'Conservative augmentation lowered mean validation NME in this fixed experiment; the small holdouts still limit any generalization claim.')
    lines[2:2] = ['**Conclusion: '+overall+'** '+
        f'V2 improves validation NME in {wins}/3 matched seeds. Prioritize more independent courts and genuinely reviewed '
        'visibility-negative examples, with source-grouped validation and a new untouched final test set. '
        'No reliable calibration or visibility result is claimed.', '']
    review = output/'visual_review.md'
    if review.exists():
        lines += ['',review.read_text(encoding='utf-8')]
    checks = output/'checks.json'
    if checks.exists():
        checked = read_json(checks)
        lines += ['',f"Automated checks: **{checked['tests_passed']} tests passed**; "
            f"**{checked['protected_files_unchanged']} protected files unchanged**. "
            '[Detailed checks](checks.json).', '']
    (output/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    write_json(output/'comparison_summary.json',dict(selected_seed=selection['seed'],metrics=metrics,
        variance=summaries,paired=paired,boundaries=boundaries))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',default='outputs/court_landmark_cnn/v2_20261103')
    parser.add_argument('--v1',default='outputs/court_landmark_cnn/first_20261102')
    parser.add_argument('--dataset',default='data/court_landmark_training/first_experiment_20261102')
    args = parser.parse_args()
    compare(project_path(args.run),project_path(args.v1),project_path(args.dataset))


if __name__=='__main__':
    main()
