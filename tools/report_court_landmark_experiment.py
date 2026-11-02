"""Summarize a completed experiment; does not rerun inference or select a model."""
from collections import defaultdict
from pathlib import Path
import argparse
import csv
import os
import re
import sys

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from courtvision.landmark_annotations import project_path,read_image,read_json,write_png


def contact_sheet(items, destination, columns=2):
    panels = []
    for path,caption in items:
        image = read_image(path)
        scale = min(720/image.shape[1],460/image.shape[0])
        small = cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        panel = np.full((530,740,3),24,np.uint8)
        panel[5:5+small.shape[0],10:10+small.shape[1]] = small
        for i,line in enumerate(caption):
            cv2.putText(panel,line[:90],(10,483+i*19),cv2.FONT_HERSHEY_SIMPLEX,.43,(245,245,245),1,cv2.LINE_AA)
        panels.append(panel)
    if not panels:
        return
    while len(panels)%columns:
        panels.append(np.zeros_like(panels[0]))
    write_png(destination,np.vstack([np.hstack(panels[i:i+columns]) for i in range(0,len(panels),columns)]))


def report(output, dataset):
    root = project_path('.')
    rel = lambda p: Path(os.path.relpath(p,output)).as_posix()
    environment,config,selection = (read_json(output/f'{n}.json') for n in ('environment','config','selection'))
    metrics = {s:read_json(output/f'{s}_metrics.json') for s in ('train','validation','test')}
    baselines = {s:read_json(output/f'{s}_baseline.json') for s in metrics}
    records = {r['image_id']:r for r in read_json(dataset/'training_index.json')['records']}
    csv_data = {}
    for split in metrics:
        with (output/f'{split}_per_landmark.csv').open(encoding='utf-8') as handle:
            csv_data[split] = list(csv.DictReader(handle))
    def source_name(image_id):
        source = read_json(project_path(records[image_id]['label_path']))['image']['source']
        if 'candidate_id' in source:
            return f"candidate_{source['candidate_id']:03d}"
        if 'video' in source:
            return f"{source['video']} frame {source['frame_index']}"
        return source.get('origin',image_id)
    by_image = defaultdict(list)
    for row in csv_data['test']:
        by_image[row['image_id']].append(row)
    test_items = []
    for image_id,rows in by_image.items():
        measured = [r for r in rows if r['error_px']]
        error = f"mean error {np.mean([float(r['error_px']) for r in measured]):.1f}px" if measured else 'Visibility only: no coordinate ground truth'
        test_items.append((output/'predictions/test'/f'{image_id}.png',
            [source_name(image_id),error,'Green circles: GT | magenta/orange X: predictions']))
    contact_sheet(test_items,output/'test_comparison.png')
    demos = read_json(output/'unlabeled_predictions.json')
    demo_items = []
    for demo in demos:
        if 'error' in demo:
            continue
        name = f"{Path(demo['video']).stem}_frame_{demo['frame_index']}"
        demo_items.append((output/'unlabeled'/f'{name}_predicted.png',
            [name,'New frame from an existing court; no labels','No accuracy or independent-domain claim']))
    contact_sheet(demo_items,output/'unlabeled_comparison.png')
    def number(value,percent=False):
        return 'undefined' if value is None else f'{value*100:.2f}%' if percent else f'{value:.3f}'
    lines = ['# CourtVision landmark CNN: first proof-of-concept experiment', '',
        'One randomly initialized model was trained. The validation-selected checkpoint was frozen before '
        'held-out test inference. No homography was calculated and no main pipeline was changed.', '',
        '## Run and checkpoint', '',
        f"- Best checkpoint: [best.pt](best.pt), epoch **{selection['best_epoch']}** of "
        f"**{selection['epochs_completed']}** completed epochs (maximum {config['epochs']}, patience {config['patience']}).",
        f"- Training/model-selection time: **{selection['training_seconds']:.1f} seconds**; export/demo time excluded.",
        f"- Device: **{environment['device']}**, PyTorch `{environment['torch']}`; "
        f"CUDA available to this interpreter: `{environment['cuda_available']}`. "
        f"Hardware GPU reported: `{environment.get('hardware_gpu',environment.get('gpu'))}`. The working environment was not replaced.",
        f"- U-Net-style CNN: **{environment['parameters']:,} parameters**, {config['input_size']}×{config['input_size']} input, "
        f"four {config['input_size']//2}×{config['input_size']//2} heatmaps, and four visibility logits.",
        f"- Seed: `{config['seed']}`; seeded Python/NumPy/Torch, deterministic algorithms, zero loader workers, "
        f"{config['cpu_threads']} CPU threads. No pretrained or earlier local checkpoints were used.",
        '- Exact release partitions: **54 training / 5 validation / 4 test images**. Two test images have coordinates; '
        'the other two have only visibility targets. Input and manifest hashes are saved.', '',
        '[Configuration](config.json), [environment](environment.json), [selection](selection.json), '
        '[test protocol](test_evaluation_protocol.json), [training history](history.csv), '
        '[source snapshot](source/), [training curves](training_curves.png).', '',
        '## Method and masks', '',
        'Images use aspect-ratio-preserving letterboxing with exact rounded scale/padding and pixel-center transforms. '
        'RGB values are normalized to [-1,1]. Training brightness/contrast and mild blur preserve coordinates; '
        'there are no flips, arbitrary rotations, crops or geometric label guesses. Inference restores native pixels.', '',
        f"Only GT-visible points receive normalized Gaussian heatmaps (sigma {config['sigma']} heatmap pixels). "
        'Spatial cross-entropy is masked per landmark. Not-visible points supervise only visibility BCE; '
        'uncertain/unlabeled points supervise neither task. Missing native coordinates remain NaN internally '
        'and never become (0,0) heatmap centers. All-masked losses have finite zero contribution.', '',
        'The training set has **214 visible and 2 not-visible point labels**. Negative visibility BCE is weighted '
        f"by {read_json(output/'training_supervision.json')['negative_visibility_weight']:.1f}, capped to avoid unlimited rare-label weighting. "
        f"The visibility loss weight is {config['visibility_loss_weight']}. The fixed probability threshold "
        f"is {config['visibility_threshold']}; validation has no negative visibility examples, so it cannot calibrate rejection.", '',
        'AdamW trains the network with gradient clipping, validation-based learning-rate reduction and early stopping. '
        'Selection uses lowest validation mean native-pixel error divided by native image diagonal, with the configured '
        'minimum improvement. Validation loss and test results do not replace this predefined selection criterion.', '',
        'The spatial maximum with a local 3×3 refinement supplies candidate coordinates. Predictions in padding are '
        'not clamped into the image: they are flagged out-of-image. All GT-visible points count toward localization '
        'error even when predicted hidden. The inference API keeps raw candidates for diagnostics while returning '
        '`xy=null` when the visibility/bounds gate rejects a point.', '',
        '## Actual localization results', '',
        '**NME** = mean Euclidean pixel error / original image diagonal. **PCK@0.05/0.10** counts GT-visible '
        'points within 5%/10% of that diagonal. These thresholds are not metre-based and are relatively broad '
        'for precise court intersections. Native pixel averages across mixed resolutions should be read alongside NME.', '',
        '| Split | Visible GT points | CNN mean px | Median px | NME | PCK@0.05 | PCK@0.10 | Mean-position baseline NME |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for split,m in metrics.items():
        c = m['coordinates']
        lines.append(f"| {split} | {c['points']} | {number(c['mean_error_px'])} | {number(c['median_error_px'])} | "
            f"{number(c['nme_diagonal'],True)} | {number(c['pck_005'],True)} | {number(c['pck_010'],True)} | "
            f"{number(baselines[split]['coordinates']['nme_diagonal'],True)} |")
    lines += ['', 'The no-image baseline is the per-landmark mean normalized location fitted **only to training labels**. '
        'It is evaluated on the same visible points and provides a check against learning only typical image positions. '
        'The training row above is a clean evaluation of the selected checkpoint, not an augmented minibatch loss.', '',
        f"**Observed outcome:** selected-checkpoint training NME is {number(metrics['train']['coordinates']['nme_diagonal'],True)}, "
        f"while validation is {number(metrics['validation']['coordinates']['nme_diagonal'],True)} and test is "
        f"{number(metrics['test']['coordinates']['nme_diagonal'],True)}. "
        f"On test, CNN NME is {'worse' if metrics['test']['coordinates']['nme_diagonal']>baselines['test']['coordinates']['nme_diagonal'] else 'better'} "
        'than the no-image baseline. This run does not establish reliable landmark detection for new courts. '
        'The training/validation gap and rising validation heatmap loss are consistent with overfitting and domain shift; '
        'these observations do not isolate a single cause.', '',
        '| Landmark | Validation count | Validation mean px | Validation NME | Test count | Test mean px | Test NME | Test PCK@0.05 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name in 'ABCD':
        v,t = metrics['validation']['per_landmark'][name],metrics['test']['per_landmark'][name]
        lines.append(f"| {name} | {v['points']} | {number(v['mean_error_px'])} | {number(v['nme_diagonal'],True)} | "
            f"{t['points']} | {number(t['mean_error_px'])} | {number(t['nme_diagonal'],True)} | {number(t['pck_005'],True)} |")
    lines += ['', '## Visibility results', '',
        'The table evaluates the visibility head independently of coordinate bounds. The metric JSON also records '
        'the final returned visibility after the bounds gate. Unknown labels are omitted from both denominators.', '',
        '| Split | TP | TN | FP | FN | Accuracy | Precision | Recall | Specificity |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for split,m in metrics.items():
        v = m['visibility_head']
        lines.append(f"| {split} | {v['tp']} | {v['tn']} | {v['fp']} | {v['fn']} | "
            f"{number(v['accuracy'],True)} | {number(v['precision'],True)} | {number(v['recall'],True)} | {number(v['specificity'],True)} |")
    lines += ['', 'Visibility probabilities, heatmap peak probabilities and normalized heatmap entropy are '
        '**uncalibrated diagnostic scores**. They are not probabilities that a landmark or homography is correct. '
        f"This run incorrectly marks {metrics['test']['visibility_head']['fp']} known-hidden test landmarks visible. "
        'Perfect recall on the all-positive validation set does not establish rejection ability.', '',
        '## Held-out examples and failure cases', '',
        '[Test comparison sheet](test_comparison.png). Full native-resolution overlays have GT green circles and '
        'predicted magenta crosses; orange crosses show candidates rejected as hidden. Grey lines show localization error.', '',
        '| Test image | Visible GT points | Mean error px | NME | Points within 5% diagonal | Predicted visible / known |',
        '|---|---:|---:|---:|---:|---:|']
    for image_id,rows in by_image.items():
        visible = [r for r in rows if r['error_px']]
        error = number(float(np.mean([float(r['error_px']) for r in visible]))) if visible else 'not applicable'
        nme = number(float(np.mean([float(r['error_diagonal']) for r in visible])),True) if visible else 'not applicable'
        pck = sum(r['pck_005']=='True' for r in visible)
        predicted = sum(r['head_visible']=='True' for r in rows if r['visibility_mask']=='True')
        known = sum(r['visibility_mask']=='True' for r in rows)
        lines.append(f"| [{source_name(image_id)}](predictions/test/{image_id}.png) | {len(visible)} | {error} | {nme} | "
            f"{pck}/{len(visible)} | {predicted}/{known} |")
    failing = sorted([r for r in csv_data['test'] if r['error_diagonal']],key=lambda r:float(r['error_diagonal']),reverse=True)
    lines += ['', 'Largest test localization errors (including predictions reported as hidden):', '']
    for r in failing[:4]:
        lines.append(f"- {source_name(r['image_id'])}, {r['landmark']}: {float(r['error_px']):.1f}px "
            f"({100*float(r['error_diagonal']):.2f}% diagonal); visibility score {float(r['visibility_probability']):.3f}.")
    lines += ['', 'Per-point ground truth, predictions, masks, errors and scores are saved in '
        '[validation CSV](validation_per_landmark.csv) and [test CSV](test_per_landmark.csv). '
        'All labeled training examples also have [native prediction overlays](predictions/train/). '
        f"There are {sum(r['coordinate_mask']=='True' and r['in_image']=='False' for r in csv_data['test'])} "
        'GT-visible test predictions outside the image. They remain in coordinate-error denominators, '
        'and their public `xy` output is null; the report does not move them onto a court line.', '',
        '## New frames without labels', '',
        '[Unlabeled comparison sheet](unlabeled_comparison.png) and [exact predictions/provenance](unlabeled_predictions.json).', '']
    for demo in demos:
        if 'error' in demo:
            lines.append(f"- {demo['video']} frame {demo['frame_index']}: skipped, {demo['error']}.")
        else:
            name = f"{Path(demo['video']).stem}_frame_{demo['frame_index']}"
            lines.append(f"- {Path(demo['video']).name}, frame {demo['frame_index']}: "
                         f"[original](unlabeled/{name}_original.png) / [predictions](unlabeled/{name}_predicted.png).")
    lines += ['', 'These are new decoded frames from existing source videos/courts, not independent unseen courts. '
        'They have no landmark labels, so no error or accuracy is assigned. They were not used for training or selection.', '',
        '## Limitations and conclusion', '',
        '- Only 54 training images, five validation images and two coordinate-labeled test images are available. '
        'Each test landmark mean is based on just two points. No statistically reliable generalization claim follows.',
        '- Near-duplicate photo variants and frames share court groups even inside training. External training examples '
        'favor clear broadcast views; local videos, small gyms, occlusion and weak markings introduce domain shift.',
        '- Validation has 20 positive visibility labels and zero negatives; training has only two negative point labels. '
        'Visibility rejection cannot be considered calibrated or reliable from this experiment.',
        '- A 192px input and 96px heatmap discard detail from 4K frames. Native-pixel annotation precision and '
        'upstream stretch/blur limit localization. Further resizing must transform coordinates consistently.',
        '- Physical court dimensions and line-edge conventions remain unverified. Narrow lanes may differ from '
        'the nominal CourtVision template. No metric loss, metre-based accuracy or homography is claimed.',
        '- The exact group split is preserved. This model uses no old local checkpoint, but these holdout images '
        'have been examined during dataset development; independent new courts are needed for a final benchmark.', '',
        'Training loss alone is not evidence of success. Compare held-out localization, the mean-position baseline, '
        'visibility false positives and overlays before deciding the next experiment. Keep this model outside the '
        'integration notebook and manual-calibration workflow.', '',
        '## Reproduce and infer', '',
        '```powershell', '.\\.venv\\Scripts\\python.exe tools\\train_court_landmarks.py `',
        '  --output outputs/court_landmark_cnn/new_run', '```', '',
        '```python', 'import cv2', 'from courtvision.landmark_cnn import LandmarkPredictor', '',
        f'predict = LandmarkPredictor("{output.relative_to(root).as_posix()}/best.pt")',
        'points = predict(cv2.imread("path/to/court_image.png"))',
        'print(points["A"])  # xy, candidate_xy, visible, visibility_probability, heatmap scores', '```', '',
        'When `visible` is false, `xy` is null; `candidate_xy` remains available for diagnostics. '
        'CUDA is selected automatically if the active PyTorch installation supports it; CPU is supported. '
        'Seeds improve repeatability within an environment, not bitwise identity across releases/devices. '
        '[PyTorch reproducibility documentation](https://docs.pytorch.org/docs/2.15/notes/randomness.html). '
        'Masked visibility uses the numerically stable logits loss. '
        '[PyTorch BCEWithLogitsLoss](https://docs.pytorch.org/docs/2.15/generated/torch.nn.BCEWithLogitsLoss.html).', '',
        '## Preservation', '',
        f"[Preservation check](preservation.json): {read_json(output/'preservation.json')['checked']} protected files checked; "
        f"changed: {read_json(output/'preservation.json')['changed']}. The validated release, original labels, "
        'existing CourtVision modules, model files found under `models/`, and integration notebook were read-only inputs. '
        'No dependencies were replaced, no frontend was built, and no commit or push was performed.', '']
    test_log = output/'tests.txt'
    if test_log.exists():
        raw = test_log.read_bytes()
        log = raw.decode('utf-16' if raw.startswith((b'\xff\xfe',b'\xfe\xff')) else 'utf-8',errors='replace')
        match = re.search(r'Ran (\d+) tests in',log)
        if match and re.search(r'^OK\s*$',log,re.MULTILINE):
            lines += [f"**{match.group(1)} focused tests passed.** [Test output](tests.txt). "
                'Tests cover letterbox/native coordinate round trips, Gaussian target masks, zero-supervision '
                'batches, visibility loss gradients, abstention-aware evaluation and checkpoint inference reload.', '']
    (output/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(output/'REPORT.md')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True)
    parser.add_argument('--dataset',default='data/court_landmark_training/first_experiment_20261102')
    args = parser.parse_args()
    report(project_path(args.run),project_path(args.dataset))
