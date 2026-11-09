"""Render already selected Court A ON/OFF checkpoints; no training or selection."""
from pathlib import Path
from html import escape
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

from courtvision.court_registration_v2.core import ROOT, read_json, write_json, read_image, digest
from courtvision.court_registration_v2.learning import ROLES, V2Dataset
from courtvision.landmark_cnn import to_canvas
from courtvision.landmark_transfer import ResNet18Heatmaps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--on', required=True)
    parser.add_argument('--off', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    runs = {'ON': ROOT/args.on, 'OFF': ROOT/args.off}
    out = ROOT/args.output
    out.mkdir(parents=True, exist_ok=False)
    results = {k: read_json(p/'result.json') for k, p in runs.items()}
    manifests = {k: read_json(p/'manifest.json') for k, p in runs.items()}
    assert manifests['ON'] == manifests['OFF']
    manifest = manifests['ON']
    assert len(manifest['train']) == 4 and len(manifest['diagnostic_holdout']) == 1
    assert all(r['court_group'] == 'local_court_recordings_unverified'
               for rows in manifest.values() for r in rows)
    initial = results['ON']['train']['initial']
    assert initial == results['OFF']['train']['initial']
    summary = dict(scope='Matched one-seed same-court diagnostic, not generalization',
        initial_predictions_and_losses_identical=True, metrics={}, spatial={}, per_image=[], viewpoint=[])
    keys = ['total_loss', 'heatmap_loss', 'mean_pixel_error', 'nme', 'pck1', 'pck5',
            'complete_four_success', 'complete_four_images']
    for mode, result in results.items():
        assert result['optimizer_steps'] == 80
        history = read_json(runs[mode]/'history.json')
        assert len(history) == 40
        selected = min(history, key=lambda r: r['unaugmented_train']['total_loss'])
        assert result['selected_epoch'] == selected['epoch']
        summary['metrics'][mode] = {split: {k: result[split]['selected'][k] for k in keys}
                                    for split in ('train', 'diagnostic_holdout')}
        summary['metrics'][mode].update(selected_epoch=result['selected_epoch'], optimizer_steps=80,
            final_epoch_training_loss=history[-1]['unaugmented_train']['total_loss'],
            final_epoch_batch_loss=history[-1].get('batch_train_loss', history[-1].get('augmented_train_loss')),
            checkpoint_sha256=digest(runs[mode]/'best_diagnostic.pt'))
        h = result['diagnostic_holdout']['selected']
        pred = np.asarray(h['images'][0]['predictions'])
        summary['spatial'][mode] = dict(checks=h['spatial_checks'][0],
            pair_distances_px={f'{i}-{j}': float(np.linalg.norm(pred[i]-pred[j]))
                               for i in range(4) for j in range(i+1, 4)},
            four_noncollinear_in_image=h['images'][0]['four_noncollinear_in_image'],
            raw_predictions=pred.tolist())
    on = summary['metrics']['ON']['diagnostic_holdout']['mean_pixel_error']
    off = summary['metrics']['OFF']['diagnostic_holdout']['mean_pixel_error']
    summary['off_holdout_error_reduction_px'] = on-off
    summary['off_holdout_error_reduction_percent'] = 100*(on-off)/on
    for split, rows in manifest.items():
        for i, row in enumerate(rows):
            summary['per_image'].append(dict(split=split, image_id=row['image_id'],
                recording_id=row['recording_id'], frame_index=row['frame_index'],
                **{mode: results[mode][split]['selected']['images'][i] for mode in runs}))
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 26)
    # Full native images and a same-scale side-by-side comparison: no new frames.
    pairs = []
    for mode, folder in runs.items():
        path = folder/'overlays/diagnostic_holdout_phase3a_random_f000666_selected.png'
        original = Image.open(path).convert('RGB')
        panel = Image.new('RGB', (original.width, original.height+52), '#14232c')
        panel.paste(original, (0, 52)); d = ImageDraw.Draw(panel)
        d.text((15, 8), f'Augmentation {mode} | selected epoch 40 | 80 optimizer steps', font=font, fill='white')
        pairs.append(panel)
    side = Image.new('RGB', (sum(p.width for p in pairs), max(p.height for p in pairs)), '#14232c')
    x = 0
    for panel in pairs: side.paste(panel, (x, 0)); x += panel.width
    side.save(out/'holdout_on_off.png')
    # Fixed native-pixel crop includes the players and all four target corners.
    crop = (450, 480, 1600, 950)
    crops = [p.crop((crop[0], crop[1]+152, crop[2], crop[3]+152)) for p in pairs]
    detail = Image.new('RGB', (2300, 530), '#14232c')
    for i, (mode, panel) in enumerate(zip(runs, crops)):
        detail.paste(panel, (i*1150, 60))
        ImageDraw.Draw(detail).text((i*1150+12, 10), 'Augmentation '+mode+' - player / paint detail at native scale', font=font, fill='white')
    detail.save(out/'player_region_on_off.png')
    # Representative source views: three IMG frames are nearly identical.
    representatives = [manifest['train'][0], manifest['train'][1], manifest['diagnostic_holdout'][0]]
    views = Image.new('RGB', (1152, 3*740), '#14232c')
    for n, row in enumerate(representatives):
        rgb = cv2.cvtColor(read_image(row['image_path']), cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        scale = 1152/image.width; image = image.resize((1152, round(image.height*scale)))
        points = np.asarray(row['targets']['xy']); p = points*scale
        vector = points[2:].mean(0)-points[:2].mean(0)
        angle = float(np.degrees(np.arctan2(vector[1], vector[0])))
        summary['viewpoint'].append(dict(image_id=row['image_id'], image_plane_paint_axis_degrees=angle,
            normalized_xy=(points/[row['width'], row['height']]).tolist(),
            interpretation='Baseline midpoint to free-throw midpoint in image pixels; not camera yaw or metric calibration'))
        d = ImageDraw.Draw(image)
        d.line([tuple(p[i]) for i in [0, 1, 3, 2, 0]], fill='#70ff76', width=3)
        for i, (x, y) in enumerate(p):
            d.ellipse((x-7, y-7, x+7, y+7), outline='#70ff76', width=3)
            d.text((x+8, y+8), str(i), font=font, fill='#70ff76', stroke_width=1, stroke_fill='black')
        views.paste(image, (0, n*740+90)); d = ImageDraw.Draw(views)
        status = 'TRAIN' if n < 2 else 'DIAGNOSTIC HOLDOUT'
        d.text((12, n*740+8), f'{status}: {row["recording_id"]} frame {row["frame_index"]}', font=font, fill='white')
        d.text((12, n*740+44), f'Image-plane paint-axis direction: {angle:.1f} deg (not physical camera rotation)', font=font, fill='white')
    views.save(out/'viewpoint_comparison.jpg', quality=95)
    fig, ax = plt.subplots(figsize=(9, 5))
    for mode, folder in runs.items():
        hist = read_json(folder/'history.json')
        ax.plot([0]+[r['epoch'] for r in hist], [initial['total_loss']]+[r['unaugmented_train']['total_loss'] for r in hist], label=f'{mode}: original training images')
    ax.set(xlabel='Epoch', ylabel='Masked spatial CE + 0.1 visibility BCE', title='Matched training losses; selection never used holdout')
    ax.grid(alpha=.2); ax.legend(); fig.tight_layout(); fig.savefig(out/'loss_comparison.png', dpi=160); plt.close(fig)
    # Fixed checkpoint heatmaps on the already selected diagnostic holdout.
    torch.set_num_threads(4)
    dataset = V2Dataset(manifest['diagnostic_holdout'], 384)
    tr = dataset.samples[0]['transform']
    gt = (to_canvas(manifest['diagnostic_holdout'][0]['targets']['xy'], tr)+.5)/2-.5
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for n, (mode, folder) in enumerate(runs.items()):
        saved = torch.load(folder/'best_diagnostic.pt', map_location='cpu', weights_only=True)
        model = ResNet18Heatmaps(16, initialize_pretrained=False).eval()
        model.load_state_dict(saved['model_state'])
        with torch.inference_mode():
            logits, _ = model(dataset[0]['image'][None])
            prob = logits[0].flatten(1).softmax(-1).reshape(4, 192, 192).numpy()
        for j in range(4):
            ax = axes[n, j]
            ax.imshow(np.log10(np.maximum(prob[j]/prob[j].max(), 1e-5)), cmap='magma', vmin=-5, vmax=0)
            ax.scatter(*gt[j], s=60, facecolors='none', edgecolors='lime')
            y, x = np.unravel_index(prob[j].argmax(), prob[j].shape)
            ax.scatter(x, y, s=35, c='cyan', marker='x')
            ax.axhline((tr['top']-.5)/2, color='white', ls='--', lw=.6)
            ax.axhline((tr['top']+tr['resized_height']-.5)/2, color='white', ls='--', lw=.6)
            ax.set_title(mode+' '+ROLES[j], fontsize=9)
    fig.suptitle('Final holdout heatmaps: green GT, cyan argmax; log-relative intensity, not calibrated confidence')
    fig.tight_layout(); fig.savefig(out/'holdout_heatmaps_on_off.png', dpi=160); plt.close(fig)
    write_json(out/'comparison.json', summary)
    rows = []
    for split in ('train', 'diagnostic_holdout'):
        for key, label in [('total_loss', 'Loss on originals'), ('mean_pixel_error', 'Mean native pixel error'),
                           ('nme', 'NME'), ('pck1', 'PCK@1%'), ('pck5', 'PCK@5%'),
                           ('complete_four_success', 'All-four success at 5%')]:
            values = []
            for mode in runs:
                m = summary['metrics'][mode][split]; value = m[key]
                if key.startswith('pck'): text = f'{100*value:.2f}%'
                elif key == 'complete_four_success': text = f'{value}/{m["complete_four_images"]}'
                else: text = f'{value:.6f}' if key in ('nme', 'total_loss') else f'{value:.2f}'
                values.append(text)
            rows.append('<tr><td>'+split+'</td><td>'+label+'</td>'+''.join('<td>'+v+'</td>' for v in values)+'</tr>')
    per_corner = []
    for row in summary['per_image']:
        for role in ROLES:
            values = [row[mode]['errors'][role]['pixel_error'] for mode in runs]
            per_corner.append(f'<tr><td>{escape(row["recording_id"])}:{row["frame_index"]}</td><td>{role}</td><td>{values[0]:.2f}</td><td>{values[1]:.2f}</td></tr>')
    report = '''<!doctype html><html lang="en"><meta charset="utf-8"><title>Court A matched augmentation control</title>
<style>body{font:17px/1.5 Segoe UI,Arial;max-width:1250px;margin:30px auto;padding:0 20px;color:#233442}table{border-collapse:collapse;width:100%}td,th{border:1px solid #c8d4dc;padding:8px;text-align:left}th{background:#edf3f6}img{max-width:100%}pre{white-space:pre-wrap;background:#edf3f6;padding:12px}.note{background:#fff1cc;padding:14px}</style>
<h1>Court A: matched augmentation ON versus OFF</h1>
<p><strong>OFF reduced holdout mean error by __DELTA__ px (__PERCENT__%), but both models failed all four holdout corners.</strong> This one-seed comparison supports worse native-coordinate error with augmentation under this budget; it does not establish that augmentation is generally harmful or caused the underlying failure. Two individual corners improve with OFF and two worsen. ON has slightly lower holdout heatmap loss despite worse argmax error.</p>
<h2>Matched protocol and actual execution</h2>
<p>Both runs: fresh ImageNet-pretrained ResNet18, frozen backbone, existing 16-channel multiscale decoder, 384px letterbox input and 192px heatmaps, seed42, AdamW lr0.001, weight decay0.0001, batch2, gradient clip5, masked heatmap CE plus0.1 auxiliary visibility loss. Exactly40epochs/80optimizer steps. Both selected epoch40 using only lowest original-training-image loss. No checkpoint, schedule or hyperparameter was selected using this holdout.</p>
<p>Exact image/annotation hashes, ordering, masks, pretrained hash, shared code and all non-augmentation settings match. Initial predictions, peak scores, losses and metrics were exactly identical before any update. OFF tensors equal deterministic preprocessing; no augmentation draw was executed. <a href="../no_augmentation/matched_control.json">Matching checks</a>.</p>
<p>Training: IMG_3110.MOV frames0/60/150 and all(angle2) (2).MOV frame37588. Holdout: random.MOV frame666, the entire recording excluded from optimization. This is one physical Court A. Three training images are strongly correlated views. The holdout appeared in a previous separate memorization run, so it is not a pristine test. No test1, test5 or official held-out-court inputs were used.</p>
<h2>Side-by-side results</h2>
<table><tr><th>Split</th><th>Metric</th><th>Augmentation ON</th><th>Augmentation OFF</th></tr>__ROWS__</table>
<p>Final-epoch and selected-checkpoint losses coincide here. Losses above use identical unaugmented originals, not random minibatch losses. NME/PCK are normalized by original image diagonal. All-four success additionally requires an in-image, convex, nondegenerate predicted quadrilateral. Pixel means combine 4K and1080p training images; NME accounts for image resolution. Visibility remains unvalidated.</p>
<img src="loss_comparison.png" alt="Matched original training losses">
<h2>Actual predictions and confusion</h2>
<p>ON free-throw predictions are20px apart, versus790.15px between their true targets. OFF separates those predictions to184.39px but moves freethrow.side_1 onto the foreground player's upper body. OFF freethrow.side_0 lands near the basket-support/floor region; ON both peaks were around the player's lower body. OFF baseline.side_1 and freethrow.side_0 are still only36.06px apart.</p>
<p>Neither model has padding peaks. Both have a nonidentity best-assignment diagnostic, but their predictions are not simply a correct set of corners with swapped IDs. Errors remain spatial as well as semantic. Primary metrics never relabel predicted channels. ON's quadrilateral passes the geometric-shape check despite all four corners being wrong; OFF's quadrilateral fails that check. Geometric plausibility alone is insufficient.</p>
<p>These overlays show where peaks land, not causal attention evidence. Player dependence versus nearby marking/background dependence requires a controlled intervention.</p>
<a href="holdout_on_off.png"><img src="holdout_on_off.png" alt="Native-resolution held-out overlays ON and OFF"></a>
<a href="player_region_on_off.png"><img src="player_region_on_off.png" alt="Player-region native-scale details"></a>
<img src="holdout_heatmaps_on_off.png" alt="All four holdout heatmaps for both models">
<h2>Viewpoint evidence</h2>
<p>IMG_3110 training sees the paint length extending mainly rightwards; angle2 sees it extending mainly leftwards. The random.MOV holdout looks more frontally toward the basket, changing line convergence, semantic corner positions, player overlap and background layout. The image-plane vector from baseline midpoint to free-throw midpoint is approximately1.2deg,169.2deg and35.0deg respectively. These are projected landmark-layout measurements, not camera yaw or metric court dimensions.</p>
<p>Translations/uniform scale and brightness/contrast cannot reproduce that projective viewpoint change. Strong training accuracy with failure in both holdout runs is consistent with view-specific overfitting and shortcut features. This single comparison does not isolate viewpoint, player occlusion or semantic orientation as the sole cause.</p>
<img src="viewpoint_comparison.jpg" alt="Reviewed paint geometry in training views and the diagnostic holdout">
<h2>Per-image, per-corner native pixel errors</h2>
<table><tr><th>Image</th><th>Exact semantic role</th><th>ON px</th><th>OFF px</th></tr>__CORNERS__</table>
<h2>Single next experiment</h2>
<p><strong>Run a frozen-checkpoint player-occlusion sensitivity test with matched control patches.</strong> On copies of this existing diagnostic image, mask player pixels that do not cover verified corners, retaining the underlying target geometry. Compare both checkpoints' heatmaps and errors against the original and equal-area non-player floor/background control masks. Use fixed masks, no training and no checkpoint selection. This tests whether the player-region peaks are sensitive to player appearance without needing new annotations, footage or a larger model. Mask-induced distribution shift means results indicate sensitivity, not proof of causal reasoning or improved generalization.</p>
<h2>Artifacts and integrity</h2>
<p><a href="comparison.json">All comparison metrics and spatial checks</a>; <a href="../no_augmentation/best_diagnostic.pt">OFF selected checkpoint</a>; <a href="../no_augmentation/config.json">OFF configuration</a>; <a href="../no_augmentation/optimizer_steps.json">all80optimizer updates</a>; <a href="../no_augmentation/prediction_comparison.jpg">OFF initial/final training overlays</a>; <a href="../no_augmentation/loss_curves.png">OFF loss curve</a>; <a href="../verification.json">preservation and test checks</a>.</p>
<p>Only the isolated diagnostic runner and its tests were extended, with this comparison tool added. Existing official readiness code, annotations, registry and prior experiment artifacts remain unchanged. No commits or pushes.</p>
<pre>.venv\\Scripts\\python.exe -B tools/court_registration_v2/run_court_a_augmented_holdout.py --output outputs/court_registration_v2/court_a_no_aug_repeat --epochs40 --augmentation off --match-run outputs/court_registration_v2/phase4b_evidence_and_diagnostic_20261109/court_a_augmented_diagnostic</pre>
<p>Choose a new output directory; previous runs are never overwritten.</p></html>'''
    replacements = {'__DELTA__': f'{on-off:.2f}', '__PERCENT__': f'{100*(on-off)/on:.1f}',
                    '__ROWS__': ''.join(rows), '__CORNERS__': ''.join(per_corner),
                    '--epochs40': '--epochs 40', 'seed42': 'seed 42', 'lr0.001': 'lr 0.001',
                    'decay0.0001': 'decay 0.0001', 'batch2': 'batch 2', 'clip5': 'clip 5',
                    'plus0.1': 'plus 0.1', 'Exactly40epochs/80optimizer': 'Exactly 40 epochs / 80 optimizer',
                    'epoch40': 'epoch 40', 'frames0/60/150': 'frames 0/60/150', 'frame37588': 'frame 37588',
                    'frame666': 'frame 666', 'and1080p': 'and 1080p', 'are20px': 'are 20 px',
                    'versus790.15px': 'versus 790.15 px', 'to184.39px': 'to 184.39 px',
                    'only36.06px': 'only 36.06 px', 'approximately1.2deg,169.2deg and35.0deg': 'approximately 1.2°, 169.2° and 35.0°',
                    'all80optimizer': 'all 80 optimizer'}
    for old, new in replacements.items(): report = report.replace(old, new)
    (out/'report.html').write_text(report, encoding='utf-8')
    print('Comparison saved: '+str(out))


if __name__ == '__main__':
    main()
