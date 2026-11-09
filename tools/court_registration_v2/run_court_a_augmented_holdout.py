"""Permission-cleared Court A diagnostic; official multi-court gates stay intact.

Fresh ImageNet encoder and random decoder; four images train, random.MOV is
held out by recording. Select on training loss only, then evaluate the holdout
once. This is not a pristine test: prior separate memorization used all five.
"""
from copy import deepcopy
from itertools import permutations
from pathlib import Path
import argparse
import os
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

from courtvision.court_registration_v2.core import ROOT, DATA, digest, read_json, write_json, read_image
from courtvision.court_registration_v2.phase4 import DEFAULT_REGISTRY, CODE_PATHS, output_directory
from courtvision.court_registration_v2.learning import V2Dataset, evaluate, ROLES
from courtvision.court_registration_v2.augmentation import AugmentedV2Dataset, DEFAULT
from courtvision.court_registration_v2.memorization import COURT_A, checkpoint_metadata
from courtvision.landmark_transfer import ResNet18Heatmaps, official_weights_path, state_fingerprint
from courtvision.landmark_cnn import masked_losses, to_canvas
from tools.court_registration_v2.run_court_a_memorization import checked_court_a, ORDER

HOLDOUT_ID = 'phase3a_random_f000666'


def check_match(config, manifest, reference_config, reference_manifest):
    """A control may change augmentation enablement, not the experiment."""
    if manifest != reference_manifest:
        raise ValueError('Matched control inputs, ordering, targets or hashes differ')
    if config['epochs'] != 40 or reference_config['epochs'] != 40:
        raise ValueError('Matched control requires the original 40-epoch budget')
    for key in reference_config:
        if key not in ('purpose', 'augmentation') and config.get(key) != reference_config[key]:
            raise ValueError('Matched configuration differs: '+key)
    expected = dict(reference_config['augmentation'], enabled=False)
    if not reference_config['augmentation']['enabled'] or config['augmentation'] != expected:
        raise ValueError('Only augmentation enabled=true -> false may change')
    return dict(configuration_match=True, exact_manifest_match=True,
                sole_experimental_change='augmentation.enabled: true -> false')


def partition(rows, entries):
    """An explicit recording holdout; cannot accidentally expand to stock data."""
    if len(rows) != 5 or {r['image_id'] for r in rows} != set(ORDER):
        raise ValueError('Expected exactly the five reviewed Court A images')
    sources = {e['image_id']: e for e in entries}
    train, holdout = [], []
    for original in rows:
        row = deepcopy(original)
        if row['court_group'] != COURT_A or row['split'] != 'train':
            raise ValueError('Only original Court A training inputs are eligible')
        source = sources[row['image_id']]
        row['recording_id'] = source['recording_id']
        row['source_video_sha256'] = source['source']['video_sha256']
        row['frame_index'] = source.get('frame_index')
        if row['image_id'] == HOLDOUT_ID:
            if row['recording_id'] != 'random.MOV':
                raise ValueError('Unexpected diagnostic holdout source')
            row['split'] = 'diagnostic_holdout'
            holdout.append(row)
        else:
            train.append(row)
    if len(train) != 4 or len(holdout) != 1:
        raise ValueError('Exactly four train images and one diagnostic holdout required')
    for key in ('recording_id', 'source_video_sha256', 'image_sha256'):
        if {r[key] for r in train} & {r[key] for r in holdout}:
            raise ValueError('Training/holdout recording or image overlap')
    return train, holdout


@torch.inference_mode()
def losses(model, dataset, device):
    """Deterministic loss on original images, never augmented evaluation."""
    if getattr(dataset, 'augment', False):
        raise ValueError('Evaluation loss requires unaugmented inputs')
    model.eval()
    values = []
    for item in DataLoader(dataset, batch_size=2, shuffle=False):
        batch = {k: v.to(device) for k, v in item.items()}
        heat, vis = model(batch['image'])
        a, b = masked_losses(heat, vis, batch)
        values.append((len(batch['image']), float(a), float(b)))
    count = sum(n for n, _, _ in values)
    h = sum(n*a for n, a, _ in values)/count
    v = sum(n*b for n, _, b in values)/count
    return dict(heatmap_loss=h, visibility_loss=v, total_loss=h+.1*v)


def metrics(model, dataset, device):
    result = evaluate(model, dataset, device)
    pixels = [e['pixel_error'] for row in result['images'] for e in row['errors'].values()]
    result['mean_pixel_error'] = float(np.mean(pixels)) if all(p is not None for p in pixels) else None
    result.update(losses(model, dataset, device))
    result['spatial_checks'] = []
    for row, measure in zip(dataset.records, result['images']):
        xy = np.asarray(measure['predictions'])
        gt = np.asarray(row['targets']['xy'])
        distance = np.linalg.norm(xy[:, None]-gt[None], axis=-1)
        assignment = min(permutations(range(4)), key=lambda p: sum(distance[i, p[i]] for i in range(4)))
        diag = np.hypot(row['width'], row['height'])
        close = [[i, j] for i in range(4) for j in range(i+1, 4)
                 if np.linalg.norm(xy[i]-xy[j]) < .01*diag]
        result['spatial_checks'].append(dict(image_id=row['image_id'],
            padding_peaks=[i for i, (x, y) in enumerate(xy) if not (0 <= x < row['width'] and 0 <= y < row['height'])],
            close_corner_pairs_under_1pct_diagonal=close,
            best_assignment=list(assignment), semantic_assignment_identity=assignment == (0, 1, 2, 3),
            assignment_note='Diagnostic only; official errors always use original semantic channel IDs.'))
    return checkpoint_metadata(result)


def render(out, datasets, measured, model, device):
    native = out/'overlays'
    native.mkdir()
    tiles = []
    roles = '0=baseline.side_0; 1=baseline.side_1; 2=freethrow.side_0; 3=freethrow.side_1'
    font_path = Path('C:/Windows/Fonts/arial.ttf')
    for name, dataset in datasets.items():
        for i, row in enumerate(dataset.records):
            source = Image.fromarray(cv2.cvtColor(read_image(row['image_path']), cv2.COLOR_BGR2RGB))
            w, h = source.size
            font = ImageFont.truetype(str(font_path), max(22, w//85)) if font_path.exists() else ImageFont.load_default()
            for state in (('initial', 'selected') if name == 'train' else ('selected',)):
                m = measured[name][state]['images'][i]
                overlay = Image.new('RGB', (w, h+200), '#14232c')
                overlay.paste(source, (0, 100)); draw = ImageDraw.Draw(overlay)
                draw.text((15, 10), f'{name.upper()} {state}: {row["recording_id"]} frame {row["frame_index"]}', font=font, fill='white')
                draw.text((15, 53), 'Green circle=GT, orange cross=prediction; '+roles, font=font, fill='white')
                for j, (gt, pred) in enumerate(zip(row['targets']['xy'], m['predictions'])):
                    x, y = gt; y += 100
                    draw.ellipse((x-10, y-10, x+10, y+10), outline='#55ff70', width=3)
                    draw.text((x+12, y+12), f'GT{j}', font=font, fill='#55ff70', stroke_width=1, stroke_fill='black')
                    x, y = pred
                    if 0 <= x < w and 0 <= y < h:
                        y += 100
                        draw.line((x-12, y-12, x+12, y+12), fill='#ffad43', width=3)
                        draw.line((x-12, y+12, x+12, y-12), fill='#ffad43', width=3)
                        draw.text((x+15, y-35), f'P{j}', font=font, fill='#ffad43', stroke_width=1, stroke_fill='black')
                error_text = ', '.join(f'{m["errors"][role]["pixel_error"]:.1f}' for role in ROLES)
                draw.text((15, h+120), 'Native pixel errors 0/1/2/3: '+error_text+' | Same-court diagnostic only', font=font, fill='white')
                overlay.save(native/f'{name}_{row["image_id"]}_{state}.png')
                tile = overlay.copy(); tile.thumbnail((1000, 640)); tiles.append(tile)
    sheet = Image.new('RGB', (2000, ((len(tiles)+1)//2)*650), '#14232c')
    for i, tile in enumerate(tiles): sheet.paste(tile, ((i%2)*1000, (i//2)*650))
    sheet.save(out/'prediction_comparison.jpg', quality=95)
    all_rows = [(name, i, ds) for name, ds in datasets.items() for i in range(len(ds))]
    fig, axes = plt.subplots(len(all_rows), 4, figsize=(13, 3*len(all_rows)), squeeze=False)
    model.eval()
    for r, (name, i, ds) in enumerate(all_rows):
        with torch.inference_mode():
            logits, _ = model(ds[i]['image'][None].to(device))
            heat = logits[0].flatten(1).softmax(-1).reshape(4, 192, 192).cpu().numpy()
        row = ds.records[i]; tr = ds.samples[i]['transform']
        gt = (to_canvas(row['targets']['xy'], tr)+.5)/2-.5
        for j in range(4):
            ax = axes[r, j]; relative = heat[j]/heat[j].max()
            ax.imshow(np.log10(np.maximum(relative, 1e-5)), cmap='magma', vmin=-5, vmax=0)
            ax.scatter(*gt[j], s=40, facecolors='none', edgecolors='lime')
            y, x = np.unravel_index(heat[j].argmax(), heat[j].shape)
            ax.scatter(x, y, s=30, c='cyan', marker='x')
            ax.axhline((tr['top']-.5)/2, color='white', ls='--', lw=.6)
            ax.axhline((tr['top']+tr['resized_height']-.5)/2, color='white', ls='--', lw=.6)
            ax.set_title(f'{name} {row["frame_index"]}: {ROLES[j]}', fontsize=8)
    fig.suptitle('Selected checkpoint: log-relative heatmaps; green GT, cyan peak; dashed padding edges')
    fig.tight_layout(); fig.savefig(out/'heatmaps.png', dpi=150); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--augmentation', choices=('on', 'off'), default='on')
    parser.add_argument('--match-run', help='Required for OFF: completed augmented diagnostic directory')
    args = parser.parse_args()
    if not 1 <= args.epochs <= 40: raise ValueError('Small diagnostic: 1 to 40 epochs only')
    if (args.augmentation == 'off') != bool(args.match_run):
        raise ValueError('The no-augmentation control requires --match-run; ON uses no reference')
    out = output_directory(args.output)
    registry = read_json(DEFAULT_REGISTRY)
    rows, audit, evidence = checked_court_a(registry)
    train_rows, held_rows = partition(rows, registry['images'])
    protect = [ROOT/p for p in CODE_PATHS]+[DEFAULT_REGISTRY, DATA/'workflow_policy.json']
    protect += [ROOT/r[k] for r in rows for k in ('image_path', 'annotation_path')]
    protected = {str(p): digest(p) for p in protect}
    out.mkdir(parents=True)
    write_json(out/'input_lock.json', protected)
    write_json(out/'manifest.json', dict(train=train_rows, diagnostic_holdout=held_rows))
    write_json(out/'authorization_audit.json', dict(audit=audit, recorded_evidence=evidence))
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    seed = 42; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    augmentation = dict(DEFAULT, enabled=args.augmentation == 'on')
    config = dict(purpose='COURT_A_'+('AUGMENTED' if augmentation['enabled'] else 'NO_AUGMENTATION')+'_RECORDING_HOLDOUT_DIAGNOSTIC', official_baseline=False,
        seed=seed, epochs=args.epochs, input_size=384, decoder_channels=16, batch_size=2,
        model_ids=list(ROLES), pretrained_sha256=digest(official_weights_path()),
        initialization='Fresh ImageNet ResNet18 and random multiscale decoder; no prior diagnostic weights',
        frozen_backbone=True, augmentation=augmentation, optimizer='AdamW', learning_rate=.001,
        weight_decay=.0001, gradient_clip=5, visibility_loss_weight=.1,
        selection='Lowest unaugmented training total loss; fixed epoch budget; holdout only after selection',
        holdout_caveat='random.MOV was used in an earlier separate memorization run. Not a pristine test.',
        device=str(device), torch_version=str(torch.__version__), training_started=True)
    write_json(out/'config.json', config)
    reference = (ROOT/args.match_run).resolve() if args.match_run else None
    if reference:
        if not reference.is_relative_to(ROOT/'outputs'):
            raise ValueError('Comparison reference must be an existing output experiment')
        match = check_match(config, dict(train=train_rows, diagnostic_holdout=held_rows),
                            read_json(reference/'config.json'), read_json(reference/'manifest.json'))
        previous_lock = read_json(reference/'input_lock.json')
        for relative in CODE_PATHS:
            source = ROOT/relative
            if digest(source) != previous_lock[str(source)]:
                raise ValueError('Original training/preprocessing/gate code changed: '+relative)
        match.update(reference=str(reference.relative_to(ROOT)), shared_code_hashes_match=True,
                     reference_checkpoint_sha256=digest(reference/'best_diagnostic.pt'))
        write_json(out/'matched_control.json', match)
    trainset = AugmentedV2Dataset(train_rows, 384, augmentation=augmentation, seed=seed)
    original = V2Dataset(train_rows, 384)
    if not augmentation['enabled']:
        for i in range(len(original)):
            if any(not torch.equal(trainset[i][k], original[i][k]) for k in original[i]):
                raise ValueError('OFF preprocessing differs from deterministic evaluation')
    loader = DataLoader(trainset, batch_size=2, shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(seed))
    model = ResNet18Heatmaps(16, initialize_pretrained=True).to(device)
    backbone_before = state_fingerprint(model.backbone)
    decoder_before = state_fingerprint(model.heatmap_head)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.001, weight_decay=.0001)
    initial = metrics(model, original, device)
    if reference:
        if initial != read_json(reference/'initial_training_metrics.json'):
            raise ValueError('Initial predictions/losses do not match before optimization')
        match.update(initial_training_predictions_and_losses_identical=True,
                     deterministic_input_tensors_identical=True,
                     initial_model_sha256=state_fingerprint(model))
        write_json(out/'matched_control.json', match)
    write_json(out/'initial_training_metrics.json', initial)
    history, steps, augmentations = [], [], []
    best = float('inf'); selected_epoch = None; started = time.monotonic()
    for epoch in range(args.epochs):
        trainset.set_epoch(epoch); model.train(); batch_losses = []
        for i, row in enumerate(train_rows):
            if not trainset.augment:
                continue
            sample = trainset.preview(i)
            augmentations.append(dict(epoch=epoch+1, image_id=row['image_id'], parameters=sample['parameters'],
                coordinate_mask=sample['coordinate_mask'].tolist(), visibility_mask=sample['visibility_mask'].tolist()))
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            mass = batch['heatmaps'].sum((-2, -1))
            if not torch.allclose(mass[batch['coordinate_mask']], torch.ones_like(mass[batch['coordinate_mask']]), atol=1e-5):
                raise ValueError('Heatmap mass differs from one')
            opt.zero_grad(set_to_none=True)
            heat, vis = model(batch['image']); a, b = masked_losses(heat, vis, batch); loss = a+.1*b
            if not torch.isfinite(loss): raise ValueError('Nonfinite training loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            per_role_grad = model.heatmap_head.weight.grad.flatten(1).norm(dim=1)
            if not torch.isfinite(norm) or not torch.isfinite(per_role_grad).all() or (per_role_grad <= 0).any():
                raise ValueError('Invalid decoder gradients')
            if any(p.grad is not None for p in model.backbone.parameters()):
                raise ValueError('Frozen backbone received gradients')
            opt.step(); batch_losses.append(float(loss.detach()))
            steps.append(dict(step=len(steps)+1, epoch=epoch+1, total_loss=float(loss.detach()),
                heatmap_loss=float(a.detach()), gradient_norm_before_clip=float(norm),
                heatmap_channel_gradient_norms=per_role_grad.detach().cpu().tolist()))
        train_loss = losses(model, original, device)
        history.append(dict(epoch=epoch+1, optimizer_steps=len(steps), batch_train_loss=float(np.mean(batch_losses)),
                            unaugmented_train=train_loss))
        if train_loss['total_loss'] < best:
            best = train_loss['total_loss']; selected_epoch = epoch+1
            torch.save(dict(model_state=model.state_dict(), config=config, epoch=selected_epoch,
                            optimizer_steps=len(steps)), out/'best_diagnostic.pt')
        write_json(out/'history.json', history)
        print(f'epoch {epoch+1:02d}/{args.epochs} | steps={len(steps)} | augmentation={args.augmentation} | batch={np.mean(batch_losses):.4f} | original={train_loss["total_loss"]:.4f}', flush=True)
    torch.save(dict(model_state=model.state_dict(), config=config, epoch=args.epochs,
                    optimizer_steps=len(steps), optimizer_state=opt.state_dict()), out/'last_diagnostic.pt')
    counters = sorted({int(v['step']) for v in opt.state.values()})
    if counters != [len(steps)]: raise ValueError('Optimizer step counters disagree')
    if state_fingerprint(model.backbone) != backbone_before: raise ValueError('Pretrained backbone changed')
    if state_fingerprint(model.heatmap_head) == decoder_before: raise ValueError('Decoder did not update')
    saved = torch.load(out/'best_diagnostic.pt', map_location=device, weights_only=True)
    model.load_state_dict(saved['model_state'])
    selected_train = metrics(model, original, device)
    # First holdout image/model access occurs AFTER checkpoint selection is final.
    holdout = V2Dataset(held_rows, 384)
    selected_holdout = metrics(model, holdout, device)
    result = dict(scope='Same physical court; different recording held out in THIS run only',
        optimizer_steps=len(steps), selected_epoch=selected_epoch, selected_optimizer_steps=saved['optimizer_steps'],
        wall_seconds=time.monotonic()-started, optimizer_counters=counters, backbone_unchanged=True,
        decoder_updated=True, heatmap_mass_and_gradient_checks='PASS',
        train=dict(initial=initial, selected=selected_train), diagnostic_holdout=dict(selected=selected_holdout))
    write_json(out/'result.json', result); write_json(out/'optimizer_steps.json', steps)
    write_json(out/'augmentation_draws.json', augmentations)
    render(out, dict(train=original, diagnostic_holdout=holdout), result, model, device)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot([r['epoch'] for r in history], [r['batch_train_loss'] for r in history], label='Training batches (augmentation '+args.augmentation+')')
    ax.plot([0]+[r['epoch'] for r in history], [initial['total_loss']]+[r['unaugmented_train']['total_loss'] for r in history], label='Original training images')
    ax.scatter([selected_epoch], [selected_holdout['total_loss']], marker='x', s=90, label='Holdout: one final evaluation')
    ax.axvline(selected_epoch, color='gray', ls='--', label='Train-loss-selected checkpoint')
    ax.set(xlabel='Epoch', ylabel='Masked CE + 0.1 visibility BCE', title='Court A diagnostic; no holdout-based selection')
    ax.grid(alpha=.2); ax.legend(); fig.tight_layout(); fig.savefig(out/'loss_curves.png', dpi=160); plt.close(fig)
    changed = [p for p, h in protected.items() if digest(p) != h]
    write_json(out/'preservation.json', dict(changed=changed, passed=not changed))
    if changed: raise ValueError('Protected inputs/code changed')
    print('COMPLETE: '+str(out), flush=True)


if __name__ == '__main__':
    main()
