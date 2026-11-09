"""Prepare a reproducible four-paint-corner baseline without changing datasets.

Reuse the isolated v2 learner. Preparation and smoke checks never optimize a
model, write trained weights, or read held-out images. Training is a separate,
explicit command and retains the existing readiness gates.
"""
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .core import ROOT, DATA, digest, path, read_json, write_json
from .learning import ROLES, collect, readiness, V2Dataset, train, evaluate
from .workflow_policy import POLICY_PATH, require_active
from .augmentation import configuration as augmentation_configuration
from courtvision.landmark_transfer import ResNet18Heatmaps, official_weights_path

DEFAULT_REGISTRY = DATA / 'batches/phase3b_five_videos_20261109/learning_registry.json'
CONFIG = dict(seed=42, epochs=40, patience=8, size=384)
CODE_PATHS = (
    'courtvision/court_registration_v2/phase4.py',
    'courtvision/court_registration_v2/learning.py',
    'courtvision/court_registration_v2/core.py',
    'courtvision/court_registration_v2/workflow_policy.py',
    'courtvision/landmark_transfer.py', 'courtvision/landmark_cnn.py',
    'courtvision/court_registration_v2/augmentation.py', 'courtvision/landmark_augmentation.py',
)


def validate_development_index(registry, records):
    """Check actual rows, not stale image-role strings or an asserted split."""
    groups = {g['court_group_id']: g for g in registry['groups']}
    group_splits, image_splits, recording_splits = {}, {}, {}
    seen_ids = set()
    for row in records:
        require_active(row, 'Phase 4 preparation')
        group = groups[row['court_group']]
        require_active(group, 'Phase 4 preparation')
        split = row['split']
        if split not in ('train', 'validation') or split != group['split']:
            raise ValueError('Only assigned development splits are permitted')
        if row['image_id'] in seen_ids:
            raise ValueError('Duplicate image ID in development index')
        seen_ids.add(row['image_id'])
        for alias in [row['court_group']] + group.get('physical_aliases', []):
            old = group_splits.setdefault(alias, split)
            if old != split:
                raise ValueError('Physical court/alias crosses splits')
        old = image_splits.setdefault(row['image_sha256'], split)
        if old != split:
            raise ValueError('Duplicate image crosses splits')
        # Recording IDs can be generic filenames; the source digest is stronger.
        for key in (row.get('source_video_sha256'), group.get('source_sha256')):
            if key and recording_splits.setdefault(key, split) != split:
                raise ValueError('Same recording crosses splits')
        target = row['targets']
        if target['ids'] != list(ROLES) or not target['review_ready']:
            raise ValueError('Unreviewed or wrong landmark schema')
        if any(len(target[key]) != 4 for key in ('xy', 'coordinate_mask', 'states')):
            raise ValueError('Exactly four landmark channels are required')
        for xy, valid, state in zip(target['xy'], target['coordinate_mask'], target['states']):
            if valid and (state != 'visible' or xy is None or not np.isfinite(xy).all()):
                raise ValueError('Coordinate loss requires a confirmed visible point')
            if not valid and xy is not None:
                raise ValueError('Masked coordinates must remain null')


def summary(records):
    result = {}
    for split in ('train', 'validation'):
        rows = [r for r in records if r['split'] == split]
        result[split] = dict(
            images=len(rows), complete_four_images=sum(all(r['targets']['coordinate_mask']) for r in rows),
            coordinate_targets=sum(sum(r['targets']['coordinate_mask']) for r in rows),
            court_groups=dict(Counter(r['court_group'] for r in rows)),
            visible_per_role={role: sum(r['targets']['coordinate_mask'][i] for r in rows)
                              for i, role in enumerate(ROLES)},
            visibility_negative_targets=sum(sum(m and y == 0 for m, y in zip(
                r['targets']['visibility_mask'], r['targets']['visibility_target'])) for r in rows))
    return result


def output_directory(value):
    destination = path(value)
    if not destination.is_relative_to(ROOT / 'outputs'):
        raise ValueError('Phase 4 artifacts must be under project outputs/, never data/')
    if destination.exists():
        raise FileExistsError('Choose a new output directory; never overwrite a bundle/run')
    return destination


def prepare(output, registry_path=DEFAULT_REGISTRY, *, augmentation=None):
    destination = output_directory(output)
    registry_path = path(registry_path)
    registry = read_json(registry_path)
    records, issues = collect(registry)
    for row in records:
        doc = read_json(row['annotation_path'])
        row.update(recording_id=doc['image']['recording_id'],
                   frame_index=doc['image'].get('frame_index'),
                   camera_angle_id=doc['image'].get('camera_angle_id'),
                   source_video_sha256=doc['image'].get('source', {}).get('video_sha256'),
                   orientation=doc['orientation'])
    validate_development_index(registry, records)
    inputs = {str(registry_path): digest(registry_path), str(POLICY_PATH): digest(POLICY_PATH)}
    for row in records:
        for key in ('image_path', 'annotation_path'):
            inputs[str(path(row[key]))] = digest(row[key])
    weights = official_weights_path()  # local verified cache only; no download
    config = dict(**CONFIG, model_ids=list(ROLES), architecture='ImageNet ResNet18 + multiscale skip decoder',
                  weights='ResNet18_Weights.IMAGENET1K_V1', weights_sha256=digest(weights),
                  frozen_backbone=True, decoder_channels=16, output_heatmap_size=192,
                  augmentation=augmentation_configuration(augmentation), coordinate_loss='masked spatial Gaussian cross-entropy',
                  visibility_loss_weight=0.1, visibility_reliable=False,
                  optimizer='AdamW', learning_rate=1e-3, weight_decay=1e-4, batch_size=2,
                  selection='validation PCK@5%, then lower diagonal-normalized NME',
                  training_started=False, held_out_access=False)
    prepared = dict(dataset=summary(records), readiness=readiness(registry, records),
                    excluded_pending_images=issues, optimizer_steps=0, trained_checkpoint_written=False,
                    test_images_loaded=0, coordinate_usable_is_not_usage_clearance=True,
                    note='Reference-only snapshot: source data/annotations are not copied or modified.')
    destination.mkdir(parents=True)
    write_json(destination / 'registry_snapshot.json', registry)
    write_json(destination / 'development_index.json', records)
    write_json(destination / 'config.json', config)
    write_json(destination / 'preparation.json', prepared)
    lock = dict(inputs=inputs, pretrained_weights=dict(path=str(weights), sha256=digest(weights)),
                code={p: digest(p) for p in CODE_PATHS},
                bundle={p.name: digest(p) for p in destination.glob('*.json')})
    write_json(destination / 'lock.json', lock)
    return prepared


def check_bundle(bundle):
    bundle = path(bundle)
    lock = read_json(bundle / 'lock.json')
    for name, sha in lock['bundle'].items():
        if digest(bundle / name) != sha:
            raise ValueError('Prepared bundle changed; prepare a new snapshot: ' + name)
    for name, sha in {**lock['inputs'], **lock['code']}.items():
        if digest(name) != sha:
            raise ValueError('Frozen input/code changed; prepare a new snapshot: ' + name)
    if digest(lock['pretrained_weights']['path']) != lock['pretrained_weights']['sha256']:
        raise ValueError('Pretrained weights changed')
    registry = read_json(bundle / 'registry_snapshot.json')
    records = read_json(bundle / 'development_index.json')
    validate_development_index(registry, records)
    # Also reject newly conflicting reviewed aliases; comparison excludes provenance additions.
    current, _ = collect(registry)
    projected = [{key: row[key] for key in current[0]} for row in records] if current else []
    if current != projected or len(current) != len(records):
        raise ValueError('Reviewed selection changed; prepare a new snapshot')
    return registry, records, read_json(bundle / 'config.json')


def smoke(bundle):
    """Target/transform and blank-input architecture check; NO optimization."""
    _, records, config = check_bundle(bundle)
    torch.set_num_threads(4)
    torch.manual_seed(config['seed'])
    dataset = V2Dataset(records, config['size'])
    model = ResNet18Heatmaps(config['decoder_channels'], initialize_pretrained=True).eval()
    with torch.inference_mode():
        features = model.encode(torch.zeros(1, 3, config['size'], config['size']))
        heat, visibility = model(features)
    if list(heat.shape) != [1, 4, 192, 192] or not torch.isfinite(heat).all():
        raise ValueError('Invalid heatmap output')
    if any(p.requires_grad for p in model.backbone.parameters()):
        raise ValueError('Backbone unexpectedly unfrozen')
    for sample in dataset:
        masked = ~sample['coordinate_mask']
        if torch.count_nonzero(sample['heatmaps'][masked]):
            raise ValueError('Masked landmarks have nonzero heatmap targets')
    return dict(reviewed_samples_loaded=len(dataset), feature_shapes=[list(f.shape) for f in features],
                heatmap_shape=list(heat.shape), auxiliary_visibility_shape=list(visibility.shape),
                pretrained_sha256=config['weights_sha256'], backbone_frozen=True,
                torch_version=torch.__version__, cuda_available=torch.cuda.is_available(),
                optimizer_steps=0, trained_checkpoint_written=False, test_images_loaded=0,
                note='Blank-input forward only, not prediction evaluation. Reviewed images loaded only to check targets.')


def run_training(bundle, output):
    """Future explicit run; reuse the original learner and its readiness gates."""
    registry, records, config = check_bundle(bundle)
    ready = readiness(registry, records)
    if not ready['can_train']:
        raise ValueError('NOT STARTED: ' + '; '.join(ready['blockers']))
    destination = output_directory(output)
    train(registry, destination, **{key: config[key] for key in CONFIG}, augmentation=config.get('augmentation'))
    saved = torch.load(destination / 'best.pt', map_location='cpu', weights_only=True)
    model = ResNet18Heatmaps(config['decoder_channels'], initialize_pretrained=False)
    model.load_state_dict(saved['model_state'], strict=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device).eval()
    for split in ('train', 'validation'):
        dataset = V2Dataset([r for r in records if r['split'] == split], config['size'])
        write_json(destination / (split + '_final_metrics.json'), evaluate(model, dataset, device))
    write_json(destination / 'phase4_bundle_reference.json', dict(bundle=str(path(bundle)),
               lock_sha256=digest(path(bundle) / 'lock.json'), test_images_loaded=0))


def validate_run(bundle, run, output):
    """Re-evaluate only the frozen validation split from an official run."""
    registry, records, config = check_bundle(bundle)
    ready = readiness(registry, records)
    if not ready['can_train']:
        raise ValueError('NOT STARTED: ' + '; '.join(ready['blockers']))
    run = path(run)
    reference = read_json(run / 'phase4_bundle_reference.json')
    if reference['lock_sha256'] != digest(path(bundle) / 'lock.json'):
        raise ValueError('Run does not belong to this preparation bundle')
    destination = output_directory(output)
    saved = torch.load(run / 'best.pt', map_location='cpu', weights_only=True)
    if saved['config']['model_ids'] != list(ROLES) or saved['config']['input_size'] != config['size']:
        raise ValueError('Checkpoint schema/preprocessing mismatch')
    model = ResNet18Heatmaps(config['decoder_channels'], initialize_pretrained=False)
    model.load_state_dict(saved['model_state'], strict=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device).eval()
    dataset = V2Dataset([r for r in records if r['split'] == 'validation'], config['size'])
    metrics = evaluate(model, dataset, device)
    destination.mkdir(parents=True)
    write_json(destination / 'validation_metrics.json', metrics)
    write_json(destination / 'provenance.json', dict(bundle=str(path(bundle)), run=str(run),
        lock_sha256=reference['lock_sha256'], checkpoint_sha256=digest(run/'best.pt'),
        augmentation=False, optimizer_steps=0, test_images_loaded=0))
    return metrics
