"""Phase 4B: deterministic, training-only image/coordinate augmentation.

Reuse the tested native-to-letterbox affine geometry and Gaussian targets.
No source label changes, channel permutations, inferred negatives or flips.
Draws depend on seed/epoch/image ID, not DataLoader order or worker scheduling.
"""
import hashlib

import numpy as np
import torch

from .core import read_image
from .learning import V2Dataset
from courtvision.landmark_augmentation import geometric_sample
from courtvision.landmark_cnn import letterbox, image_tensor
from courtvision.landmark_transfer import imagenet_normalize

DEFAULT = dict(enabled=True, translation_fraction=.03, scale_min=.95,
               scale_max=1.05, brightness_fraction=.08, contrast_fraction=.08)


def configuration(value=None):
    """No configuration means disabled, preserving memorization and old callers."""
    if value is None or value == 'none':
        return dict(DEFAULT, enabled=False)
    if not isinstance(value, dict) or set(value) - set(DEFAULT):
        raise ValueError('Unsupported augmentation options; flips/rotations are not available')
    config = dict(DEFAULT, **value)
    if not isinstance(config['enabled'], bool):
        raise ValueError('enabled must be boolean')
    for key in set(DEFAULT) - {'enabled'}:
        if isinstance(config[key], bool) or not np.isfinite(config[key]):
            raise ValueError('Augmentation ranges must be finite numbers')
    if not (0 <= config['translation_fraction'] <= .03 and
            .95 <= config['scale_min'] <= 1 <= config['scale_max'] <= 1.05 and
            0 <= config['brightness_fraction'] <= .08 and
            0 <= config['contrast_fraction'] <= .08):
        raise ValueError('Phase 4B permits translation <=3%, scale 0.95-1.05 and photometric <=8%')
    return config


def draw(config, seed, epoch, image_id):
    """One reproducible transform per training image per epoch."""
    config = configuration(config)
    if seed < 0 or epoch < 0:
        raise ValueError('seed and epoch must be nonnegative')
    identity = hashlib.sha256(str(image_id).encode('utf-8')).digest()
    words = np.frombuffer(identity[:16], dtype='<u4').tolist()
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(epoch), *words]))
    return dict(scale=float(rng.uniform(config['scale_min'], config['scale_max'])),
                dx_fraction=float(rng.uniform(-config['translation_fraction'], config['translation_fraction'])),
                dy_fraction=float(rng.uniform(-config['translation_fraction'], config['translation_fraction'])),
                brightness=float(rng.uniform(1-config['brightness_fraction'], 1+config['brightness_fraction'])),
                contrast=float(rng.uniform(1-config['contrast_fraction'], 1+config['contrast_fraction'])))


def augment_sample(sample, parameters):
    """Native-centered uniform affine, then contrast/brightness on image content.

    Geometry runs on the cached letterbox canvas, conjugated through its exact
    half-pixel transform. This avoids decoding native frames each epoch. A point
    leaving the native viewport loses both coordinate and visibility supervision;
    its original positive visibility target remains 1, with zero loss weight.
    """
    p = parameters
    if set(p) != {'scale', 'dx_fraction', 'dy_fraction', 'brightness', 'contrast'}:
        raise ValueError('Exactly the five supported augmentation parameters are required')
    if not np.isfinite(list(p.values())).all() or not (
            .95 <= p['scale'] <= 1.05 and abs(p['dx_fraction']) <= .03 and
            abs(p['dy_fraction']) <= .03 and .92 <= p['brightness'] <= 1.08 and
            .92 <= p['contrast'] <= 1.08):
        raise ValueError('Transform exceeds Phase 4B conservative bounds')
    result = geometric_sample(sample, p['scale'], p['dx_fraction'], p['dy_fraction'])
    t = sample['transform']
    x, y, w, h = (t[k] for k in ('left', 'top', 'resized_width', 'resized_height'))
    if p['contrast'] != 1 or p['brightness'] != 1:
        roi = result['image'][y:y+h, x:x+w].astype(np.float32)
        # Scalar luminance mean: preserve relative color, not independent RGB offsets.
        mean = float((roi[..., 0]*.114 + roi[..., 1]*.587 + roi[..., 2]*.299).mean())
        roi = ((roi-mean)*p['contrast']+mean)*p['brightness']
        result['image'][y:y+h, x:x+w] = np.clip(np.rint(roi), 0, 255).astype(np.uint8)
    result['parameters'] = dict(p)
    return result


class AugmentedV2Dataset(V2Dataset):
    def __init__(self, records, size=384, *, augmentation=None, seed=42):
        self.augmentation = configuration(augmentation)
        self.augment = self.augmentation['enabled']
        self.seed, self.epoch = int(seed), 0
        if self.seed < 0:
            raise ValueError('seed must be nonnegative')
        if self.augment and any(r.get('split') != 'train' for r in records):
            raise ValueError('Random augmentation requires training records only')
        super().__init__(records, size)
        self.raw_samples = []
        if self.augment:
            for row, sample in zip(records, self.samples):
                canvas, transform = letterbox(read_image(row['image_path']), size)
                target = row['targets']
                self.raw_samples.append(dict(image=canvas, transform=transform,
                    xy=np.asarray([p if p is not None else [np.nan, np.nan] for p in target['xy']], np.float32),
                    coordinate_mask=np.asarray(target['coordinate_mask'], bool),
                    visibility_mask=np.asarray(target['visibility_mask'], bool),
                    visibility_target=np.asarray(target['visibility_target'], np.float32)))

    def set_epoch(self, epoch):
        if not isinstance(epoch, int) or epoch < 0:
            raise ValueError('epoch must be a nonnegative integer')
        self.epoch = epoch

    def preview(self, index):
        """Unnormalized image, transformed coordinates and masks for visual QA."""
        if not self.augment or self.records[index].get('split') != 'train':
            raise ValueError('Augmentation preview requires an enabled training sample')
        p = draw(self.augmentation, self.seed, self.epoch, self.records[index]['image_id'])
        return augment_sample(self.raw_samples[index], p)

    def __getitem__(self, index):
        if not self.augment:
            return super().__getitem__(index)
        a = self.preview(index)
        return dict(image=imagenet_normalize(image_tensor(a['image'])),
                    heatmaps=torch.from_numpy(a['heatmaps']),
                    coordinate_mask=torch.from_numpy(a['coordinate_mask']),
                    visibility_target=torch.from_numpy(a['visibility_target']),
                    visibility_mask=torch.from_numpy(a['visibility_mask']))
