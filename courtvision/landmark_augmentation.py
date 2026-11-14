"""Conservative TRAIN-only augmentation for the isolated landmark experiment.

The V1 model, inference preprocessing, decoder and losses are reused unchanged.
Geometry is applied to the cached letterbox content at its available resolution.
An augmentation crop is missing supervision, never a new visibility-negative.
"""
import random

import cv2
import numpy as np
import torch

from .landmark_cnn import LandmarkDataset, gaussian_targets, image_tensor, to_canvas


def validate_geometry(config):
    required = {'translation_fraction', 'scale_min', 'scale_max'}
    if set(config) != required:
        raise ValueError('Geometry requires only translation_fraction, scale_min and scale_max.')
    if not (0 <= config['translation_fraction'] <= .05 and
            .9 <= config['scale_min'] <= 1 <= config['scale_max'] <= 1.1):
        raise ValueError('V2 permits only translation <=5% and scale within 0.9-1.1.')


def geometric_sample(sample, scale, dx_fraction, dy_fraction, sigma=1.75):
    """Transform image and all named points about the native-image center.

    Fractions refer to native width/height, not to the padded square. The affine
    warp is conjugated through the exact V1 letterbox transform. Content stays
    in the same resized-image viewport, so validation's padding convention is
    unchanged. Native coordinates are used to decide whether a point was cropped.
    The cached sample is never modified.
    """
    if not (np.isfinite([scale,dx_fraction,dy_fraction]).all() and
            .9 <= scale <= 1.1 and abs(dx_fraction) <= .05 and abs(dy_fraction) <= .05):
        raise ValueError('Transform exceeds conservative V2 bounds.')
    t = sample['transform']
    wh = np.array([t['width'],t['height']],dtype=np.float64)
    native_center = (wh-1)/2
    native_xy = (sample['xy'].astype(np.float64)-native_center)*scale+native_center
    native_xy += np.array([dx_fraction,dy_fraction])*wh
    xy_canvas = to_canvas(native_xy,t)
    inside = np.isfinite(native_xy).all(1) & (native_xy>=0).all(1) & (native_xy<wh).all(1)
    cropped = sample['coordinate_mask'] & ~inside
    coordinate_mask = sample['coordinate_mask'].copy() & inside
    visibility_mask = sample['visibility_mask'].copy()
    visibility_mask[cropped] = False
    # Preserve known labels verbatim. Cropped positives stay 1 but have zero loss.
    visibility_target = sample['visibility_target'].copy()
    rw,rh,left,top = (t[k] for k in ('resized_width','resized_height','left','top'))
    center = np.array([left+(rw-1)/2,top+(rh-1)/2])
    shift = (1-scale)*center+np.array([dx_fraction*rw,dy_fraction*rh])
    matrix = np.array([[scale,0,shift[0]],[0,scale,shift[1]]],np.float64)
    image = cv2.warpAffine(sample['image'],matrix,(t['size'],t['size']),
        flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(114,114,114))
    # Do not expose scaled content in the original letterbox padding.
    image[:top] = 114
    image[top+rh:] = 114
    image[:,:left] = 114
    image[:,left+rw:] = 114
    heatmaps = gaussian_targets(xy_canvas,coordinate_mask,t['size'],t['size']//2,sigma)
    return dict(image=image,xy_native=native_xy,xy_canvas=xy_canvas,matrix=matrix,
        coordinate_mask=coordinate_mask,visibility_mask=visibility_mask,
        visibility_target=visibility_target,heatmaps=heatmaps,cropped=cropped)


class AugmentedLandmarkDataset(LandmarkDataset):
    def __init__(self, records, size=192, augment=True, sigma=1.75, *, geometry, seed):
        validate_geometry(geometry)
        if augment and any(r.get('split')!='train' for r in records):
            raise ValueError('V2 augmentation can only use training-manifest records.')
        super().__init__(records,size,augment,sigma)
        self.geometry = dict(geometry)
        # Spatial draws do not consume the V1 photometric/global RNG stream.
        self.geometry_rng = random.Random(int(seed)^0x43564C32)
        self.augmentation_stats = dict(images=0,original_visible=0,retained_visible=0,
            crop_masked=0,crop_masked_by_id=[0,0,0,0],genuine_negative_exposures=0,
            synthetic_negative_labels=0)

    def __getitem__(self, index):
        if not self.augment:
            return super().__getitem__(index)
        if self.records[index].get('split')!='train':
            raise ValueError('Cannot enable augmentation on validation/test records.')
        g,rng = self.geometry,self.geometry_rng
        scale = rng.uniform(g['scale_min'],g['scale_max'])
        dx = rng.uniform(-g['translation_fraction'],g['translation_fraction'])
        dy = rng.uniform(-g['translation_fraction'],g['translation_fraction'])
        sample = self.samples[index]
        augmented = geometric_sample(sample,scale,dx,dy,self.sigma)
        im = augmented['image']
        # Identical ranges and draw order to V1. Existing mild blur is retained;
        # translation/scale are the only new augmentation factors.
        im = np.clip(im.astype(np.float32)*random.uniform(.85,1.15)+random.uniform(-12,12),0,255).astype(np.uint8)
        if random.random()<.2:
            im = cv2.GaussianBlur(im,(3,3),random.uniform(.1,.7))
        stats = self.augmentation_stats
        stats['images'] += 1
        stats['original_visible'] += int(sample['coordinate_mask'].sum())
        stats['retained_visible'] += int(augmented['coordinate_mask'].sum())
        stats['crop_masked'] += int(augmented['cropped'].sum())
        stats['crop_masked_by_id'] = (np.array(stats['crop_masked_by_id'])+augmented['cropped']).tolist()
        stats['genuine_negative_exposures'] += int((augmented['visibility_mask'] & (augmented['visibility_target']==0)).sum())
        return dict(image=image_tensor(im),heatmaps=torch.from_numpy(augmented['heatmaps']),
            coordinate_mask=torch.from_numpy(augmented['coordinate_mask']),
            visibility_target=torch.from_numpy(augmented['visibility_target']),
            visibility_mask=torch.from_numpy(augmented['visibility_mask']),index=index)
