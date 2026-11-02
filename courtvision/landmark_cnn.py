"""Small experimental A/B/C/D heatmap CNN, independent of CourtVision inference.

Images are BGR uint8 arrays (OpenCV convention). All public coordinates are
native-image pixels. Missing coordinates are masked, never used as (0, 0).
"""
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset as TorchDataset

from .landmark_annotations import (digest_file, project_path, read_image, read_json,
                                  training_targets, validate_annotation)

IDS = ('A', 'B', 'C', 'D')


def letterbox(image, size):
    """Resize without stretching; retain exact rounded scales and pixel centers."""
    height, width = image.shape[:2]
    scale = min(size/width, size/height)
    rw, rh = max(1, round(width*scale)), max(1, round(height*scale))
    left, top = (size-rw)//2, (size-rh)//2
    resized = cv2.resize(image, (rw,rh), interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    canvas = np.full((size,size,3),114,np.uint8)
    canvas[top:top+rh,left:left+rw] = resized
    transform = dict(width=width,height=height,size=size,resized_width=rw,resized_height=rh,
                     left=left,top=top,scale_x=rw/width,scale_y=rh/height)
    return canvas, transform


def to_canvas(xy, transform):
    xy = np.asarray(xy,dtype=np.float32)
    scale = np.array([transform['scale_x'],transform['scale_y']])
    pad = np.array([transform['left'],transform['top']])
    return ((xy+.5)*scale-.5+pad).astype(np.float32)


def from_canvas(xy, transform):
    xy = np.asarray(xy,dtype=np.float32)
    scale = np.array([transform['scale_x'],transform['scale_y']])
    pad = np.array([transform['left'],transform['top']])
    return ((xy-pad+.5)/scale-.5).astype(np.float32)


def gaussian_targets(xy_canvas, coordinate_mask, input_size, heatmap_size, sigma=1.75):
    """Unit-mass Gaussians for observed points only; missing channels stay zero."""
    result = np.zeros((4,heatmap_size,heatmap_size),np.float32)
    yy, xx = np.mgrid[:heatmap_size,:heatmap_size]
    for k, valid in enumerate(coordinate_mask):
        if not valid:
            continue
        x,y = (np.asarray(xy_canvas[k])+.5)*(heatmap_size/input_size)-.5
        if not np.isfinite([x,y]).all():
            raise ValueError('An observed keypoint has invalid coordinates.')
        values = np.exp(-((xx-x)**2+(yy-y)**2)/(2*sigma**2))
        result[k] = values/max(float(values.sum()),1e-12)
    return result


def image_tensor(image):
    # The network is randomly initialized, so use a simple fixed RGB [-1, 1] scale.
    rgb = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2,0,1))).float()/127.5-1.


class LandmarkDataset(TorchDataset):
    """Cache small letterboxed images; retain the original masks and native sizes."""
    def __init__(self, records, size=192, augment=False, sigma=1.75):
        self.records, self.size, self.augment, self.sigma = records,size,augment,sigma
        self.samples = []
        for row in records:
            image_path, label_path = project_path(row['image_path']), project_path(row['label_path'])
            if digest_file(image_path)!=row['image_sha256'] or digest_file(label_path)!=row['label_sha256']:
                raise ValueError('Dataset changed after validation: '+row['image_id'])
            image = read_image(image_path)
            if image.shape[:2] != (row['height'],row['width']):
                raise ValueError('Native image dimensions disagree with manifest.')
            doc = read_json(label_path)
            validate_annotation(doc,doc['image'],doc['landmark_schema'])
            if tuple(row['targets']['ids'])!=IDS or training_targets(doc)!=row['targets']:
                raise ValueError('Annotation schema or targets disagree with manifest.')
            mask = np.asarray(row['targets']['coordinate_mask'],bool)
            # NaN is an internal missing-coordinate sentinel. gaussian_targets never reads it.
            xy = np.full((4,2),np.nan,np.float32)
            for k, point in enumerate(doc['landmarks']):
                if mask[k]:
                    xy[k] = point['xy']
            canvas, transform = letterbox(image,size)
            self.samples.append(dict(image=canvas, transform=transform, xy=xy,
                heatmaps=gaussian_targets(to_canvas(xy,transform),mask,size,size//2,sigma),
                coordinate_mask=mask,visibility_target=np.asarray(row['targets']['visibility_target'],np.float32),
                visibility_mask=np.asarray(row['targets']['visibility_mask'],bool)))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        sample = self.samples[index]
        im = sample['image'].copy()
        if self.augment:
            # Photometric changes preserve pixel coordinates and landmark identity.
            im = np.clip(im.astype(np.float32)*random.uniform(.85,1.15)+random.uniform(-12,12),0,255).astype(np.uint8)
            if random.random()<.2:
                im = cv2.GaussianBlur(im,(3,3),random.uniform(.1,.7))
        return dict(image=image_tensor(im),heatmaps=torch.from_numpy(sample['heatmaps']),
            coordinate_mask=torch.from_numpy(sample['coordinate_mask']),
            visibility_target=torch.from_numpy(sample['visibility_target']),
            visibility_mask=torch.from_numpy(sample['visibility_mask']),index=index)


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(nn.Conv2d(in_channels,out_channels,3,padding=1,bias=False),
            nn.GroupNorm(4,out_channels),nn.ReLU(inplace=True),
            nn.Conv2d(out_channels,out_channels,3,padding=1,bias=False),
            nn.GroupNorm(4,out_channels),nn.ReLU(inplace=True))


class LandmarkUNet(nn.Module):
    """Three U-Net skips, half-resolution heatmaps, global visibility logits."""
    def __init__(self, base_channels=12):
        super().__init__()
        if base_channels%4:
            raise ValueError('base_channels must be divisible by four for GroupNorm.')
        b = base_channels
        self.stem = nn.Sequential(nn.Conv2d(3,b,3,stride=2,padding=1),nn.ReLU(inplace=True))
        self.enc1, self.enc2, self.enc3 = ConvBlock(b,b),ConvBlock(b,b*2),ConvBlock(b*2,b*4)
        self.bridge = ConvBlock(b*4,b*8)
        self.dec3, self.dec2, self.dec1 = ConvBlock(b*12,b*4),ConvBlock(b*6,b*2),ConvBlock(b*3,b)
        self.heatmap_head = nn.Conv2d(b,4,1)
        self.visibility_head = nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(b*8,4))

    def forward(self, image):
        x1 = self.enc1(self.stem(image))
        x2 = self.enc2(F.max_pool2d(x1,2))
        x3 = self.enc3(F.max_pool2d(x2,2))
        bridge = self.bridge(F.max_pool2d(x3,2))
        up = lambda x,skip: torch.cat([F.interpolate(x,size=skip.shape[-2:],mode='nearest'),skip],dim=1)
        x = self.dec3(up(bridge,x3))
        x = self.dec2(up(x,x2))
        x = self.dec1(up(x,x1))
        return self.heatmap_head(x),self.visibility_head(bridge)


def masked_losses(heatmap_logits, visibility_logits, batch, negative_weight=1.):
    """Spatial cross-entropy avoids the all-background solution of sparse MSE.

    Both sums have clamped denominators; an all-missing batch yields exact zero
    loss/gradient for that task. Visibility negatives never receive heatmap loss.
    """
    target = batch['heatmaps'].flatten(2)
    log_probability = F.log_softmax(heatmap_logits.flatten(2),dim=-1)
    coordinate_mask = batch['coordinate_mask'].to(log_probability.dtype)
    heatmap_loss = (-(target*log_probability).sum(-1)*coordinate_mask).sum()/coordinate_mask.sum().clamp_min(1)
    visible = batch['visibility_target']
    visibility_mask = batch['visibility_mask'].to(visibility_logits.dtype)
    weights = torch.where(visible>0,1.,float(negative_weight))*visibility_mask
    point_loss = F.binary_cross_entropy_with_logits(visibility_logits,visible,reduction='none')
    visibility_loss = (point_loss*weights).sum()/weights.sum().clamp_min(1)
    return heatmap_loss,visibility_loss


def decode_predictions(heatmap_logits, visibility_logits, transforms, threshold=.5):
    """Return raw candidates even when hidden, avoiding optimistic error metrics."""
    probability = heatmap_logits.detach().float().flatten(2).softmax(-1)
    n,k,length = probability.shape
    height,width = heatmap_logits.shape[-2:]
    peaks, indexes = probability.max(-1)
    entropy = -(probability*probability.clamp_min(1e-12).log()).sum(-1)/np.log(length)
    visibility = visibility_logits.detach().sigmoid().cpu().numpy()
    probability = probability.reshape(n,k,height,width).cpu().numpy()
    indexes, peaks, entropy = indexes.cpu().numpy(),peaks.cpu().numpy(),entropy.cpu().numpy()
    decoded = []
    for i, transform in enumerate(transforms):
        points = {}
        for j, name in enumerate(IDS):
            y,x = divmod(int(indexes[i,j]),width)
            # Local 3x3 expectation gives subcell precision without averaging remote peaks.
            y0,y1,x0,x1 = max(0,y-1),min(height,y+2),max(0,x-1),min(width,x+2)
            patch = probability[i,j,y0:y1,x0:x1]
            yy,xx = np.mgrid[y0:y1,x0:x1]
            mass = max(float(patch.sum()),1e-12)
            hx,hy = float((patch*xx).sum()/mass),float((patch*yy).sum()/mass)
            canvas_xy = [(hx+.5)*transform['size']/width-.5,(hy+.5)*transform['size']/height-.5]
            xy = from_canvas(canvas_xy,transform).tolist()
            inside = 0<=xy[0]<transform['width'] and 0<=xy[1]<transform['height']
            is_visible = bool(visibility[i,j]>=threshold and inside)
            points[name] = dict(xy=xy if is_visible else None,candidate_xy=xy,
                visible=is_visible,visibility_probability=float(visibility[i,j]),in_image=bool(inside),
                heatmap_peak_probability=float(peaks[i,j]),heatmap_normalized_entropy=float(entropy[i,j]))
        decoded.append(points)
    return decoded


class LandmarkPredictor:
    """Usage: predictor(image_bgr) -> named pixel candidates and visibility scores.

    Scores are uncalibrated diagnostics, not probabilities of correct calibration.
    No homography is fitted and no missing location is filled from court geometry.
    """
    def __init__(self, checkpoint, device=None):
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        saved = torch.load(project_path(checkpoint),map_location='cpu',weights_only=True)
        self.config = saved['config']
        self.schema = saved['schema']
        if tuple(p['id'] for p in self.schema['landmarks']) != IDS:
            raise ValueError('Checkpoint does not use the four A/B/C/D landmark identities.')
        self.model = LandmarkUNet(self.config['base_channels']).to(self.device)
        self.model.load_state_dict(saved['model_state'])
        self.model.eval()

    @torch.inference_mode()
    def __call__(self, image):
        if isinstance(image,(str,Path)):
            image = read_image(project_path(image))
        if not isinstance(image,np.ndarray) or image.ndim!=3 or image.shape[2]!=3 or image.dtype!=np.uint8:
            raise ValueError('Expected a BGR uint8 image or readable image path.')
        canvas, transform = letterbox(image,self.config['input_size'])
        logits, visibility = self.model(image_tensor(canvas).unsqueeze(0).to(self.device))
        return decode_predictions(logits,visibility,[transform],self.config['visibility_threshold'])[0]
