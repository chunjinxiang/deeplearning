"""Isolated ImageNet ResNet18 landmark experiment; no pipeline integration."""
from pathlib import Path
import hashlib

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18, ResNet18_Weights

from .landmark_annotations import digest_file, project_path, read_image
from .landmark_cnn import (LandmarkDataset, ConvBlock, letterbox, image_tensor,
                           decode_predictions, LandmarkUNet)

IMAGENET_MEAN = (.485, .456, .406)
IMAGENET_STD = (.229, .224, .225)


def imagenet_normalize(rgb_minus_one_to_one):
    """Only change channel normalization, preserving validated image geometry."""
    value = (rgb_minus_one_to_one + 1.) / 2.
    mean = value.new_tensor(IMAGENET_MEAN).reshape(3, 1, 1)
    std = value.new_tensor(IMAGENET_STD).reshape(3, 1, 1)
    return (value-mean)/std


class TransferDataset(LandmarkDataset):
    def __init__(self, records, size=192, sigma=1.75):
        super().__init__(records, size=size, augment=False, sigma=sigma)

    def __getitem__(self, index):
        batch = super().__getitem__(index)
        batch['image'] = imagenet_normalize(batch['image'])
        return batch


def official_weights_path():
    """Require the official cached artifact; never silently use random weights."""
    weights = ResNet18_Weights.IMAGENET1K_V1
    path = Path(torch.hub.get_dir())/'checkpoints'/Path(weights.url).name
    if not path.is_file():
        raise FileNotFoundError(f'Official ImageNet weights required: {weights.url}; cache at {path}')
    if not digest_file(path).startswith('f37072fd'):
        raise ValueError('Cached ResNet18 weights fail the official filename SHA256 prefix.')
    return path


def state_fingerprint(module):
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class ResNet18Heatmaps(nn.Module):
    """Pretrained multiscale encoder plus a small 16-channel spatial decoder.

    The classifier/global pooling is removed. Five feature maps (1/2 to 1/32
    resolution) feed a top-down decoder, producing four half-resolution heatmaps.
    A separate new visibility head is experimental and not confidence calibrated.
    """
    def __init__(self, decoder_channels=16, *, initialize_pretrained=True):
        super().__init__()
        if decoder_channels % 4:
            raise ValueError('Decoder width must be divisible by four.')
        if initialize_pretrained:
            official_weights_path()
        self.backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if initialize_pretrained else None)
        self.backbone.fc = nn.Identity()
        self.backbone.avgpool = nn.Identity()
        self.lateral = nn.ModuleList(nn.Conv2d(c,decoder_channels,1) for c in (64,64,128,256,512))
        self.refine = nn.ModuleList(ConvBlock(decoder_channels,decoder_channels) for _ in range(5))
        self.heatmap_head = nn.Conv2d(decoder_channels,4,1)
        self.visibility_head = nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(512,4))
        self.finetune_last = False
        self.set_stage('frozen')

    def set_stage(self, stage):
        if stage not in ('frozen','layer4'):
            raise ValueError('Only frozen or layer4 fine-tuning is supported.')
        self.finetune_last = stage=='layer4'
        self.backbone.requires_grad_(False)
        if self.finetune_last:
            self.backbone.layer4.requires_grad_(True)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        if self.finetune_last and mode:
            self.backbone.layer4.train()
            # Tiny batches: preserve ImageNet running statistics even in layer4.
            for module in self.backbone.modules():
                if isinstance(module,nn.BatchNorm2d):
                    module.eval()
        return self

    def encode(self, image):
        b = self.backbone
        x0 = b.relu(b.bn1(b.conv1(image)))
        x1 = b.layer1(b.maxpool(x0))
        x2 = b.layer2(x1)
        x3 = b.layer3(x2)
        x4 = b.layer4(x3)
        return [x0,x1,x2,x3,x4]

    def decode(self, features):
        x = self.refine[4](self.lateral[4](features[4]))
        for level in range(3,-1,-1):
            x = F.interpolate(x,size=features[level].shape[-2:],mode='nearest')
            x = self.refine[level](x+self.lateral[level](features[level]))
        return self.heatmap_head(x), self.visibility_head(features[-1])

    def forward(self, image_or_features):
        if isinstance(image_or_features,(tuple,list)):
            device = self.heatmap_head.weight.device
            features = [f.to(device) for f in image_or_features]
            if self.finetune_last:
                # Cached layer4 is stale after fine-tuning. Recompute from the
                # unchanged layer3 features, retaining layer4 gradients.
                features[-1] = self.backbone.layer4(features[-2])
        else:
            features = self.encode(image_or_features)
        return self.decode(features)


class CachedFeatures(torch.utils.data.Dataset):
    """Reuse deterministic frozen features; labels/transforms remain unchanged."""
    def __init__(self, dataset, features):
        self.original = dataset
        self.records, self.samples = dataset.records, dataset.samples
        self.features = features

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        item = self.original[index]
        item['image'] = [f[index] for f in self.features]
        return item


@torch.no_grad()
def cache_features(model, dataset, device, batch_size=6):
    if model.finetune_last:
        raise ValueError('Build cache with the fully frozen pretrained backbone.')
    model.eval()
    values = [[] for _ in range(5)]
    for batch in torch.utils.data.DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=0):
        for level,feature in enumerate(model.encode(batch['image'].to(device))):
            values[level].append(feature.detach().cpu())
    return CachedFeatures(dataset,[torch.cat(chunks) for chunks in values])


class TransferPredictor:
    """Native-pixel inference for these experimental checkpoints only."""
    def __init__(self, checkpoint, device=None):
        saved = torch.load(project_path(checkpoint),map_location='cpu',weights_only=True)
        self.config = saved['config']
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        if saved['model_kind']=='resnet18':
            # Checkpoint restoration supplies all trained/pretrained tensors.
            self.model = ResNet18Heatmaps(self.config['decoder_channels'],initialize_pretrained=False)
        else:
            self.model = LandmarkUNet(self.config['base_channels'])
        self.model.load_state_dict(saved['model_state'],strict=True)
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def __call__(self, image):
        if isinstance(image,(str,Path)):
            image = read_image(project_path(image))
        canvas,transform = letterbox(image,self.config['input_size'])
        tensor = imagenet_normalize(image_tensor(canvas)).unsqueeze(0).to(self.device)
        heatmaps,visibility = self.model(tensor)
        return decode_predictions(heatmaps,visibility,[transform],self.config['visibility_threshold'])[0]
