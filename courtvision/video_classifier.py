"""Learned shot outcome models. Label order here is 0=missed, 1=made.

Unlike the trajectory models, these models consume visual features from video.
No ball/rim crossing rules, shot IDs, filenames or ground-truth labels are inputs.
"""
import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

LABEL_ORDER = ["missed", "made"]


def sample_video(path, frames=32, image_size=224, mask_bottom_fraction=0.0):
    """Read frames in time order and preserve aspect ratio with letterboxing.

    A fixed optional bottom mask can exclude a broadcast score strip. It does
    not decide an outcome. The same preprocessing must be used at inference.
    Raise on decode failures rather than silently substituting black frames.
    """
    if frames < 2 or image_size < 32 or not 0 <= mask_bottom_fraction < .5:
        raise ValueError("Invalid frame count, image size or bottom-mask fraction")
    cap = cv2.VideoCapture(str(path))
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if count < frames:
            raise ValueError(f"Too few frames in {path}: {count}")
        indices = np.linspace(0, count - 1, frames).astype(int)
        images = []
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, bgr = cap.read()
            if not ok:
                raise ValueError(f"Cannot decode {path} frame {index}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            if mask_bottom_fraction:
                rgb[int(h * (1 - mask_bottom_fraction)):, :] = (124, 116, 104)
            scale = image_size / max(h, w)
            resized = cv2.resize(rgb, (round(w * scale), round(h * scale)))
            canvas = np.full((image_size, image_size, 3), (124, 116, 104), dtype=np.uint8)
            rh, rw = resized.shape[:2]
            top, left = (image_size - rh) // 2, (image_size - rw) // 2
            canvas[top:top+rh, left:left+rw] = resized
            images.append(canvas)
    finally:
        cap.release()
    x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255
    mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
    std = x.new_tensor([.229, .224, .225])[None, :, None, None]
    return (x - mean) / std


def make_encoder(pretrained=True):
    """Start with ImageNet visual features; first milestone trains heads only."""
    encoder = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    encoder.fc = nn.Identity()
    encoder.requires_grad_(False)
    return encoder.eval()


class VisualMLP(nn.Module):
    def __init__(self, frames=32):
        super().__init__()
        self.network = nn.Sequential(nn.Flatten(), nn.Linear(frames * 512, 128),
                                     nn.ReLU(), nn.Dropout(.3), nn.Linear(128, 2))

    def forward(self, features):
        return self.network(features)


class VisualTemporalCNN(nn.Module):
    def __init__(self, frames=32):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(512, 128, 3, padding=1), nn.ReLU(), nn.Dropout(.3),
            nn.Conv1d(128, 64, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, 2))

    def forward(self, features):
        # [batch, time, features] -> [batch, features, time]
        return self.network(features.transpose(1, 2))


def make_head(kind, frames=32):
    return {"mlp": VisualMLP, "temporal_cnn": VisualTemporalCNN}[kind](frames)


def classification_metrics(actual, predicted):
    matrix = np.zeros((2, 2), dtype=int)
    for a, p in zip(actual, predicted):
        matrix[int(a), int(p)] += 1
    support = matrix.sum(axis=1)
    recall = np.divide(matrix.diagonal(), support, out=np.zeros(2), where=support != 0)
    f1_denom = matrix.sum(axis=0) + support
    f1 = np.divide(2 * matrix.diagonal(), f1_denom, out=np.zeros(2), where=f1_denom != 0)
    return dict(n=int(matrix.sum()), correct=int(matrix.trace()),
                accuracy_pct=float(100 * matrix.trace() / max(1, matrix.sum())),
                balanced_accuracy_pct=float(100 * recall.mean()),
                missed_recall_pct=float(100 * recall[0]), made_recall_pct=float(100 * recall[1]),
                macro_f1_pct=float(100 * f1.mean()), confusion_matrix=matrix.tolist(),
                label_order=LABEL_ORDER)
