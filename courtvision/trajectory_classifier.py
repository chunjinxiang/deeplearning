"""Frozen learned trajectory scoring shared by notebooks and the review demo.

This module does not detect shots, run SAM, or use geometric outcome rules.
It consumes the same 32 x 6 ball-trajectory features used during training.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from torch import nn

LABEL_ORDER = ("missed", "made")


class BasketOutcomeGRU(nn.Module):
    """Exact architecture of the frozen three-seed trajectory experiments."""
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(6, 16, batch_first=True)
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(16, 2)

    def forward(self, x):
        hidden = x.new_zeros(1, len(x), 16)
        for step in range(x.shape[1]):
            _, candidate = self.gru(x[:, step:step+1], hidden)
            hidden = torch.where(x[:, step, 4].bool()[None, :, None], candidate, hidden)
        return self.classifier(self.dropout(hidden[-1]))


def trajectory_input(xy, start, end, hoop, fps=30.0):
    """Locate the basket interaction; geometry selects input, never outcome."""
    xy = np.asarray(xy, dtype=float)
    if xy.shape != (end-start+1, 2) or fps <= 0:
        raise ValueError("Expected one x/y observation per frame and positive FPS.")
    x1, y1, x2, y2 = hoop
    width = x2-x1
    if not np.isfinite(hoop).all() or width <= 0:
        raise ValueError("Expected a finite hoop box with positive width.")
    valid = np.isfinite(xy).all(axis=1)
    if valid.any():
        apex = int(np.argmin(np.where(valid, xy[:, 1], np.inf)))
        distance = ((xy[:, 0]-(x1+x2)/2)/width)**2 + ((xy[:, 1]-y1)/width)**2
        distance[~valid] = np.inf
        distance[:apex] = np.inf
        anchor = start+int(np.argmin(distance))
        half_window = int(round(.75*fps))
        first, last = max(start, anchor-half_window), min(end, anchor+half_window)
    else:
        first, last = start, end
    frames = np.linspace(first, last, 32).astype(int)
    points = xy[frames-start]
    valid = np.isfinite(points).all(axis=1)
    raw = np.zeros((32, 6), dtype=np.float32)
    raw[valid, 0] = (points[valid, 0]-(x1+x2)/2)/width
    raw[valid, 1] = (points[valid, 1]-y1)/width
    raw[valid, 4:] = 1
    for step in range(1, 32):
        if valid[step] and valid[step-1]:
            raw[step, 2:4] = (raw[step, :2]-raw[step-1, :2])/max(int(frames[step]-frames[step-1]), 1)
    return raw, frames


def normalize_from_training(raw, mean, std):
    valid = raw[:, :, 4].astype(bool)
    adjacent = valid & np.concatenate([np.zeros((len(raw), 1), bool), valid[:, :-1]], axis=1)
    normalized = raw.copy()
    for channel in range(4):
        mask = valid if channel < 2 else adjacent
        normalized[:, :, channel] = np.where(mask, (raw[:, :, channel]-mean[channel])/std[channel], 0)
    return torch.tensor(normalized)


class FrozenTrajectoryScorer:
    """Load all three declared checkpoints and average their probabilities.

    CPU inference is sufficient for this small network. Scores are uncalibrated.
    A completely unobserved trajectory returns unknown, never a fabricated score.
    """
    def __init__(self, folder):
        self.folder = Path(folder)
        self.manifest = json.loads((self.folder/"frozen_manifest.json").read_text())
        items = self.manifest["checkpoints"]
        if [c["seed"] for c in items] != [17, 29, 43]:
            raise ValueError("Expected the fixed seed-17/29/43 average.")
        self.members = []
        for item in items:
            path = self.folder/item["path"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError(f"Checkpoint hash mismatch: {path.name}")
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if saved["label_order"] != list(LABEL_ORDER) or saved["epoch"] != 30 or saved["seed"] != item["seed"]:
                raise ValueError("Checkpoint label order, epoch or seed differs from the fixed protocol.")
            mean, std = np.asarray(saved["mean"]), np.asarray(saved["std"])
            if mean.shape != (4,) or std.shape != (4,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
                raise ValueError("Invalid saved training normalization.")
            model = BasketOutcomeGRU()
            model.load_state_dict(saved["state_dict"])
            model.eval().requires_grad_(False)
            self.members.append((model, saved["mean"], saved["std"]))

    def predict(self, raw):
        raw = np.asarray(raw, dtype=np.float32)
        if raw.ndim != 3 or raw.shape[1:] != (32, 6) or not np.isfinite(raw).all():
            raise ValueError("Expected finite trajectory input shaped [attempts, 32, 6].")
        if not np.isin(raw[:, :, 4:], [0, 1]).all():
            raise ValueError("Observation indicators must be 0 or 1.")
        if not len(raw):
            return []
        with torch.inference_mode():
            p = [model(normalize_from_training(raw, mean, std)).softmax(1).numpy()
                 for model, mean, std in self.members]
        average = np.mean(p, axis=0)
        return [dict(predicted=LABEL_ORDER[int(scores.argmax())] if observed.any() else "unknown",
                     made_score=float(scores[1]) if observed.any() else None,
                     outcome_source="learned_GRU" if observed.any() else "no_observations")
                for scores, observed in zip(average, raw[:, :, 4])]
