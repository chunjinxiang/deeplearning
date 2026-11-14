"""Frozen trajectory 1D CNN from the architecture comparison, for app inference."""
from pathlib import Path
import hashlib
import json

import numpy as np
import torch
from torch import nn

from .trajectory_classifier import LABEL_ORDER, normalize_from_training


class TrajectoryCNN(nn.Module):
    """Exact trained network: temporal convolutions and observation-masked pooling."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(6, 16, 3, padding=1), nn.ReLU(), nn.Dropout(.2),
            nn.Conv1d(16, 16, 3, padding=1), nn.ReLU())
        self.classifier = nn.Linear(16, 2)

    def forward(self, x):
        mask = x[:, :, 4:5].transpose(1, 2)
        hidden = self.features(x.transpose(1, 2))
        return self.classifier((hidden * mask).sum(2) / mask.sum(2).clamp_min(1))


class FrozenTrajectoryCNNScorer:
    """Load the saved seed-17/29/43 ensemble without modifying its weights."""
    def __init__(self, folder):
        self.folder = Path(folder)
        self.manifest = json.loads((self.folder / 'frozen_manifest.json').read_text())
        manifest = self.manifest
        if (manifest['architecture'] != 'trajectory_1d_cnn' or
                manifest['input_shape'] != [32, 6] or
                manifest['label_order'] != list(LABEL_ORDER) or
                [item['seed'] for item in manifest['checkpoints']] != [17, 29, 43]):
            raise ValueError('Unexpected frozen trajectory CNN contract.')
        self.members = []
        for item in manifest['checkpoints']:
            path = self.folder / item['path']
            if path.name != item['path'] or hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
                raise ValueError(f'CNN checkpoint hash mismatch: {item["path"]}')
            saved = torch.load(path, map_location='cpu', weights_only=True)
            if (saved['seed'] != item['seed'] or saved['epoch'] != 30 or
                    saved['label_order'] != list(LABEL_ORDER) or
                    saved['inputs_hash'] != manifest['training_hash'] or
                    saved['plan'] != manifest['plan']):
                raise ValueError('CNN checkpoint differs from its frozen training contract.')
            mean, std = np.asarray(saved['mean']), np.asarray(saved['std'])
            if (mean.shape != (4,) or std.shape != (4,) or not np.isfinite(mean).all()
                    or not np.isfinite(std).all() or (std <= 0).any()):
                raise ValueError('Invalid saved CNN training normalisation.')
            model = TrajectoryCNN().eval().requires_grad_(False)
            model.load_state_dict(saved['state_dict'])
            self.members.append((model, mean, std))

    def predict(self, raw):
        raw = np.asarray(raw, dtype=np.float32)
        if raw.ndim != 3 or raw.shape[1:] != (32, 6) or not np.isfinite(raw).all():
            raise ValueError('Expected finite trajectory input shaped [attempts, 32, 6].')
        if not np.isin(raw[:, :, 4:], [0, 1]).all():
            raise ValueError('Observation indicators must be 0 or 1.')
        if not len(raw):
            return []
        with torch.inference_mode():
            probabilities = [model(normalize_from_training(raw, mean, std)).softmax(1).numpy()
                             for model, mean, std in self.members]
        average = np.mean(probabilities, axis=0)
        return [dict(predicted=LABEL_ORDER[int(scores.argmax())] if observed.any() else 'unknown',
                     made_score=float(scores[1]) if observed.any() else None,
                     outcome_source='learned_1D_CNN' if observed.any() else 'no_observations')
                for scores, observed in zip(average, raw[:, :, 4])]
