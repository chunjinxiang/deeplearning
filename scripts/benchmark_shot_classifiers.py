"""Time a three-seed ensemble on one prepared shot at a time."""
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch import nn

from courtvision.trajectory_classifier import FrozenTrajectoryScorer
from courtvision.trajectory_cnn import FrozenTrajectoryCNNScorer

ROOT = Path(__file__).resolve().parents[1]


def comparison_mlp(seed):
    # ComparisonMLP in shot_02_modelling.ipynb. Only its architecture is timed.
    torch.manual_seed(seed)
    return nn.Sequential(nn.Flatten(), nn.Linear(192, 16), nn.ReLU(),
                         nn.Dropout(0.2), nn.Linear(16, 2))


@torch.inference_mode()
def benchmark(device, inputs):
    assets = ROOT / 'live-demo/assets'
    ensembles = {
        'GRU': [m for m, _, _ in FrozenTrajectoryScorer(assets / 'combined').members],
        '1D CNN': [m for m, _, _ in FrozenTrajectoryCNNScorer(assets / 'cnn').members],
        'MLP': [comparison_mlp(s) for s in (17, 29, 43)],
    }
    for models in ensembles.values():
        for model in models:
            model.eval().to(device)
    shots = torch.from_numpy(inputs).to(device).split(1)
    samples = {name: [] for name in ensembles}
    names = list(ensembles)
    for sweep in range(12):
        for offset in range(len(names)):
            name = names[(sweep + offset) % len(names)]
            for shot in shots:
                if device == 'cuda':
                    torch.cuda.synchronize()
                start = perf_counter()
                probs = [model(shot).softmax(1) for model in ensembles[name]]
                torch.stack(probs).mean(0).argmax(1)
                if device == 'cuda':
                    torch.cuda.synchronize()
                if sweep >= 2:
                    samples[name].append((perf_counter() - start) * 1000)
    for name, values in samples.items():
        print(f'{device} {name}: median {median(values):.3f} ms per shot, n={len(values)}')


if __name__ == '__main__':
    torch.set_num_threads(1)
    with np.load(ROOT / 'docs/upload_validation/long_clip_v1/model_inputs.npz') as archive:
        keys = sorted((k for k in archive if k.startswith('gru_') and k.endswith('_normalized')),
                      key=lambda k: int(k.split('_')[1]))
        inputs = np.stack([archive[k] for k in keys]).astype(np.float32)
    assert inputs.shape == (21, 32, 6) and np.isfinite(inputs).all()
    print(f'PyTorch {torch.__version__}; CPU threads: {torch.get_num_threads()}')
    benchmark('cpu', inputs)
    if torch.cuda.is_available():
        print(torch.cuda.get_device_name(0))
        benchmark('cuda', inputs)
