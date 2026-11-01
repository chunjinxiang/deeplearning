"""Contrastive training shared by the pose encoders (v1 temporal CNN, later models).

Per leave-one-player-out fold:
- Training data: the fold's training players' facing-normalised 3D SPL sequences. Every batch is
  projected online through two seeded random virtual cameras per trial (``evaluate.view``) with
  keypoint noise and joint dropout (``project.augment``). Model input is [B, 48, 17, 3]:
  x, y and visibility (dropped joints have x = y = 0 and visibility 0).
- Validation: the fold's validation player, two fixed views per trial (same every epoch, no noise).
- Loss: multi-view NT-Xent (the two views of a trial are positives, other trials in the batch are
  negatives; temperature 0.1), plus ``lambda_id`` x a supervised contrastive loss on player identity.
  Both act on the model's projection head (``model.head``); the embedding is ``model(x)``.
- AdamW (lr 1e-3, weight decay 0.05), linear warm-up then cosine decay, gradient clipping, up to
  150 epochs, early stopping on the validation NT-Xent (never on fault AUC). The best checkpoint is
  kept. Per-epoch logs go to outputs/pose/runs/<model>/fold<k>/seed<s>/log.csv.
"""
import copy
import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from courtvision.pose import evaluate, project
from courtvision.pose.shot_index import ROOT

RUNS = ROOT / "outputs/pose/runs"


@dataclass
class TrainConfig:
    epochs: int = 150
    warmup_epochs: int = 10
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 0.05
    temperature: float = 0.1
    lambda_id: float = 0.0
    patience: int = 20
    clip_norm: float = 1.0
    noise: float = 0.01
    dropout: float = 0.05
    min_batch: int = 8                      # a smaller last batch is skipped


def model_input(views):
    """Normalised 2D views [B, 48, 17, 3] (x, y, confidence; NaN if missing) -> float32 x, y, visibility."""
    views = np.asarray(views, float)
    missing = np.isnan(views[..., :2]).any(axis=-1)
    visibility = np.where(missing, 0.0, np.nan_to_num(views[..., 2]))
    xy = np.where(missing[..., None], 0.0, views[..., :2])
    return np.concatenate([xy, visibility[..., None]], axis=-1).astype(np.float32)


def two_views(sequences, metadata, rows, rng, noise=0.0, dropout=0.0):
    """Two random-camera views of each listed trial: two arrays [len(rows), 48, 17, 3] of model input."""
    views = ([], [])
    for i in rows:
        for out in views:
            view = evaluate.view(sequences[i], metadata.loc[i], project.random_camera(rng))
            out.append(project.augment(view, rng, noise, dropout) if noise or dropout else view)
    return model_input(views[0]), model_input(views[1])


def nt_xent(z1, z2, temperature=0.1):
    """Multi-view NT-Xent: row i of z1 and row i of z2 are positives; all other rows are negatives."""
    import torch
    import torch.nn.functional as F
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    n = len(z1)
    similarity = z @ z.T / temperature
    similarity.fill_diagonal_(float("-inf"))
    targets = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(similarity, targets)


def supcon(z, labels, temperature=0.1):
    """Supervised contrastive loss: rows with the same label are positives."""
    import torch
    import torch.nn.functional as F
    z = F.normalize(z, dim=1)
    similarity = z @ z.T / temperature
    self_mask = torch.eye(len(z), dtype=torch.bool, device=z.device)
    similarity = similarity.masked_fill(self_mask, float("-inf"))
    positives = (labels[:, None] == labels[None, :]) & ~self_mask
    log_probability = similarity - torch.logsumexp(similarity, dim=1, keepdim=True)
    anchors = positives.any(dim=1)
    if not anchors.any():
        return z.sum() * 0.0
    per_anchor = -(log_probability.masked_fill(~positives, 0.0)).sum(dim=1) / positives.sum(dim=1).clamp(min=1)
    return per_anchor[anchors].mean()


def learning_rate_factor(step, steps_per_epoch, config):
    """Linear warm-up for ``warmup_epochs``, then cosine decay to zero at ``epochs``."""
    warmup = config.warmup_epochs * steps_per_epoch
    total = config.epochs * steps_per_epoch
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


def set_seed(seed):
    import torch
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_encoder(make_model, spl, train_rows, validation_rows, config=TrainConfig(), seed=0, run_dir=None,
                  device=None, log=print):
    """Train one encoder; returns (model in eval mode with the best weights, per-epoch history)."""
    import torch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    sequences, metadata = spl
    rng = np.random.default_rng(seed)
    model = make_model().to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    steps_per_epoch = max(1, len(train_rows) // config.batch_size + (len(train_rows) % config.batch_size >= config.min_batch))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda step: learning_rate_factor(step, steps_per_epoch, config))
    players = {p: i for i, p in enumerate(sorted(metadata.participant.unique()))}
    validation = two_views(sequences, metadata, validation_rows, np.random.default_rng([seed, 1000]))

    def to_tensor(array):
        return torch.tensor(array, device=device)

    def validation_loss():
        model.eval()
        losses, sizes = [], []
        with torch.no_grad():
            for start in range(0, len(validation_rows), config.batch_size):
                v1, v2 = (to_tensor(v[start:start + config.batch_size]) for v in validation)
                if len(v1) < 2:
                    continue
                losses.append(float(nt_xent(model.head(model(v1)), model.head(model(v2)), config.temperature)))
                sizes.append(len(v1))
        return float(np.average(losses, weights=sizes))

    best, best_state, best_epoch, waited, history = np.inf, None, 0, 0, []
    started = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        model.train()
        order = rng.permutation(np.asarray(train_rows))
        totals = {"loss": [], "ntxent": [], "supcon": []}
        for start in range(0, len(order), config.batch_size):
            rows = order[start:start + config.batch_size]
            if len(rows) < config.min_batch:
                continue
            v1, v2 = (to_tensor(v) for v in two_views(sequences, metadata, rows, rng, config.noise, config.dropout))
            z1, z2 = model.head(model(v1)), model.head(model(v2))
            contrastive = nt_xent(z1, z2, config.temperature)
            identity = torch.zeros((), device=device)
            if config.lambda_id > 0:
                labels = to_tensor(np.array([players[p] for p in metadata.participant.loc[rows]] * 2))
                identity = supcon(torch.cat([z1, z2]), labels, config.temperature)
            loss = contrastive + config.lambda_id * identity
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip_norm)
            optimiser.step()
            scheduler.step()
            totals["loss"].append(loss.item())
            totals["ntxent"].append(contrastive.item())
            totals["supcon"].append(identity.item())
        validation_ntxent = validation_loss()
        history.append({"epoch": epoch, "train_loss": np.mean(totals["loss"]), "train_ntxent": np.mean(totals["ntxent"]),
                        "train_supcon": np.mean(totals["supcon"]), "val_ntxent": validation_ntxent,
                        "learning_rate": scheduler.get_last_lr()[0], "seconds": time.perf_counter() - started})
        if validation_ntxent < best - 1e-4:
            best, best_state, best_epoch, waited = validation_ntxent, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            waited += 1
            if waited > config.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    history = pd.DataFrame(history)
    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        history.round(5).to_csv(run_dir / "log.csv", index=False, lineterminator="\n")
        torch.save({"state_dict": best_state, "config": asdict(config), "seed": seed, "best_epoch": best_epoch,
                    "best_val_ntxent": best}, run_dir / "model.pt")
    log(f"  trained {len(history)} epochs (best {best_epoch}, val NT-Xent {best:.3f}) "
        f"in {time.perf_counter() - started:.0f} s")
    model.fold_info = {"epochs": int(len(history)), "best_epoch": int(best_epoch), "best_val_ntxent": float(best),
                       "train_seconds": float(history.seconds.iloc[-1])}
    return model, history
