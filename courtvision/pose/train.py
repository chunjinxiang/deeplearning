"""Contrastive training shared by the pose encoders (v1 temporal CNN, later models).

Per leave-one-player-out fold:
- Training data: the fold's training players' facing-normalised 3D SPL sequences. Every batch is
  projected online through two seeded random virtual cameras per trial (``evaluate.view``) with
  keypoint noise and joint dropout (``project.augment``). Model input is [B, 48, 17, 3]:
  x, y and visibility (dropped joints have x = y = 0 and visibility 0).
- Batches: "mixed" (random trials of all training players, as in v1) or "single_player" (every
  batch from one player, so all negatives are other shots of the same player).
- Validation: the fold's validation player, two fixed views per trial (same every epoch, no noise).
- Objective "contrastive" (v1): multi-view NT-Xent (the two views of a trial are positives, other
  trials in the batch are negatives; temperature 0.1), plus ``lambda_id`` x a supervised
  contrastive loss on player identity. Both act on the model's projection head (``model.head``);
  the embedding is ``model(x)``.
- Objective "masked" (masked motion modelling): 40% of joint-frames of both views are masked
  (whole joints, time spans and random points) and ``model.masked_forward(x, mask)`` returns the
  embedding and predicted x, y of every joint-frame (the CNN sees masked entries as dropped
  joints; the transformer replaces them with a learned mask token). Loss = MSE on the masked
  entries that were visible + ``lambda_nce`` x NT-Xent between the two masked views. Evaluation
  embeddings use unmasked input.
- AdamW (lr 1e-3, weight decay 0.05), linear warm-up then cosine decay, gradient clipping, up to
  150 epochs, early stopping on the validation loss of the trained objective, or on its
  reconstruction part only (``stop_on="recon"``); validation masks are fixed; never on fault AUC.
  Optional bf16 autocast on CUDA (``amp``). The best checkpoint is kept. Per-epoch logs go to
  outputs/pose/runs/<model>/fold<k>/seed<s>/log.csv.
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
PROGRESS_EVERY = 10                         # epochs between progress lines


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
    batching: str = "mixed"                 # or "single_player"
    objective: str = "contrastive"          # or "masked"
    mask_ratio: float = 0.4
    lambda_nce: float = 0.5                 # NT-Xent weight in the masked objective
    stop_on: str = "loss"                   # early stopping on "loss" or "recon" (validation)
    amp: bool = False                       # bf16 autocast on CUDA


def mixed_batches(rows, batch_size, min_batch, rng):
    """Batches of a random permutation of all rows (the v1 order)."""
    order = rng.permutation(np.asarray(rows))
    return [b for b in (order[s:s + batch_size] for s in range(0, len(order), batch_size)) if len(b) >= min_batch]


def single_player_batches(rows, players, batch_size, min_batch, rng):
    """Batches drawn from one player each: every player's rows are permuted and chunked separately, a
    leftover smaller than ``min_batch`` is skipped, and the order of all batches is shuffled."""
    rows, players = np.asarray(rows), np.asarray(players)
    batches = []
    for player in np.unique(players):
        mine = rng.permutation(rows[players == player])
        batches += [b for b in (mine[s:s + batch_size] for s in range(0, len(mine), batch_size)) if len(b) >= min_batch]
    return [batches[i] for i in rng.permutation(len(batches))]


def mask_joint_frames(batch, ratio=0.4, rng=None, frames=48, joints=17):
    """[batch, frames, joints] bool mask covering ``ratio`` of joint-frames: about a third whole joints
    (all frames), about a third time spans (all joints over 4-8 frames), the rest random points."""
    rng = rng or np.random.default_rng()
    target = int(round(ratio * frames * joints))
    mask = np.zeros((batch, frames, joints), bool)
    for m in mask:
        m[:, rng.choice(joints, max(1, round(ratio * joints / 3)), replace=False)] = True
        while m.sum() < 2 * target / 3:
            room = 2 * target / 3 - m.sum()
            length = int(min(rng.integers(4, 9), max(1, np.ceil(room / joints))))
            start = rng.integers(0, frames - length + 1)
            m[start:start + length] = True
        missing = target - int(m.sum())
        if missing > 0:
            m.flat[rng.choice(np.flatnonzero(~m), missing, replace=False)] = True
    return mask


def apply_mask(inputs, mask):
    """Masked joint-frames get x = y = 0 and visibility 0, like dropped joints."""
    out = inputs.copy()
    out[mask] = 0.0
    return out


def masked_mse(prediction, target, mask):
    """MSE of predicted x, y [B, 48, 17, 2] on the masked joint-frames that were visible in ``target``."""
    keep = mask & (target[..., 2] > 0)
    if not keep.any():
        return prediction.sum() * 0.0
    return ((prediction - target[..., :2])[keep] ** 2).mean()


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
                  device=None, log=print, prepare=None):
    """Train one encoder; returns (model in eval mode with the best weights, per-epoch history).

    ``prepare`` turns model input arrays into what this model takes, for inputs and targets alike. A model with
    ``parameter_groups()`` sets its own learning rates; the warm-up and cosine schedule scale them all.
    """
    import torch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    sequences, metadata = spl
    rng = np.random.default_rng(seed)
    model = make_model().to(device)
    groups = model.parameter_groups() if hasattr(model, "parameter_groups") else model.parameters()
    optimiser = torch.optim.AdamW(groups, lr=config.learning_rate, weight_decay=config.weight_decay)
    prepare = prepare or (lambda views: views)
    train_players = metadata.participant.loc[train_rows].to_numpy()

    def batches(generator):
        if config.batching == "single_player":
            return single_player_batches(train_rows, train_players, config.batch_size, config.min_batch, generator)
        return mixed_batches(train_rows, config.batch_size, config.min_batch, generator)

    steps_per_epoch = max(1, len(batches(np.random.default_rng(0))))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda step: learning_rate_factor(step, steps_per_epoch, config))
    players = {p: i for i, p in enumerate(sorted(metadata.participant.unique()))}
    masked = config.objective == "masked"
    validation = tuple(prepare(v) for v in two_views(sequences, metadata, validation_rows, np.random.default_rng([seed, 1000])))
    if masked:
        mask_rng = np.random.default_rng([seed, 1001])
        validation_masks = [mask_joint_frames(len(validation_rows), config.mask_ratio, mask_rng) for _ in validation]

    def to_tensor(array):
        return torch.tensor(array, device=device)

    autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=config.amp and str(device).startswith("cuda"))

    def losses(v1, v2, masks=None, labels=None):
        """Loss parts for one batch of two views (model input arrays); masks only for the masked objective."""
        zero = torch.zeros((), device=device)
        parts = {"ntxent": zero, "supcon": zero, "recon": zero}
        if masks is None:
            with autocast:
                z1, z2 = model.head(model(to_tensor(v1))).float(), model.head(model(to_tensor(v2))).float()
            parts["ntxent"] = nt_xent(z1, z2, config.temperature)
            if labels is not None and config.lambda_id > 0:
                parts["supcon"] = supcon(torch.cat([z1, z2]), to_tensor(labels), config.temperature)
            parts["loss"] = parts["ntxent"] + config.lambda_id * parts["supcon"]
            return parts
        outputs = []
        with autocast:
            for v, m in zip((v1, v2), masks):
                embedding, prediction = model.masked_forward(to_tensor(v), to_tensor(m))
                outputs.append((embedding, prediction.float()))
            heads = [model.head(e).float() for e, _ in outputs] if config.lambda_nce > 0 else None
        parts["recon"] = 0.5 * sum(masked_mse(prediction, to_tensor(v), to_tensor(m))
                                   for (_, prediction), v, m in zip(outputs, (v1, v2), masks))
        if heads is not None:
            parts["ntxent"] = nt_xent(*heads, config.temperature)
        parts["loss"] = parts["recon"] + config.lambda_nce * parts["ntxent"]
        return parts

    def validation_loss():
        model.eval()
        totals, sizes = {"loss": [], "ntxent": [], "recon": []}, []
        with torch.no_grad():
            for start in range(0, len(validation_rows), config.batch_size):
                part = slice(start, start + config.batch_size)
                v1, v2 = (v[part] for v in validation)
                if len(v1) < 2:
                    continue
                parts = losses(v1, v2, [m[part] for m in validation_masks] if masked else None)
                for key in totals:
                    totals[key].append(float(parts[key]))
                sizes.append(len(v1))
        return {key: float(np.average(values, weights=sizes)) for key, values in totals.items()}

    best, best_state, best_epoch, waited, history = np.inf, None, 0, 0, []
    started = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        model.train()
        totals = {"loss": [], "ntxent": [], "supcon": [], "recon": []}
        for rows in batches(rng):
            v1, v2 = (prepare(v) for v in two_views(sequences, metadata, rows, rng, config.noise, config.dropout))
            labels = np.array([players[p] for p in metadata.participant.loc[rows]] * 2)
            masks = [mask_joint_frames(len(rows), config.mask_ratio, rng) for _ in range(2)] if masked else None
            parts = losses(v1, v2, masks, labels)
            optimiser.zero_grad()
            parts["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip_norm)
            optimiser.step()
            scheduler.step()
            for key in totals:
                totals[key].append(parts[key].item())
        held = validation_loss()
        history.append({"epoch": epoch, "train_loss": np.mean(totals["loss"]), "train_ntxent": np.mean(totals["ntxent"]),
                        "train_supcon": np.mean(totals["supcon"]), "train_recon": np.mean(totals["recon"]),
                        "val_loss": held["loss"], "val_ntxent": held["ntxent"], "val_recon": held["recon"],
                        "learning_rate": scheduler.get_last_lr()[0], "seconds": time.perf_counter() - started})
        if epoch % PROGRESS_EVERY == 0:
            log(f"  epoch {epoch}: validation {held[config.stop_on]:.4f}, {time.perf_counter() - started:.0f} s")
        if held[config.stop_on] < best - 1e-4:
            best, best_state, best_epoch, waited = held[config.stop_on], copy.deepcopy(model.state_dict()), epoch, 0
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
                    "best_val_loss": best}, run_dir / "model.pt")
    log(f"  trained {len(history)} epochs (best {best_epoch}, validation loss {best:.3f}) "
        f"in {time.perf_counter() - started:.0f} s")
    model.fold_info = {"epochs": int(len(history)), "best_epoch": int(best_epoch), "best_val_loss": float(best),
                       "train_seconds": float(history.seconds.iloc[-1])}
    return model, history
