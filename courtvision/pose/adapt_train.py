"""Task 10h: fine-tuning on our real footage, mixed with SPL. No made/missed label, no fault and no form score is used, and the online
videos and reserved clips aren't touched (``adapt_data`` builds the windows, and a test checks).

- ``v3-early``: MotionBERT's input embedding and blocks 1-2 train. Later blocks are frozen, and gradients pass through them.
- ``v3-aug``: exactly v3-early, plus geometric augmentation on the real training windows (task 10i), on 2 SPL folds and the final model.
- ``v3-late``: only MotionBERT's last block trains.
- ``v3b``: our v2 transformer, from its SPL pre-training.

Each step is half real windows, half SPL random-camera windows. The loss is masked motion modelling on all of them, plus NT-Xent where a
window has a second view: SPL's two cameras, or a 6 Nov shot's phone A and phone B. A real shot with one view adds to the masked loss only.

Settings are fixed in docs/pose_plan.md, from task 10d. Early stopping uses the masked loss only, on a held-out 10% of real shots (both
phones of a shot stay together) and the fold's SPL validation player. ``final`` models have all SPL players, so a held-out 10% of SPL
trials stands in for that player.

A checkpoint is saved per fold, and the epoch log as it goes, so a stop loses at most the fold in progress. A re-run skips finished folds.

Usage: python -m courtvision.pose.adapt_train v3-early | v3-aug | v3-late | v3b [--folds 0 1 2 3 4 final]
"""
import argparse
import copy
import gc
import json
import math
import time
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch
from torch import nn

from courtvision.pose import adapt_data, datasets, evaluate, models, motionbert, preprocess, project, train

SEED = 0
BACKBONE_LR, HEAD_LR = motionbert.BACKBONE_LR, motionbert.HEAD_LR
CONFIG = train.TrainConfig(objective="masked", lambda_nce=0.5, stop_on="recon", amp=True, batch_size=32)
HELD_OUT = 0.1
EARLY_BLOCKS = 2
RUNS = ("v3-early", "v3-aug", "v3-late", "v3b")
GEOMETRIC = ("v3-aug",)
ROTATION_DEGREES, SCALE_CHANGE, TIME_JITTER, MIRROR_SHARE = 10.0, 0.1, 2, 0.5       # task 10i, fixed before any result
FINAL = "final"
ALL_FOLDS = ("0", "1", "2", "3", "4", FINAL)
FOLDS = {"v3-aug": ("0", "1", FINAL)}
V2_START, V2_ALL = "v2-stt-nce0", "v2-stt-nce0-all"
SAVE_EVERY = 5                        # epochs between writes of the log


def log(message):
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def run_folder(run, fold):
    return train.RUNS / run / f"fold{fold}" / f"seed{SEED}"


class AdaptBackbone(motionbert.Backbone):
    """MotionBERT with a projection head for the contrastive loss, on the mean token, as in ``masked_forward``."""

    def __init__(self):
        super().__init__(decoder=True)
        self.head = nn.Sequential(nn.Linear(motionbert.LITE["dim_rep"], 256), nn.GELU(), nn.Linear(256, 128))


def set_trainable(model, run):
    """Only the listed parts train. The decoder and projection head always do; MotionBERT's own 3D head isn't used."""
    model.requires_grad_(False)
    net = model.net
    if run in ("v3-early", "v3-aug"):
        parts = [net.joints_embed, net.blocks_st[:EARLY_BLOCKS], net.blocks_ts[:EARLY_BLOCKS], net.ts_attn[:EARLY_BLOCKS]]
        net.pos_embed.requires_grad_(True)
        net.temp_embed.requires_grad_(True)
    elif run == "v3-late":
        parts = [net.blocks_st[-1], net.blocks_ts[-1], net.ts_attn[-1]]
    else:
        raise ValueError(f"unknown run {run!r}")
    for part in [*parts, model.decoder, model.head]:
        part.requires_grad_(True)
    return model


def motionbert_model(run):
    model = AdaptBackbone()
    model.net.load_state_dict(motionbert.load_checkpoint())
    return set_trainable(model, run)


def motionbert_groups(model):
    heads = list(model.decoder.parameters()) + list(model.head.parameters())
    ids = {id(p) for p in heads}
    return [{"params": [p for p in model.parameters() if p.requires_grad and id(p) not in ids], "lr": BACKBONE_LR}, {"params": heads, "lr": HEAD_LR}]


def motionbert_input(views):
    return motionbert.normalise(motionbert.coco_to_h36m(views), "crop")[0]


def v2_model(fold):
    model = models.SpatioTemporalTransformer()
    start = run_folder(V2_ALL, FINAL) if fold == FINAL else run_folder(V2_START, fold)
    model.load_state_dict(torch.load(start / "model.pt", map_location="cpu", weights_only=False)["state_dict"])
    return model


def v2_groups(model):
    heads = [p for part in (model.head, model.decoder, model.decoder_norm, model.predict) for p in part.parameters()]
    ids = {id(p) for p in heads}
    return [{"params": [p for p in model.parameters() if id(p) not in ids], "lr": BACKBONE_LR}, {"params": heads, "lr": HEAD_LR}]


def geometry_draw(rng):
    """The changes for one shot: both phones of a pair get the same draw, so a pair stays a real view change."""
    return {"degrees": rng.uniform(-ROTATION_DEGREES, ROTATION_DEGREES), "scale": rng.uniform(1 - SCALE_CHANGE, 1 + SCALE_CHANGE),
            "shift": int(rng.integers(-TIME_JITTER, TIME_JITTER + 1)), "mirror": bool(rng.random() < MIRROR_SHARE)}


def geometry(window, draw):
    """A normalised window [48, 17, 3] rotated and scaled about mid-hip at release, shifted in time with its edge frames repeated, and maybe
    mirrored. The mirror comes after normalisation: mirroring the image and swapping the hand would give back the same window."""
    out = np.array(window, float)
    angle = np.radians(draw["degrees"])
    x, y = out[..., 0].copy(), out[..., 1].copy()
    out[..., 0] = draw["scale"] * (np.cos(angle) * x - np.sin(angle) * y)
    out[..., 1] = draw["scale"] * (np.sin(angle) * x + np.cos(angle) * y)
    out = out[np.clip(np.arange(len(out)) - draw["shift"], 0, len(out) - 1)]
    return preprocess.mirror(out) if draw["mirror"] else out


class Real:
    """Real shots as units of one or two views. ``train_units`` and ``held_units`` are split by shot, so both phones stay together.
    With ``geometric``, training views get the changes of task 10i, from a random stream of their own, so every other draw matches v3-early's."""

    def __init__(self, sequences, table, seed=SEED, held=HELD_OUT, geometric=False):
        self.sequences = sequences
        self.geometric, self.geometry_rng = geometric, np.random.default_rng([seed, 2002])
        self.views = {unit: group.index.to_numpy() for unit, group in table.groupby("unit", sort=True)}
        units = np.array(sorted(self.views))
        order = np.random.default_rng([seed, 2000]).permutation(len(units))
        count = max(1, round(held * len(units)))
        self.held_units, self.train_units = units[np.sort(order[:count])], units[np.sort(order[count:])]

    def pick(self, units, rng, noise, dropout):
        """(first views, second views, has a real second view): model input [n, 48, 17, 3], with the same noise as SPL training."""
        first, second, paired = [], [], []
        for unit in units:
            rows = self.views[unit]
            a, b = self.sequences[rows[0]], self.sequences[rows[1] if len(rows) > 1 else rows[0]]
            if self.geometric:
                draw = geometry_draw(self.geometry_rng)
                a, b = geometry(a, draw), geometry(b, draw)
            first.append(project.augment(a, rng, noise, dropout))
            second.append(project.augment(b, rng, noise, dropout))
            paired.append(len(rows) > 1)
        return train.model_input(first), train.model_input(second), np.array(paired)

    def held_views(self):
        """Every view of the held-out shots, as model input, with no noise."""
        return train.model_input(self.sequences[np.concatenate([self.views[unit] for unit in self.held_units])])


def spl_rows(metadata, fold, rng_seed=SEED):
    """(training trials, validation trials) of a fold; for ``final``, all players with 10% of their trials held out."""
    if fold == FINAL:
        rows = metadata.index.to_numpy()
        order = np.random.default_rng([rng_seed, 2001]).permutation(rows)
        count = round(HELD_OUT * len(rows))
        return np.sort(order[count:]), np.sort(order[:count])
    entry = json.loads(datasets.SPLITS.read_text(encoding="utf-8"))["folds"][fold]
    return metadata.index[metadata.participant.isin(entry["train"])].to_numpy(), metadata.index[metadata.participant == entry["validation"][0]].to_numpy()


def cycling(rows, size, rng):
    """Endless batches of SPL trials: a shuffled pass, then another."""
    while True:
        order = rng.permutation(rows)
        for start in range(0, len(order) - size + 1, size):
            yield order[start:start + size]


def combined(spl, real, spl_batch, real_batch, rng, config):
    """Two views of half SPL, half real, and which rows have a true second view."""
    a1, a2 = train.two_views(*spl, spl_batch, rng, config.noise, config.dropout)
    b1, b2, paired = real.pick(real_batch, rng, config.noise, config.dropout)
    return np.concatenate([a1, b1]), np.concatenate([a2, b2]), np.concatenate([np.ones(len(a1), bool), paired])


def fine_tune(model, groups, prepare, spl, train_rows, validation_rows, real, run_dir, device=None, config=CONFIG, seed=SEED, say=log):
    """Train in place, keep the best weights, and save them with the per-epoch log. Returns the model in eval mode."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    train.set_seed(seed)
    rng = np.random.default_rng(seed)
    model = model.to(device)
    optimiser = torch.optim.AdamW(groups(model), lr=BACKBONE_LR, weight_decay=config.weight_decay)
    half = config.batch_size // 2
    steps = max(1, math.ceil(len(real.train_units) / half))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda step: train.learning_rate_factor(step, steps, config))
    autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=config.amp and str(device).startswith("cuda"))
    batches = cycling(train_rows, half, rng)

    def tensor(array):
        return torch.tensor(array, device=device)

    held_spl = np.concatenate([prepare(view) for view in train.two_views(*spl, validation_rows, np.random.default_rng([seed, 1000]))])
    held_real = prepare(real.held_views())
    mask_rng = np.random.default_rng([seed, 1001])
    masks = [train.mask_joint_frames(len(held), config.mask_ratio, mask_rng) for held in (held_spl, held_real)]

    def held_loss(views, mask):
        total, count = 0.0, 0
        for start in range(0, len(views), config.batch_size):
            part = slice(start, start + config.batch_size)
            with autocast:
                _, prediction = model.masked_forward(tensor(views[part]), tensor(mask[part]))
            total += float(train.masked_mse(prediction.float(), tensor(views[part]), tensor(mask[part]))) * len(views[part])
            count += len(views[part])
        return total / count

    best, best_state, best_epoch, waited, history = np.inf, None, 0, 0, []
    started = time.perf_counter()
    run_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, config.epochs + 1):
        model.train()
        totals = {"loss": [], "recon": [], "ntxent": []}
        order = rng.permutation(real.train_units)
        for step in range(steps):
            units = np.resize(order[step * half:(step + 1) * half], half) if step * half < len(order) else order[:half]
            v1, v2, keep = combined(spl, real, next(batches), units, rng, config)
            v1, v2 = prepare(v1), prepare(v2)
            first, second = (train.mask_joint_frames(len(v1), config.mask_ratio, rng) for _ in range(2))
            x1, x2, m1, m2 = tensor(v1), tensor(v2), tensor(first), tensor(second)
            with autocast:
                e1, p1 = model.masked_forward(x1, m1)
                e2, p2 = model.masked_forward(x2, m2)
                z1, z2 = model.head(e1[tensor(keep)]).float(), model.head(e2[tensor(keep)]).float()
            recon = 0.5 * (train.masked_mse(p1.float(), x1, m1) + train.masked_mse(p2.float(), x2, m2))
            contrastive = train.nt_xent(z1, z2, config.temperature)
            loss = recon + config.lambda_nce * contrastive
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for group in optimiser.param_groups for p in group["params"]], config.clip_norm)
            optimiser.step()
            scheduler.step()
            for key, value in (("loss", loss), ("recon", recon), ("ntxent", contrastive)):
                totals[key].append(value.item())
        model.eval()
        with torch.no_grad():
            spl_loss, real_loss = held_loss(held_spl, masks[0]), held_loss(held_real, masks[1])
        validation = 0.5 * (spl_loss + real_loss)
        history.append({"epoch": epoch, "train_loss": np.mean(totals["loss"]), "train_recon": np.mean(totals["recon"]), "train_ntxent": np.mean(totals["ntxent"]), "val_recon": validation,
                        "val_recon_spl": spl_loss, "val_recon_real": real_loss, "learning_rate": scheduler.get_last_lr()[0], "seconds": time.perf_counter() - started})
        if epoch % SAVE_EVERY == 0:
            pd.DataFrame(history).round(5).to_csv(run_dir / "log.csv", index=False, lineterminator="\n")
        if epoch % train.PROGRESS_EVERY == 0:
            say(f"  epoch {epoch}: validation {validation:.5f} (SPL {spl_loss:.5f}, real {real_loss:.5f}), {time.perf_counter() - started:.0f} s")
        if validation < best - 1e-4:
            best, best_state, best_epoch, waited = validation, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            waited += 1
            if waited > config.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    pd.DataFrame(history).round(5).to_csv(run_dir / "log.csv", index=False, lineterminator="\n")
    torch.save({"state_dict": best_state, "config": asdict(config), "seed": seed, "best_epoch": best_epoch, "best_val_loss": float(best)}, run_dir / "model.pt")
    say(f"  trained {len(history)} epochs (best {best_epoch}, validation {best:.5f}) in {time.perf_counter() - started:.0f} s")
    return model


def v2_all_players(spl):
    """v2 pre-trained on all SPL players, for the final model, with v2's own settings and 10% of trials held out."""
    folder = run_folder(V2_ALL, FINAL)
    if (folder / "model.pt").is_file():
        return
    _, config = models.VARIANTS[V2_START]
    rows, held = spl_rows(spl[1], FINAL)
    train.train_encoder(models.MODELS["v2-stt"], spl, rows, held, config, SEED, folder, None, log=log)


def train_fold(run, fold, spl, real):
    folder = run_folder(run, fold)
    if (folder / "model.pt").is_file():
        log(f"{run} fold {fold}: already trained")
        return
    gc.collect()
    torch.cuda.empty_cache()
    started = time.perf_counter()
    rows, held = spl_rows(spl[1], fold)
    if run == "v3b":
        if fold == FINAL:
            v2_all_players(spl)
        model, groups, prepare = v2_model(fold), v2_groups, lambda views: views
    else:
        model, groups, prepare = motionbert_model(run), motionbert_groups, motionbert_input
    log(f"{run} fold {fold}: {len(rows)} SPL trials, {len(held)} held, {len(real.train_units)} real shots, {len(real.held_units)} held")
    fine_tune(model, groups, prepare, spl, rows, held, real, folder)
    log(f"{run} fold {fold} done, {time.perf_counter() - started:.0f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", choices=RUNS)
    parser.add_argument("--folds", nargs="+", default=None)
    args = parser.parse_args()
    spl, real = evaluate.load_spl(), Real(*adapt_data.load(), geometric=args.run in GEOMETRIC)
    for fold in args.folds or FOLDS.get(args.run, ALL_FOLDS):
        train_fold(args.run, fold if fold == FINAL else int(fold), spl, real)


if __name__ == "__main__":
    main()
