"""Minimal 2D-to-3D lifter (task 10b Part B): normalised 2D sequence -> canonical 3D sequence.

- Model (``Lifter``): the v2 ``SpatioTemporalTransformer`` encoder (6 blocks, d = 128, trained from
  scratch) with a per-token regression head giving (x, y, z) for every joint and frame in the
  canonical frame of ``spl_3d`` (hip-centred at release, torso lengths, facing +y), the same frame as
  the 3D oracle of section 6. Input: (x, y, visibility) from ``lift_input``.
- Training (per player fold, training players only, SPL only): each sample is a training trial with
  generic limb augmentation in 3D (random limb, random time span, rotation about the parent joint
  up to +/-15 deg; not the five fault definitions), seen through a random virtual camera, with the
  existing 2D noise and joint dropout and an occasional left/right wrist swap. The target is the
  augmented canonical 3D.
- Loss: MPJPE + 0.5 x velocity error + 0.1 x bone-length consistency. AdamW, warm-up + cosine, bf16
  on CUDA, early stopping on the validation player's MPJPE with a minimum of 30 epochs.

Usage: python -m courtvision.pose.lifting train [--folds 0 1 2 3 4]
"""
import argparse
import copy
import json
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from courtvision.pose import datasets, evaluate, faults, models, project, train
from courtvision.pose.extract import EDGES
from courtvision.pose.preprocess import GRID48

RUN_NAME = "lifter"
MID_SHOULDER = "mid_shoulder"
LIMBS = {"left upper arm": (5, [7, 9]), "left forearm": (7, [9]), "right upper arm": (6, [8, 10]),
         "right forearm": (8, [10]), "left thigh": (11, [13, 15]), "left shank": (13, [15]),
         "right thigh": (12, [14, 16]), "right shank": (14, [16]), "head": (MID_SHOULDER, [0, 1, 2, 3, 4])}
L_WRIST, R_WRIST = 9, 10


@dataclass
class LifterConfig:
    epochs: int = 100
    min_epochs: int = 30
    warmup_epochs: int = 5
    batch_size: int = 64
    samples_per_trial: int = 4             # online samples per training trial per epoch
    learning_rate: float = 3e-4
    weight_decay: float = 0.05
    clip_norm: float = 1.0
    patience: int = 15
    noise: float = 0.01
    dropout: float = 0.05
    swap_probability: float = 0.1
    limb_probability: float = 0.5
    max_degrees: float = 15.0
    velocity_weight: float = 0.5
    bone_weight: float = 0.1
    validation_views: int = 2
    min_batch: int = 8
    amp: bool = True


# ---------------------------------------------------------------- model and input

class Lifter(nn.Module):
    """[B, 48, 17, 3] (x, y, visibility) -> canonical 3D [B, 48, 17, 3]."""

    def __init__(self, width=128, depth=6, heads=4, hidden=256, dropout=0.1):
        super().__init__()
        self.encoder = models.SpatioTemporalTransformer(width=width, depth=depth, heads=heads, hidden=hidden,
                                                        dropout=dropout, decoder_depth=0)
        for unused in ("pool_query", "pool", "head", "decoder", "decoder_norm", "predict"):
            delattr(self.encoder, unused)
        self.head = nn.Linear(width, 3)

    def forward(self, x):
        return self.head(self.encoder.tokens(x))

    def parameter_counts(self):
        head = sum(p.numel() for p in self.head.parameters())
        total = sum(p.numel() for p in self.parameters())
        return {"encoder": total - head, "regression head": head, "total": total}


def lift_input(views, min_conf=0.3):
    """Normalised 2D views [..., 48, 17, 3] (x, y, confidence; NaN if missing) -> float32 (x, y, visibility):
    joints with NaN coordinates or confidence below ``min_conf`` are invisible (x = y = 0, visibility 0)."""
    views = np.asarray(views, float)
    visible = np.isfinite(views[..., :2]).all(axis=-1) & (np.nan_to_num(views[..., 2]) >= min_conf)
    xy = np.where(visible[..., None], np.nan_to_num(views[..., :2]), 0.0)
    return np.concatenate([xy, visible[..., None].astype(float)], axis=-1).astype(np.float32)


# ---------------------------------------------------------------- augmentation and samples

def augment_limbs(sequence, rng, probability=0.5, max_degrees=15.0, times=GRID48):
    """Generic pose augmentation on a canonical 3D sequence [48, 17, 3]: with ``probability``, 1-2 random
    limbs rotate about their parent joint around a random axis by up to ``max_degrees``, over a random
    time span (0.1-0.6 s) with raised-cosine edges. Bone lengths are preserved. Returns (sequence, limbs)."""
    out = np.array(sequence, float)
    applied = []
    if rng.random() >= probability:
        return out, applied
    for name in rng.choice(list(LIMBS), size=int(rng.integers(1, 3)), replace=False):
        pivot_joint, joints = LIMBS[name]
        duration = rng.uniform(0.1, 0.6)
        start = rng.uniform(times[0], times[-1] - duration)
        weight = faults.ramp(times, start, start + duration, rise=0.05)
        rows = weight > 0
        if not rows.any():
            continue
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        degrees = rng.uniform(-max_degrees, max_degrees)
        pivot = (out[rows][:, [5, 6]].mean(axis=1) if pivot_joint == MID_SHOULDER else out[rows, pivot_joint])[:, None]
        angle = np.radians(degrees) * weight[rows][:, None]
        out[np.ix_(rows, joints)] = faults.rotate(out[np.ix_(rows, joints)], pivot, axis, angle)
        applied.append({"limb": str(name), "degrees": float(degrees), "frames": np.flatnonzero(rows).tolist()})
    return out, applied


def swap_wrists(view, rng, probability=0.1):
    """With ``probability``, swap the left and right wrist keypoints of a 2D view over a random span (2-12 frames)."""
    out = np.array(view, float)
    if rng.random() < probability:
        length = int(rng.integers(2, 13))
        start = int(rng.integers(0, len(out) - length + 1))
        span = slice(start, start + length)
        out[span, L_WRIST], out[span, R_WRIST] = out[span, R_WRIST].copy(), out[span, L_WRIST].copy()
    return out


def make_sample(sequences, metadata, row, rng, config):
    """(lifter input [48, 17, 3], canonical 3D target [48, 17, 3]) for one training trial."""
    target, _ = augment_limbs(sequences[row], rng, config.limb_probability, config.max_degrees)
    view = evaluate.view(target, metadata.loc[row], project.random_camera(rng))
    view = project.augment(view, rng, config.noise, config.dropout)
    view = swap_wrists(view, rng, config.swap_probability)
    return lift_input(view), target.astype(np.float32)


# ---------------------------------------------------------------- loss and training

def mpjpe(prediction, target):
    return (prediction - target).norm(dim=-1).mean()


def velocity_error(prediction, target):
    return ((prediction[:, 1:] - prediction[:, :-1]) - (target[:, 1:] - target[:, :-1])).norm(dim=-1).mean()


def bone_consistency(prediction):
    """Mean |L_t - mean_t L| over the predicted bones (``extract.EDGES``) of each sequence."""
    a, b = zip(*EDGES)
    lengths = (prediction[..., list(a), :] - prediction[..., list(b), :]).norm(dim=-1)        # [B, T, bones]
    return (lengths - lengths.mean(dim=1, keepdim=True)).abs().mean()


def lifter_loss(prediction, target, config):
    parts = {"mpjpe": mpjpe(prediction, target), "velocity": velocity_error(prediction, target),
             "bone": bone_consistency(prediction)}
    parts["loss"] = parts["mpjpe"] + config.velocity_weight * parts["velocity"] + config.bone_weight * parts["bone"]
    return parts


def lift(model, views, device=None, batch_size=256):
    """Lift normalised 2D views [n, 48, 17, 3] with ``model`` -> canonical 3D [n, 48, 17, 3] (float32)."""
    device = device or next(model.parameters()).device
    inputs = lift_input(views)
    out = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            out.append(model(torch.tensor(inputs[start:start + batch_size], device=device)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 48, 17, 3), np.float32)


def validation_pair(sequences, metadata, row, rng, config):
    """(lifter input, canonical 3D target) of one validation view."""
    return lift_input(evaluate.view(sequences[row], metadata.loc[row], project.random_camera(rng))), sequences[row]


def train_lifter(make_model, spl, train_rows, validation_rows, config=LifterConfig(), seed=0, run_dir=None,
                 device=None, log=print, sample=make_sample, validation_sample=validation_pair, loss=lifter_loss):
    """Train one lifter; returns (model in eval mode with the best weights, per-epoch history). ``sample``,
    ``validation_sample`` and ``loss`` replace the input and target pairs and the loss; a model with
    ``parameter_groups()`` sets its own learning rates."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    train.set_seed(seed)
    sequences, metadata = spl
    rng = np.random.default_rng(seed)
    model = make_model().to(device)
    groups = model.parameter_groups() if hasattr(model, "parameter_groups") else model.parameters()
    optimiser = torch.optim.AdamW(groups, lr=config.learning_rate, weight_decay=config.weight_decay)
    samples = len(train_rows) * config.samples_per_trial
    steps_per_epoch = max(1, samples // config.batch_size + (samples % config.batch_size >= config.min_batch))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda step: train.learning_rate_factor(step, steps_per_epoch, config))
    autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=config.amp and str(device).startswith("cuda"))
    validation_rng = np.random.default_rng([seed, 1000])
    validation_inputs, validation_targets = [], []
    for row in validation_rows:
        for _ in range(config.validation_views):
            inputs, target = validation_sample(sequences, metadata, row, validation_rng, config)
            validation_inputs.append(inputs)
            validation_targets.append(target)
    validation_inputs, validation_targets = np.array(validation_inputs), np.array(validation_targets, np.float32)

    def validation_mpjpe():
        model.eval()
        errors = []
        with torch.no_grad():
            for start in range(0, len(validation_inputs), 256):
                x = torch.tensor(validation_inputs[start:start + 256], device=device)
                y = torch.tensor(validation_targets[start:start + 256], device=device)
                errors.append(float(mpjpe(model(x).float(), y)) * len(x))
        return sum(errors) / len(validation_inputs)

    best, best_state, best_epoch, waited, history = np.inf, None, 0, 0, []
    started = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        model.train()
        order = rng.permutation(np.repeat(np.asarray(train_rows), config.samples_per_trial))
        totals = {}
        for start in range(0, len(order), config.batch_size):
            rows = order[start:start + config.batch_size]
            if len(rows) < config.min_batch:
                continue
            batch = [sample(sequences, metadata, row, rng, config) for row in rows]
            x = torch.tensor(np.stack([b[0] for b in batch]), device=device)
            y = torch.tensor(np.stack([b[1] for b in batch]), device=device)
            with autocast:
                prediction = model(x)
            parts = loss(prediction.float(), y, config)
            optimiser.zero_grad()
            parts["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip_norm)
            optimiser.step()
            scheduler.step()
            for key, value in parts.items():
                totals.setdefault(key, []).append(value.item())
        held = validation_mpjpe()
        history.append({"epoch": epoch, **{f"train_{k}": np.mean(v) for k, v in totals.items()},
                        "val_mpjpe": held, "learning_rate": scheduler.get_last_lr()[0],
                        "seconds": time.perf_counter() - started})
        if epoch % train.PROGRESS_EVERY == 0:
            log(f"  epoch {epoch}: validation MPJPE {held:.4f}, {time.perf_counter() - started:.0f} s")
        if held < best - 1e-5:
            best, best_state, best_epoch, waited = held, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            waited += 1
            if waited > config.patience and epoch >= config.min_epochs:
                break
    model.load_state_dict(best_state)
    model.eval()
    history = pd.DataFrame(history)
    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        history.round(5).to_csv(run_dir / "log.csv", index=False, lineterminator="\n")
        torch.save({"state_dict": best_state, "config": asdict(config), "seed": seed, "best_epoch": best_epoch,
                    "best_val_mpjpe": best}, run_dir / "model.pt")
    log(f"  trained {len(history)} epochs (best {best_epoch}, validation MPJPE {best:.3f} torso lengths) "
        f"in {time.perf_counter() - started:.0f} s")
    model.fold_info = {"epochs": int(len(history)), "best_epoch": int(best_epoch), "best_val_mpjpe": float(best),
                       "train_seconds": float(history.seconds.iloc[-1])}
    return model, history


# ---------------------------------------------------------------- runs

def run_dir(fold, seed=0):
    return train.RUNS / RUN_NAME / f"fold{fold}" / f"seed{seed}"


def load_lifter(fold, seed=0, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(run_dir(fold, seed) / "model.pt", map_location=device)
    model = Lifter().to(device)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


def with_visibility(sequences):
    sequences = np.asarray(sequences, np.float32)
    return np.concatenate([sequences, np.ones(sequences.shape[:-1] + (1,), np.float32)], axis=-1)


def lift_protocol(protocol, model, device=None):
    """The protocol with its 2D references and queries lifted to canonical 3D [n, 48, 17, 4] (visibility 1)."""
    return evaluate.Protocol(protocol.player, protocol.condition, with_visibility(lift(model, protocol.references, device)),
                             with_visibility(lift(model, protocol.queries, device)), protocol.info,
                             protocol.reference_trials)


# ---------------------------------------------------------------- evaluation

RESULTS = evaluate.RESULTS / "lifting"
GAUSSIAN_NORM = float(np.sqrt(8 / np.pi))          # E||n|| for 3D Gaussian noise of std 1 per coordinate


def procrustes_align(prediction, target):
    """Align each frame of ``prediction`` [..., J, 3] to ``target`` by scale, rotation and translation."""
    p_mean, t_mean = prediction.mean(axis=-2, keepdims=True), target.mean(axis=-2, keepdims=True)
    p, t = prediction - p_mean, target - t_mean
    u, s, vt = np.linalg.svd(np.einsum("...ji,...jk->...ik", p, t))
    sign = np.sign(np.linalg.det(np.einsum("...ji,...kj->...ik", vt, u)))
    d = np.ones(s.shape)
    d[..., -1] = sign
    rotation = np.einsum("...ji,...j,...kj->...ik", vt, d, u)                  # V D U^T
    scale = (s * d).sum(axis=-1) / np.maximum((p ** 2).sum(axis=(-2, -1)), 1e-12)
    return scale[..., None, None] * np.einsum("...jk,...ik->...ji", p, rotation) + t_mean


def joint_errors(prediction, target):
    """Per joint-frame Euclidean error [..., T, J] and its Procrustes-aligned version (PA)."""
    return (np.linalg.norm(prediction - target, axis=-1),
            np.linalg.norm(procrustes_align(prediction, target) - target, axis=-1))


def error_structure(errors):
    """How an error field e [N, T, J, 3] (one player's trials) behaves: autocorrelation over time at lag 1
    and 5 (raw, and with each series' mean over time removed), and the share of its energy that is
    constant per player (the mean over trials) and constant per trial (the mean over time)."""
    e = np.asarray(errors, float)

    def autocorrelation(x, lag):
        a, b = x[:, :-lag], x[:, lag:]
        return float((a * b).sum() / np.sqrt((a ** 2).sum() * (b ** 2).sum()))

    within = e - e.mean(axis=1, keepdims=True)
    energy = (e ** 2).sum()
    return {"autocorrelation lag 1": autocorrelation(e, 1), "autocorrelation lag 5": autocorrelation(e, 5),
            "within-trial autocorrelation lag 1": autocorrelation(within, 1),
            "within-trial autocorrelation lag 5": autocorrelation(within, 5),
            "share constant per player": float(len(e) * (e.mean(axis=0) ** 2).sum() / energy),
            "share constant per trial": float(e.shape[1] * (e.mean(axis=1) ** 2).sum() / energy)}


def lifting_errors(seed=evaluate.SEED, log=print):
    """Per test player (its fold's lifter) and camera condition: MPJPE and PA-MPJPE (torso lengths and cm)
    of the player's clean trials (references + clean queries of the protocol), the error structure, and
    the same structure for i.i.d. Gaussian noise with the same MPJPE. Saved to outputs/pose/results/lifting/."""
    sequences, metadata = evaluate.load_spl()
    rows = []
    for fold in json.loads(datasets.SPLITS.read_text(encoding="utf-8"))["folds"]:
        model = load_lifter(fold["fold"])
        player = fold["test"][0]
        for condition in evaluate.CONDITIONS:
            protocol = evaluate.cached_protocol(player, condition, None, seed)
            clean = (protocol.info.fault == "clean").to_numpy()
            trials = list(protocol.reference_trials) + protocol.info.base[clean].tolist()
            views = np.concatenate([protocol.references, protocol.queries[clean]])
            lifted, truth = lift(model, views).astype(float), sequences[trials]
            error, aligned = joint_errors(lifted, truth)
            torso_cm = metadata.loc[trials, "torso_ft"].to_numpy() * 30.48
            mpjpe_torso = float(error.mean())
            rng = np.random.default_rng([seed, evaluate.player_number(player), 7])
            iid = rng.normal(0.0, mpjpe_torso / GAUSSIAN_NORM, truth.shape)
            rows.append({"fold": fold["fold"], "test": player, "condition": condition, "trials": len(trials),
                         "MPJPE (torso)": mpjpe_torso, "PA-MPJPE (torso)": float(aligned.mean()),
                         "MPJPE (cm)": float((error.mean(axis=(1, 2)) * torso_cm).mean()),
                         "PA-MPJPE (cm)": float((aligned.mean(axis=(1, 2)) * torso_cm).mean()),
                         **{f"lifter: {k}": v for k, v in error_structure(lifted - truth).items()},
                         **{f"iid: {k}": v for k, v in error_structure(iid).items()}})
            log(f"lifter fold {fold['fold']} ({player}, {condition}): MPJPE {mpjpe_torso:.3f} torso, "
                f"PA {rows[-1]['PA-MPJPE (torso)']:.3f}")
    table = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / "errors.csv", index=False, lineterminator="\n")
    return table


def lifted_lofo(seed=evaluate.SEED, log=print):
    """Leave-one-fault-type-out (as pose_02 section 5) for B2 and B5-kNN on lifted 3D: fitted on the lifted
    training views of each fold, tested on the test player's lifted references and queries (fixed and
    random cameras); everything goes through that fold's own lifter."""
    import functools
    from courtvision.pose import baselines, dense

    @functools.lru_cache(maxsize=5)
    def lifter(fold):
        return load_lifter(fold)

    @functools.lru_cache(maxsize=8)
    def lifted(player, condition, fold):
        return lift_protocol(evaluate.cached_protocol(player, condition, None, seed), lifter(fold))

    @functools.lru_cache(maxsize=2)
    def training(fold_id, players):
        views, meta = evaluate.training_data(list(players), None, seed)
        return with_visibility(lift(lifter(fold_id), views)), meta

    def source(player, condition, spl, seed, fold=None):
        return lifted(player, condition, fold)

    def fit_b2(fold, held_out, spl, validation):
        return baselines.PCAMahalanobis().fit(*training(fold["fold"], tuple(fold["train"])), validation=validation)

    def fit_b5(fold, held_out, spl, validation):
        return dense.raw_scorer("knn").fit(*training(fold["fold"], tuple(fold["train"])), validation=validation)

    for name, fit in (("B2-lifted", fit_b2), ("B5-lifted-knn", fit_b5)):
        evaluate.lofo_evaluate(name, fit, protocols=source, log=log, extra={"lifter": RUN_NAME})


def phase_frames(sequence, times=GRID48):
    """Frames of load (deepest knee bend before release), set (halfway from load to release), release and
    follow-through (+0.25 s) in a canonical 3D sequence [48, 17, 3]."""
    from courtvision.pose import kinematics
    release = int(np.argmin(np.abs(times)))
    knees = np.nanmean([kinematics.knee_angle(sequence, side) for side in kinematics.SIDES], axis=0)
    load = int(np.nanargmin(knees[:release + 1]))
    return {"load": load, "set": int(round((load + release) / 2)), "release": release,
            "follow-through": int(np.argmin(np.abs(times - 0.25)))}


def inference_time(fold=0, repeats=50):
    """Median seconds to lift one shot [48, 17, 3] on each available device."""
    view = evaluate.cached_protocol("P0001", "random").queries[:1]
    timings = {}
    for device in (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]:
        model = load_lifter(fold, device=device)
        for _ in range(5):
            lift(model, view, device)
        samples = []
        for _ in range(repeats):
            if device == "cuda":
                torch.cuda.synchronize()
            tic = time.perf_counter()
            lift(model, view, device)
            if device == "cuda":
                torch.cuda.synchronize()
            samples.append(time.perf_counter() - tic)
        timings[device] = float(np.median(samples))
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "inference_time.json").write_text(json.dumps(timings, indent=1), encoding="utf-8")
    return timings


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["train", "errors", "downstream", "timing"])
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    def log(message):
        print(message, flush=True)

    if args.command == "errors":
        lifting_errors(log=log)
    elif args.command == "downstream":
        lifted_lofo(log=log)
    elif args.command == "timing":
        log(json.dumps(inference_time(), indent=1))
    else:
        spl = evaluate.load_spl()
        metadata = spl[1]
        log(f"Parameters: {Lifter().parameter_counts()}")
        for fold in json.loads(datasets.SPLITS.read_text(encoding="utf-8"))["folds"]:
            if fold["fold"] not in args.folds or (run_dir(fold["fold"]) / "model.pt").is_file():
                continue
            log(f"lifter fold {fold['fold']} (test {fold['test'][0]})")
            train_lifter(Lifter, spl, metadata.index[metadata.participant.isin(fold["train"])],
                         metadata.index[metadata.participant == fold["validation"][0]], LifterConfig(), 0,
                         run_dir(fold["fold"]), log=log)


if __name__ == "__main__":
    main()
