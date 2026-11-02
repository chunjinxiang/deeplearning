"""Reference-conditioned comparator: how does this shot differ from these K references, and where?

Unlike the encoders in ``models.py`` it is trained on the comparison task itself, with synthetic
faults as supervision, and is evaluated only on fault types it never trained on.

- Shared encoder: the v2 ``SpatioTemporalTransformer`` (initialised from its task 9 checkpoint for
  the player fold, fine-tuned), applied to the query and to each of K = 10 references.
- Optional B5 input: per query token, B5's dense Mahalanobis score against the references
  (``dense.raw_scorer``; log1p-scaled), concatenated to the token feature and mapped back to 128-d.
- 3 comparison blocks: cross-attention from every query token (t, j) to the reference tokens of the
  same joint j in all frames of all references, then spatial and temporal self-attention over the
  query tokens and an MLP (``models.SpatioTemporalBlock``); pre-LayerNorm, residuals.
- Heads: a per-token deviation logit [48, 17] (the deviation map); a shot logit from attention
  pooling over the map; fault-type logits (the training fault types + "clean").

Training (episodes, per player fold; ``train_comparator``):
- Episode: one training player; K = 10 clean reference shots; a clean query (a different shot) and
  two faulted copies of another different shot with the same training fault type and magnitudes
  m1 < m2 drawn uniformly in that fault's range. In ``mixed_camera_rate`` of the episodes every shot
  is seen by its own random virtual camera (the two faulted copies share one); otherwise one camera
  is shared by all. Keypoint noise and joint dropout as in ``train.py``; the B5 input is computed on
  the views before joint dropout.
- Loss: soft Dice + BCE on the token map (target: the fault's affected joints x frames, zeros for
  clean); BCE on the shot logit (faulted vs clean); margin ranking so shot(m2) > shot(m1); 0.2 x
  fault-type cross-entropy.
- AdamW (encoder 1e-4, new parts 3e-4), warm-up + cosine, bf16 autocast on CUDA, gradient
  clipping, early stopping on the loss of fixed validation episodes of the validation player
  (training fault types only). Logs and checkpoints in outputs/pose/runs/comparator-<config>/...
"""
import copy
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from courtvision.pose import dense, evaluate, faults, models, project, train

V2_VARIANT = "v2-stt-nce0"                      # task 9's selected v2 variant initialises the encoder
K = 10


class JointCrossAttention(nn.Module):
    """Every query token (t, j) attends to the reference tokens of joint j in all frames of all references."""

    def __init__(self, width=128, heads=4, dropout=0.1):
        super().__init__()
        self.query_norm, self.reference_norm = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, query, references, reference_invisible):
        """query [B, T, J, C]; references [B, K, T, J, C]; reference_invisible [B, K, T, J] -> [B, T, J, C]."""
        b, t, j, c = query.shape
        k = references.shape[1]
        q = self.query_norm(query).transpose(1, 2).reshape(b * j, t, c)
        r = self.reference_norm(references).permute(0, 3, 1, 2, 4).reshape(b * j, k * t, c)
        hidden = reference_invisible.permute(0, 3, 1, 2).reshape(b * j, k * t)
        hidden = hidden & ~hidden.all(dim=1, keepdim=True)
        out = self.attention(q, r, r, key_padding_mask=hidden, need_weights=False)[0]
        return query + self.drop(out.reshape(b, j, t, c).transpose(1, 2))


def encoder_parameters(encoder):
    """The parts of a ``SpatioTemporalTransformer`` that produce token features (no pooling, head or decoder)."""
    modules = [encoder.input, encoder.blocks, encoder.norm]
    return [p for m in modules for p in m.parameters()] + [encoder.mask_token, encoder.joint_embedding,
                                                          encoder.frame_embedding]


class Comparator(nn.Module):
    def __init__(self, fault_types, encoder=None, use_b5=True, width=128, heads=4, hidden=256, depth=3, dropout=0.1):
        super().__init__()
        self.fault_types = list(fault_types)
        self.encoder = encoder or models.SpatioTemporalTransformer(width=width, heads=heads, hidden=hidden)
        self.use_b5 = use_b5
        self.merge = nn.Linear(width + 1, width) if use_b5 else None
        self.cross = nn.ModuleList(JointCrossAttention(width, heads, dropout) for _ in range(depth))
        self.blocks = nn.ModuleList(models.SpatioTemporalBlock(width, heads, hidden, dropout) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.token_head = nn.Linear(width, 1)
        self.pool_weight = nn.Linear(width, 1)
        self.shot_scale, self.shot_bias = nn.Parameter(torch.ones(())), nn.Parameter(torch.zeros(()))
        self.type_query = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.type_pool = nn.MultiheadAttention(width, heads, batch_first=True)
        self.type_head = nn.Linear(width, len(self.fault_types) + 1)          # + "clean" (class 0)

    @classmethod
    def from_v2(cls, fold, seed, fault_types, device="cpu", **kwargs):
        """Comparator whose encoder starts from the task 9 v2 checkpoint of this fold and seed."""
        encoder = models.SpatioTemporalTransformer()
        checkpoint = torch.load(train.RUNS / V2_VARIANT / f"fold{fold}" / f"seed{seed}" / "model.pt", map_location=device)
        encoder.load_state_dict(checkpoint["state_dict"])
        return cls(fault_types, encoder=encoder, **kwargs)

    def encode(self, sequences):
        """[N, T, J, 3] -> token features [N, T, J, C] and invisible [N, T, J]."""
        return self.encoder.tokens(sequences), self.encoder.invisible(sequences)

    def forward(self, queries, references, b5=None, reference_tokens=None):
        """queries [B, Q, T, J, 3] (Q queries share the B-th reference set); references [B, K, T, J, 3];
        b5 [B, Q, T, J] (log1p B5 scores, if ``use_b5``). Returns map [B, Q, T, J], shot [B, Q], fault_type [B, Q, F+1]."""
        b, q_count, t, j, _ = queries.shape
        k = references.shape[1]
        if reference_tokens is None:
            reference_tokens = self.encode(references.reshape(b * k, t, j, -1))
        tokens, invisible_refs = reference_tokens
        tokens = tokens.reshape(b, 1, k, t, j, -1).expand(b, q_count, k, t, j, tokens.shape[-1]).reshape(b * q_count, k, t, j, -1)
        invisible_refs = invisible_refs.reshape(b, 1, k, t, j).expand(b, q_count, k, t, j).reshape(b * q_count, k, t, j)
        flat = queries.reshape(b * q_count, t, j, -1)
        h, invisible = self.encode(flat)
        if self.use_b5:
            h = self.merge(torch.cat([h, b5.reshape(b * q_count, t, j, 1).to(h.dtype)], dim=-1))
        for cross, block in zip(self.cross, self.blocks):
            h = block(cross(h, tokens, invisible_refs), invisible)
        h = self.norm(h)
        logits = self.token_head(h).squeeze(-1)                                   # [BQ, T, J]
        hidden = invisible.reshape(b * q_count, -1)
        hidden = hidden & ~hidden.all(dim=1, keepdim=True)
        weights = torch.softmax(self.pool_weight(h).squeeze(-1).reshape(b * q_count, -1)
                                .float().masked_fill(hidden, float("-inf")), dim=1)
        shot = self.shot_scale * (weights * logits.reshape(b * q_count, -1).float()).sum(dim=1) + self.shot_bias
        flat_h = h.reshape(b * q_count, t * j, -1)
        pooled = self.type_pool(self.type_query.expand(b * q_count, -1, -1).to(flat_h.dtype), flat_h, flat_h,
                                key_padding_mask=hidden, need_weights=False)[0][:, 0]
        return {"map": logits.reshape(b, q_count, t, j), "shot": shot.reshape(b, q_count),
                "fault_type": self.type_head(pooled).reshape(b, q_count, -1)}

    def parameter_counts(self):
        encoder = sum(p.numel() for p in encoder_parameters(self.encoder))
        own = sum(p.numel() for name, p in self.named_parameters() if not name.startswith("encoder."))
        return {"encoder (token features)": encoder, "comparator (blocks + heads)": own, "total used": encoder + own}


def b5_input(queries, references):
    """log1p of B5's dense Mahalanobis map of each query [Q, T, J] against the references (NaN -> 0)."""
    maps = dense.DenseScorer(dense.RawTokens(), "mahalanobis").deviation_map(np.asarray(queries), np.asarray(references))
    return np.log1p(np.nan_to_num(maps, nan=0.0)).astype(np.float32)


# ---------------------------------------------------------------- episodes

RANGES = {kind: (min(abs(m) for m in values if m), max(abs(m) for m in values)) for kind, values in faults.MAGNITUDES.items()}
SIGNED = {"timing_shift"}


@dataclass
class ComparatorConfig:
    use_b5: bool = True
    mixed_camera_rate: float = 0.5
    epochs: int = 80
    warmup_epochs: int = 3
    episodes_per_epoch: int = 256
    batch_episodes: int = 8
    encoder_learning_rate: float = 1e-4
    learning_rate: float = 3e-4
    weight_decay: float = 0.05
    clip_norm: float = 1.0
    patience: int = 12
    validation_episodes: int = 192
    noise: float = 0.01
    dropout: float = 0.05
    min_gap: float = 0.15                 # m2 - m1 >= min_gap x the fault's range
    margin: float = 1.0
    type_weight: float = 0.2
    workers: int = 4
    amp: bool = True


CONFIGS = {"base": ComparatorConfig(), "no-b5": ComparatorConfig(use_b5=False),
           "shared-camera": ComparatorConfig(mixed_camera_rate=0.0)}


def sample_magnitudes(kind, rng, min_gap=0.15):
    """Two magnitudes |m1| < |m2|, uniform in the fault's range and at least ``min_gap`` of the range apart."""
    low, high = RANGES[kind]
    while True:
        a, b = np.sort(rng.uniform(low, high, 2))
        if b - a >= min_gap * (high - low):
            break
    sign = rng.choice([-1.0, 1.0]) if kind in SIGNED else 1.0
    return float(sign * a), float(sign * b)


def make_episode(sequences, metadata, rows, train_faults, rng, mixed_camera_rate=0.5, noise=0.0, dropout=0.0,
                 min_gap=0.15, k=K):
    """One episode from ``rows`` (one player's trial indices): K references, a clean query and two faulted copies.

    Returns model inputs (queries [3, T, J, 3]: clean, m1, m2; references [K, T, J, 3]), the B5 input
    [3, T, J], targets (map [3, T, J], shot [3], fault type [3]) and a description.
    """
    chosen = rng.choice(np.asarray(rows), k + 2, replace=False)
    reference_rows, clean_row, base_row = chosen[:k], chosen[k], chosen[k + 1]
    kind = train_faults[rng.integers(len(train_faults))]
    m1, m2 = sample_magnitudes(kind, rng, min_gap)
    mixed = rng.random() < mixed_camera_rate
    shared = project.random_camera(rng)

    def camera():
        return project.random_camera(rng) if mixed else shared

    def view(sequence, row, cam):
        return project.augment(evaluate.view(sequence, metadata.loc[row], cam), rng, noise, 0.0)

    references = [view(sequences[r], r, camera()) for r in reference_rows]
    clean = view(sequences[clean_row], clean_row, camera())
    fault_camera = camera()
    torso_cm = metadata.loc[base_row, "torso_ft"] * 30.48
    faulted = [view(faults.inject(sequences[base_row], kind, m, torso_cm=torso_cm)[0], base_row, fault_camera)
               for m in (m1, m2)]
    queries = np.array([clean, *faulted])
    b5 = b5_input(queries, np.array(references))
    queries = np.array([project.augment(q, rng, 0.0, dropout) for q in queries])
    references = np.array([project.augment(r, rng, 0.0, dropout) for r in references])
    type_index = 1 + train_faults.index(kind)
    return {"queries": train.model_input(queries), "references": train.model_input(references), "b5": b5,
            "map": np.array([np.zeros((48, 17)), evaluate.affected_mask(kind, m1),
                             evaluate.affected_mask(kind, m2)], np.float32),
            "shot": np.array([0.0, 1.0, 1.0], np.float32), "fault_type": np.array([0, type_index, type_index]),
            "magnitude": np.array([0.0, abs(m1), abs(m2)], np.float32),
            "info": {"player": metadata.loc[base_row, "participant"], "references": reference_rows.tolist(),
                     "clean": int(clean_row), "base": int(base_row), "fault": kind, "m1": m1, "m2": m2,
                     "mixed_cameras": bool(mixed)}}


class EpisodeStream(torch.utils.data.IterableDataset):
    """Endless seeded episodes from the given players (each DataLoader worker has its own stream)."""

    def __init__(self, spl, rows_by_player, train_faults, config, seed):
        self.sequences, self.metadata = spl
        self.rows_by_player, self.train_faults, self.config, self.seed = rows_by_player, list(train_faults), config, seed

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, 3000, worker.id if worker else 0])
        players = sorted(self.rows_by_player)
        while True:
            player = players[rng.integers(len(players))]
            episode = make_episode(self.sequences, self.metadata, self.rows_by_player[player], self.train_faults, rng,
                                   self.config.mixed_camera_rate, self.config.noise, self.config.dropout,
                                   self.config.min_gap)
            episode.pop("info")
            yield episode


# ---------------------------------------------------------------- loss and training

def soft_dice(logits, target, eps=1.0):
    """Soft Dice loss over a whole batch of maps (sums over all queries, so clean queries with an empty
    target only add false-positive mass instead of an unreachable per-query term)."""
    p = torch.sigmoid(logits)
    return 1 - (2 * (p * target).sum() + eps) / (p.sum() + target.sum() + eps)


def comparator_loss(out, batch, config):
    """Loss parts for a batch of episodes (queries ordered clean, m1, m2)."""
    logits, target = out["map"].float(), batch["map"]
    parts = {"dice": soft_dice(logits, target),
             "map_bce": F.binary_cross_entropy_with_logits(logits, target),
             "shot_bce": F.binary_cross_entropy_with_logits(out["shot"].float(), batch["shot"]),
             "ranking": F.margin_ranking_loss(out["shot"][:, 2].float(), out["shot"][:, 1].float(),
                                              torch.ones_like(out["shot"][:, 1]).float(), margin=config.margin),
             "type_ce": F.cross_entropy(out["fault_type"].float().reshape(-1, out["fault_type"].shape[-1]),
                                        batch["fault_type"].reshape(-1))}
    parts["loss"] = (parts["dice"] + parts["map_bce"] + parts["shot_bce"] + parts["ranking"]
                     + config.type_weight * parts["type_ce"])
    return parts


def stack(episodes):
    return {key: torch.tensor(np.stack([e[key] for e in episodes])) for key in episodes[0] if key != "info"}


def train_comparator(make_model, spl, train_rows, validation_rows, train_faults, config=ComparatorConfig(), seed=0,
                     run_dir=None, device=None, log=print):
    """Train one comparator; returns (model in eval mode with the best weights, per-epoch history)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    train.set_seed(seed)
    sequences, metadata = spl
    model = make_model().to(device)
    encoder_ids = {id(p) for p in encoder_parameters(model.encoder)}
    used = [p for name, p in model.named_parameters() if not name.startswith("encoder.")]
    optimiser = torch.optim.AdamW([{"params": encoder_parameters(model.encoder), "lr": config.encoder_learning_rate},
                                   {"params": [p for p in used if id(p) not in encoder_ids], "lr": config.learning_rate}],
                                  weight_decay=config.weight_decay)
    steps_per_epoch = config.episodes_per_epoch // config.batch_episodes
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda step: train.learning_rate_factor(step, steps_per_epoch, config))
    rows_by_player = {p: np.asarray(g.index) for p, g in metadata.loc[train_rows].groupby("participant")}
    stream = EpisodeStream(spl, rows_by_player, train_faults, config, seed)
    loader = iter(torch.utils.data.DataLoader(stream, batch_size=config.batch_episodes, num_workers=config.workers,
                                              persistent_workers=config.workers > 0))
    validation_rng = np.random.default_rng([seed, 2000])
    validation = [make_episode(sequences, metadata, np.asarray(validation_rows), list(train_faults), validation_rng,
                               config.mixed_camera_rate, min_gap=config.min_gap)
                  for _ in range(config.validation_episodes)]
    autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=config.amp and str(device).startswith("cuda"))

    def run(batch):
        batch = {key: value.to(device) for key, value in batch.items()}
        with autocast:
            out = model(batch["queries"], batch["references"], batch["b5"] if config.use_b5 else None)
        return out, comparator_loss(out, batch, config)

    def validation_loss():
        model.eval()
        totals, shots, labels = {}, [], []
        with torch.no_grad():
            for start in range(0, len(validation), config.batch_episodes):
                batch = stack(validation[start:start + config.batch_episodes])
                out, parts = run(batch)
                for key, value in parts.items():
                    totals.setdefault(key, []).append(float(value) * len(batch["shot"]))
                shots.append(out["shot"].float().cpu().numpy().ravel())
                labels.append(batch["shot"].numpy().ravel())
        held = {key: sum(values) / len(validation) for key, values in totals.items()}
        shots, labels = np.concatenate(shots), np.concatenate(labels)
        held["shot_auc"] = evaluate.auc(shots[labels == 0], shots[labels == 1])
        return held

    best, best_state, best_epoch, waited, history = np.inf, None, 0, 0, []
    started = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        model.train()
        totals = {}
        for _ in range(steps_per_epoch):
            _, parts = run(next(loader))
            optimiser.zero_grad()
            parts["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip_norm)
            optimiser.step()
            scheduler.step()
            for key, value in parts.items():
                totals.setdefault(key, []).append(value.item())
        held = validation_loss()
        history.append({"epoch": epoch, **{f"train_{key}": np.mean(v) for key, v in totals.items()},
                        **{f"val_{key}": v for key, v in held.items()},
                        "learning_rate": scheduler.get_last_lr()[1], "seconds": time.perf_counter() - started})
        if held["loss"] < best - 1e-4:
            best, best_state, best_epoch, waited = held["loss"], copy.deepcopy(model.state_dict()), epoch, 0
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
                    "best_val_loss": best, "train_faults": list(train_faults)}, run_dir / "model.pt")
    log(f"  trained {len(history)} epochs (best {best_epoch}, validation loss {best:.3f}) "
        f"in {time.perf_counter() - started:.0f} s")
    model.fold_info = {"epochs": int(len(history)), "best_epoch": int(best_epoch), "best_val_loss": float(best),
                       "train_seconds": float(history.seconds.iloc[-1])}
    return model, history


# ---------------------------------------------------------------- scoring and runs

def run_dir(config_name, held_out, fold, seed):
    return train.RUNS / f"comparator-{config_name}" / f"heldout-{held_out or 'none'}" / f"fold{fold}" / f"seed{seed}"


class ComparatorScorer(evaluate.Scorer):
    """A trained comparator on the evaluation protocol: shot logit as the score, token logits as the map."""

    def __init__(self, config_name="base", held_out=None, seed=0, device=None, chunk=32):
        self.config_name, self.held_out, self.training_seed, self.chunk = config_name, held_out, seed, chunk
        self.config = CONFIGS[config_name if config_name in CONFIGS else "base"]
        self.train_faults = [f for f in faults.FAULTS if f != held_out]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.name = f"comparator-{config_name}-seed{seed}"

    def fit_fold(self, fold, spl, train_if_missing=True, log=print):
        """Load this fold's checkpoint, or train it first (on the fold's training players)."""
        path = run_dir(self.config_name, self.held_out, fold["fold"], self.training_seed)
        if (path / "model.pt").is_file():
            checkpoint = torch.load(path / "model.pt", map_location=self.device)
            assert checkpoint["train_faults"] == self.train_faults, "checkpoint trained on other fault types"
            self.model = Comparator(self.train_faults, use_b5=self.config.use_b5).to(self.device)
            self.model.load_state_dict(checkpoint["state_dict"])
            history = pd.read_csv(path / "log.csv")
            self.fold_info = {"epochs": int(len(history)), "best_epoch": int(checkpoint["best_epoch"]),
                              "best_val_loss": float(checkpoint["best_val_loss"]),
                              "train_seconds": float(history.seconds.iloc[-1])}
        elif train_if_missing:
            metadata = spl[1]
            train_rows = metadata.index[metadata.participant.isin(fold["train"])]
            validation_rows = metadata.index[metadata.participant == fold["validation"][0]]
            self.model, _ = train_comparator(
                lambda: Comparator.from_v2(fold["fold"], self.training_seed, self.train_faults, use_b5=self.config.use_b5),
                spl, train_rows, validation_rows, self.train_faults, self.config, self.training_seed, path, self.device, log)
            self.fold_info = self.model.fold_info
        else:
            raise FileNotFoundError(path / "model.pt")
        self.model.eval()
        return self

    def outputs(self, queries, references):
        """(shot logits [N], token logits [N, T, J]) for queries [N, T, J, 3] against references [K, T, J, 3]."""
        queries, references = np.asarray(queries), np.asarray(references)
        reference_input = torch.tensor(train.model_input(references), device=self.device)[None]
        shots, maps = [], []
        with torch.no_grad():
            reference_tokens = self.model.encode(reference_input[0])
            for start in range(0, len(queries), self.chunk):
                part = queries[start:start + self.chunk]
                b5 = torch.tensor(b5_input(part, references), device=self.device)[None] if self.config.use_b5 else None
                out = self.model(torch.tensor(train.model_input(part), device=self.device)[None], reference_input, b5,
                                 reference_tokens=reference_tokens)
                shots.append(out["shot"][0].float().cpu().numpy())
                maps.append(out["map"][0].float().cpu().numpy())
        return np.concatenate(shots), np.concatenate(maps)

    def score(self, queries, references):
        return self.outputs(queries, references)[0]

    def deviation_map(self, queries, references):
        return self.outputs(queries, references)[1]

    @property
    def parameters(self):
        return self.model.parameter_counts()["total used"]


def baseline_fitters(seeds=(0, 1, 2)):
    """name -> fit_scorer(fold, held_out, spl, validation) for B2, B5 (both scorings) and v2 on the same LOFO sets."""
    from courtvision.pose import baselines

    def fit_standard(make):
        def fit(fold, held_out, spl, validation):
            train_views, train_meta = evaluate.training_data(fold["train"], spl)
            return make().fit(train_views, train_meta, validation=validation)
        return fit

    fitters = {"B2-PCA-Mahalanobis": fit_standard(baselines.PCAMahalanobis),
               "B5-dense-raw-maha": fit_standard(lambda: dense.raw_scorer("mahalanobis")),
               "B5-dense-raw-knn": fit_standard(lambda: dense.raw_scorer("knn"))}
    for seed in seeds:
        fitters[f"v2-stt-nce0-maha-seed{seed}"] = fit_standard(lambda seed=seed: dense.v2_scorer("v2-stt-nce0", seed, reuse=True))
    return fitters


def inference_time(config_name="base", held_out="elbow_flare", fold=0, seed=0, repeats=50):
    """Median seconds per shot (1 query + K references, B5 input included) on each available device."""
    import json
    from courtvision.pose import datasets
    protocol = evaluate.cached_protocol("P0001", "fixed")
    query, references = protocol.queries[:1], protocol.references[:K]
    fold_spec = json.loads(datasets.SPLITS.read_text(encoding="utf-8"))["folds"][fold]
    timings = {}
    for device in (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]:
        scorer = ComparatorScorer(config_name, held_out, seed, device=device).fit_fold(fold_spec, None, train_if_missing=False)
        for _ in range(5):
            scorer.score(query, references)                                    # warm-up
        samples = []
        for _ in range(repeats):
            if device == "cuda":
                torch.cuda.synchronize()
            tic = time.perf_counter()
            scorer.score(query, references)
            if device == "cuda":
                torch.cuda.synchronize()
            samples.append(time.perf_counter() - tic)
        timings[device] = float(np.median(samples))
    return timings


def main():
    import argparse
    import json
    from courtvision.pose import datasets
    parser = argparse.ArgumentParser(description="Comparator: train, evaluate leave-one-fault-type-out, baselines, timing.")
    parser.add_argument("command", choices=["train", "evaluate", "baselines", "timing"])
    parser.add_argument("--config", default="base", choices=list(CONFIGS) + ["all-faults"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--held-out", nargs="+", default=list(faults.FAULTS))
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()
    folds = [f for f in json.loads(datasets.SPLITS.read_text(encoding="utf-8"))["folds"] if f["fold"] in args.folds]
    held_out = [None] if args.config == "all-faults" else args.held_out
    if args.command == "train":                        # checkpoints only; existing ones are skipped
        spl = evaluate.load_spl()
        for fold in folds:
            for fault in held_out:
                print(f"comparator-{args.config} seed {args.seed}: fold {fold['fold']}, held out {fault}", flush=True)
                ComparatorScorer(args.config, fault, args.seed).fit_fold(fold, spl)
    elif args.command == "evaluate":
        subset = sorted(args.folds) != [0, 1, 2, 3, 4]
        name = f"comparator-{args.config}-seed{args.seed}" + (f"-folds{''.join(map(str, sorted(args.folds)))}" if subset else "")
        model_fault = (lambda h: None) if args.config == "all-faults" else (lambda h: h)

        def fit(fold, held, spl, validation):
            return ComparatorScorer(args.config, model_fault(held), args.seed).fit_fold(fold, spl, train_if_missing=False)

        evaluate.lofo_evaluate(name, fit, args.held_out, extra={"config": args.config, "training_seed": args.seed},
                               folds=args.folds)
    elif args.command == "baselines":
        for name, fit in baseline_fitters().items():
            evaluate.lofo_evaluate(name, fit, args.held_out)
    else:
        timings = inference_time()
        evaluate.LOFO_RESULTS.mkdir(parents=True, exist_ok=True)
        (evaluate.LOFO_RESULTS / "inference_time.json").write_text(json.dumps(timings, indent=1), encoding="utf-8")
        print(json.dumps(timings, indent=1))


if __name__ == "__main__":
    main()
