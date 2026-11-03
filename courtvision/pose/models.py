"""Pose encoders and the Scorer wrapper that puts them on the shared evaluation protocol.

v1 ``TemporalCNN``: input [B, 48, 17, 3] (x, y, visibility) -> 51 channels over 48 frames; a stem
Conv1d, then 4 residual blocks (Conv1d k=5, BatchNorm, GELU, dropout 0.1; channels 64, 64, 128,
128; temporal stride 2 in blocks 3 and 4); global average pooling; Linear to a 128-d L2-normalised
embedding. A 2-layer projection head (``head``) is used only by the contrastive loss.

``EncoderScorer`` trains an encoder per fold with ``train.train_encoder`` and scores a query as the
mean cosine distance of its embedding to the 3 nearest reference embeddings.

Training variants (``VARIANTS``; pose_02 section 2.2) change only the objective of the same CNN:
single-player batches and/or masked motion modelling (``MaskedTemporalCNN``); each is scored with
cosine kNN and with Mahalanobis distance (``scoring``), on the same checkpoints.

Usage: python -m courtvision.pose.models v1 [--lambda-id 0 0.25] [--seeds 0 1 2] [--reuse]
       python -m courtvision.pose.models objectives [--variants ...] [--seeds 0 1 2]
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from courtvision.pose import baselines, datasets, evaluate, train


class ResidualBlock(nn.Module):
    def __init__(self, channels_in, channels_out, stride=1, dropout=0.1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(channels_in, channels_out, 5, stride=stride, padding=2), nn.BatchNorm1d(channels_out),
            nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(channels_out, channels_out, 5, padding=2), nn.BatchNorm1d(channels_out))
        self.skip = (nn.Identity() if stride == 1 and channels_in == channels_out else
                     nn.Sequential(nn.Conv1d(channels_in, channels_out, 1, stride=stride), nn.BatchNorm1d(channels_out)))
        self.activation = nn.GELU()

    def forward(self, x):
        return self.activation(self.body(x) + self.skip(x))


class TemporalCNN(nn.Module):
    """v1 encoder: [B, 48, 17, 3] -> 128-d unit-length embedding; ``head`` is the projection head."""

    def __init__(self, joints=17, channels=3, width=(64, 64, 128, 128), strides=(1, 1, 2, 2), embedding=128,
                 dropout=0.1):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(joints * channels, width[0], 5, padding=2),
                                  nn.BatchNorm1d(width[0]), nn.GELU())
        blocks, previous = [], width[0]
        for channels_out, stride in zip(width, strides):
            blocks.append(ResidualBlock(previous, channels_out, stride, dropout))
            previous = channels_out
        self.blocks = nn.Sequential(*blocks)
        self.embed = nn.Linear(previous, embedding)
        self.head = nn.Sequential(nn.Linear(embedding, embedding), nn.GELU(), nn.Linear(embedding, embedding))

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)                   # [B, 48, 51] -> [B, 51, 48]
        x = self.blocks(self.stem(x)).mean(dim=2)          # global average pooling over time
        return F.normalize(self.embed(x), dim=1)

    def parameter_counts(self):
        head = sum(p.numel() for p in self.head.parameters())
        total = sum(p.numel() for p in self.parameters())
        return {"encoder": total - head, "projection_head": head, "total": total}


class MaskedTemporalCNN(TemporalCNN):
    """TemporalCNN plus a light decoder for masked motion modelling (training only).

    The decoder reconstructs x, y of every joint-frame from the 128-d embedding, so the embedding itself
    must carry the detail: Linear(128 -> 64 x 12), 2 transposed-conv blocks (stride 2, BN, GELU:
    12 -> 24 -> 48 frames), then a 1x1 conv to 34 channels.
    """

    def __init__(self, joints=17, embedding=128, decoder_width=64, **kwargs):
        super().__init__(joints=joints, embedding=embedding, **kwargs)
        self.joints, self.decoder_width = joints, decoder_width
        self.decoder_input = nn.Linear(embedding, decoder_width * 12)
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(decoder_width, decoder_width, 4, stride=2, padding=1), nn.BatchNorm1d(decoder_width),
            nn.GELU(),
            nn.ConvTranspose1d(decoder_width, decoder_width, 4, stride=2, padding=1), nn.BatchNorm1d(decoder_width),
            nn.GELU(),
            nn.Conv1d(decoder_width, joints * 2, 1))

    def reconstruct(self, embedding):
        """[B, 128] -> predicted x, y [B, 48, 17, 2]."""
        h = self.decoder_input(embedding).view(len(embedding), self.decoder_width, 12)
        return self.decoder(h).transpose(1, 2).reshape(len(embedding), 48, self.joints, 2)

    def masked_forward(self, x, mask):
        """Masked joint-frames are zeroed like dropped joints; returns (embedding, predicted x, y)."""
        embedding = self(x.masked_fill(mask[..., None], 0.0))
        return embedding, self.reconstruct(embedding)

    def parameter_counts(self):
        counts = super().parameter_counts()
        decoder = sum(p.numel() for p in [*self.decoder_input.parameters(), *self.decoder.parameters()])
        return {**counts, "encoder": counts["encoder"] - decoder, "decoder": decoder}


class SpatioTemporalBlock(nn.Module):
    """Pre-LN spatial attention over the joints of each frame, temporal attention over the frames of each
    joint, then an MLP; residuals and dropout. ``invisible`` tokens [B, T, J] are left out as keys."""

    def __init__(self, width=128, heads=4, hidden=256, dropout=0.1):
        super().__init__()
        self.spatial_norm, self.temporal_norm, self.mlp_norm = nn.LayerNorm(width), nn.LayerNorm(width), nn.LayerNorm(width)
        self.spatial = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.temporal = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, width))
        self.drop = nn.Dropout(dropout)

    @staticmethod
    def attend(attention, norm, x, keys_hidden):
        """Self-attention over the second axis of x [N, L, C]; rows whose keys are all hidden see every key."""
        keys_hidden = keys_hidden & ~keys_hidden.all(dim=1, keepdim=True)
        h = norm(x)
        return attention(h, h, h, key_padding_mask=keys_hidden, need_weights=False)[0]

    def forward(self, x, invisible):
        b, t, j, c = x.shape
        spatial = self.attend(self.spatial, self.spatial_norm, x.reshape(b * t, j, c), invisible.reshape(b * t, j))
        x = x + self.drop(spatial).reshape(b, t, j, c)
        by_joint = x.transpose(1, 2).reshape(b * j, t, c)
        temporal = self.attend(self.temporal, self.temporal_norm, by_joint, invisible.transpose(1, 2).reshape(b * j, t))
        x = x + self.drop(temporal).reshape(b, j, t, c).transpose(1, 2)
        return x + self.drop(self.mlp(self.mlp_norm(x)))


class SpatioTemporalTransformer(nn.Module):
    """v2 encoder: [B, 48, 17, 3] (x, y, visibility) -> token features [B, 48, 17, 128].

    Linear(3, 128) + learned joint-id and frame embeddings; invisible (visibility 0) and masked tokens
    get a learned mask token as input, and invisible tokens are left out of attention as keys. 6
    spatio-temporal blocks and a final LayerNorm give ``tokens``. ``forward`` returns an
    attention-pooled (learned query over the visible tokens) L2-normalised 128-d embedding, used only
    for identity and the optional contrastive term (through ``head``). Training only: a 2-block
    decoder on the token features predicts x, y of every joint-frame (``masked_forward``).
    """

    def __init__(self, joints=17, frames=48, width=128, depth=6, heads=4, hidden=256, dropout=0.1, decoder_depth=2):
        super().__init__()
        self.input = nn.Linear(3, width)
        self.mask_token = nn.Parameter(torch.randn(width) * 0.02)
        self.joint_embedding = nn.Parameter(torch.randn(joints, width) * 0.02)
        self.frame_embedding = nn.Parameter(torch.randn(frames, width) * 0.02)
        self.input_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(SpatioTemporalBlock(width, heads, hidden, dropout) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.pool_query = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.pool = nn.MultiheadAttention(width, heads, batch_first=True)
        self.head = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        self.decoder = nn.ModuleList(SpatioTemporalBlock(width, heads, hidden, dropout) for _ in range(decoder_depth))
        self.decoder_norm = nn.LayerNorm(width)
        self.predict = nn.Linear(width, 2)

    @staticmethod
    def invisible(x):
        return x[..., 2] <= 0

    def tokens(self, x, mask=None):
        """Token features [B, 48, 17, 128]; ``mask`` [B, 48, 17] marks tokens hidden by masked modelling."""
        invisible = self.invisible(x)
        unknown = invisible if mask is None else invisible | mask
        embedded = self.input(x)
        h = torch.where(unknown[..., None], self.mask_token.to(embedded.dtype), embedded)
        h = self.input_drop(h + self.joint_embedding + self.frame_embedding[:, None])
        for block in self.blocks:
            h = block(h, invisible)
        return self.norm(h)

    def pooled(self, tokens, invisible):
        b, t, j, c = tokens.shape
        hidden = invisible.reshape(b, t * j)
        hidden = hidden & ~hidden.all(dim=1, keepdim=True)
        flat = tokens.reshape(b, t * j, c)
        pooled = self.pool(self.pool_query.expand(b, -1, -1).to(flat.dtype), flat, flat,
                           key_padding_mask=hidden, need_weights=False)[0]
        return F.normalize(pooled[:, 0], dim=1)

    def forward(self, x):
        return self.pooled(self.tokens(x), self.invisible(x))

    def masked_forward(self, x, mask):
        """(pooled embedding, predicted x, y [B, 48, 17, 2]) with ``mask``ed tokens replaced by the mask token."""
        invisible = self.invisible(x)
        tokens = self.tokens(x, mask)
        h = tokens
        for block in self.decoder:
            h = block(h, invisible)
        return self.pooled(tokens, invisible), self.predict(self.decoder_norm(h))

    def parameter_counts(self):
        def count(*modules):
            return sum(p.numel() for m in modules for p in m.parameters())
        head, decoder = count(self.head), count(self.decoder, self.decoder_norm, self.predict)
        total = count(self)
        return {"encoder": total - head - decoder, "projection_head": head, "decoder": decoder, "total": total}


MODELS = {"v1-tcnn": TemporalCNN, "tcnn-masked": MaskedTemporalCNN, "v2-stt": SpatioTemporalTransformer}


# Training variants compared in pose_02 section 2.2: run name -> (architecture, training configuration).
VARIANTS = {
    "v1-tcnn-lid0": ("v1-tcnn", train.TrainConfig()),
    "v1-tcnn-lid0.25": ("v1-tcnn", train.TrainConfig(lambda_id=0.25)),
    "e2-single": ("v1-tcnn", train.TrainConfig(batching="single_player")),
    "e3-mask-nce0": ("tcnn-masked", train.TrainConfig(objective="masked", lambda_nce=0.0)),
    "e3-mask-nce0.5": ("tcnn-masked", train.TrainConfig(objective="masked", lambda_nce=0.5)),
    "e4-single-mask-nce0.5": ("tcnn-masked", train.TrainConfig(objective="masked", lambda_nce=0.5,
                                                               batching="single_player")),
    # v2 (pose_02 section 3): masked motion modelling, early stopping on validation reconstruction.
    "v2-stt-nce0": ("v2-stt", train.TrainConfig(objective="masked", lambda_nce=0.0, learning_rate=3e-4,
                                                 stop_on="recon", amp=True)),
    "v2-stt-nce0.1": ("v2-stt", train.TrainConfig(objective="masked", lambda_nce=0.1, learning_rate=3e-4,
                                                   stop_on="recon", amp=True)),
}
SCORINGS = {"cosine": "", "mahalanobis": "-maha"}           # result-name suffix per score


class EncoderScorer(evaluate.Scorer):
    """Trains ``architecture`` per fold (online virtual cameras) and scores by embedding distance.

    scoring "cosine": mean cosine distance to the 3 nearest references; "mahalanobis": distance to the
    reference mean with a shrinkage covariance of the reference embeddings (``baselines.mahalanobis``).
    """
    nearest = 3

    def __init__(self, architecture="v1-tcnn", lambda_id=0.0, seed=0, config=None, device=None, reuse=False,
                 scoring="cosine", run_name=None):
        self.architecture, self.training_seed, self.reuse, self.scoring = architecture, seed, reuse, scoring
        self.config = config or train.TrainConfig(lambda_id=lambda_id)
        self.run_name = run_name or f"{architecture}-lid{self.config.lambda_id:g}"   # run directory under train.RUNS
        self.name = f"{self.run_name}{SCORINGS[scoring]}-seed{seed}"
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None

    @classmethod
    def from_variant(cls, variant, seed=0, scoring="cosine", reuse=False, device=None, run_name=None):
        architecture, config = VARIANTS[variant]
        return cls(architecture, seed=seed, config=config, device=device, reuse=reuse, scoring=scoring,
                   run_name=run_name or variant)

    def fit(self, train_sequences, metadata, validation=None):
        """Uses the training players in ``metadata`` and the validation player; the given 2D views are not
        used, because the encoder makes its own online views of the 3D sequences. With ``reuse`` the
        fold's saved checkpoint is loaded instead of training (training time is read from its log)."""
        players = sorted(metadata.participant.unique())
        folds = json.loads(datasets.SPLITS.read_text(encoding="utf-8"))["folds"]
        if validation is not None:                     # the validation player identifies the fold
            fold = next(f["fold"] for f in folds if f["validation"][0] == validation.player)
        else:
            fold = next(f["fold"] for f in folds if sorted(f["train"]) == players)
        run_dir = train.RUNS / self.run_name / f"fold{fold}" / f"seed{self.training_seed}"
        if self.reuse:
            return self.load(run_dir)
        spl = evaluate.load_spl()
        if "row" in metadata:                          # exactly the trials passed in (learning curves)
            train_rows = pd.Index(np.sort(metadata.row.unique()))
        else:
            train_rows = spl[1].index[spl[1].participant.isin(players)]
        validation_rows = spl[1].index[spl[1].participant == validation.player]
        self.model, self.history = train.train_encoder(MODELS[self.architecture], spl, train_rows, validation_rows,
                                                       self.config, self.training_seed, run_dir, self.device)
        self.fold_info = self.model.fold_info
        return self

    def load(self, run_dir):
        train.set_seed(self.training_seed)
        checkpoint = torch.load(run_dir / "model.pt", map_location=self.device)
        self.model = MODELS[self.architecture]().to(self.device)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self.history = pd.read_csv(run_dir / "log.csv")
        self.fold_info = {"epochs": int(len(self.history)), "best_epoch": int(checkpoint["best_epoch"]),
                          "best_val_loss": float(checkpoint.get("best_val_loss", checkpoint.get("best_val_ntxent"))),
                          "train_seconds": float(self.history.seconds.iloc[-1])}
        return self

    def embed(self, sequences, batch_size=1024):
        inputs = train.model_input(sequences)
        out = []
        with torch.no_grad():
            for start in range(0, len(inputs), batch_size):
                out.append(self.model(torch.tensor(inputs[start:start + batch_size], device=self.device)).cpu().numpy())
        return np.concatenate(out)

    def score(self, queries, references):
        if self.scoring == "mahalanobis":
            return baselines.mahalanobis(self.embed(queries), self.embed(references))
        distance = 1.0 - self.embed(queries) @ self.embed(references).T          # cosine distance (unit vectors)
        return np.sort(distance, axis=1)[:, :min(self.nearest, len(references))].mean(axis=1)

    @property
    def parameters(self):
        return MODELS[self.architecture]().parameter_counts()["encoder"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["v1", "objectives"])
    parser.add_argument("--lambda-id", type=float, nargs="+", default=[0.0, 0.25], help="v1 only")
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), help="objectives only; default: all")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--reuse", action="store_true", help="evaluate the saved checkpoints without training")
    args = parser.parse_args()
    print("Parameters:", {name: model().parameter_counts() for name, model in MODELS.items()}, flush=True)
    if args.command == "v1":
        scorers = [EncoderScorer("v1-tcnn", lambda_id, seed, reuse=args.reuse)
                   for lambda_id in args.lambda_id for seed in args.seeds]
    else:                       # every variant x seed x score; Mahalanobis reuses the cosine run's checkpoint
        scorers = [EncoderScorer.from_variant(variant, seed, scoring,
                                              reuse=args.reuse or variant.startswith("v1") or scoring != "cosine")
                   for variant in args.variants or VARIANTS for seed in args.seeds for scoring in SCORINGS]
    for scorer in scorers:
        results = evaluate.evaluate(scorer)
        for setting, s in results["settings"].items():
            print(f"{results['model']:30s} {setting:10s} mean AUC {s['mean_auc']['value']:.3f} "
                  f"validation {np.mean([f['validation_auc']['fixed'] for f in results['folds']]):.3f} "
                  f"identity {s['identity']['value']:.3f} make/miss {s['make_miss_auc']['value']:.3f}", flush=True)


if __name__ == "__main__":
    main()
