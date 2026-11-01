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

    def parameter_counts(self):
        counts = super().parameter_counts()
        decoder = sum(p.numel() for p in [*self.decoder_input.parameters(), *self.decoder.parameters()])
        return {**counts, "encoder": counts["encoder"] - decoder, "decoder": decoder}


MODELS = {"v1-tcnn": TemporalCNN, "tcnn-masked": MaskedTemporalCNN}


# Training variants compared in pose_02 section 2.2: run name -> (architecture, training configuration).
VARIANTS = {
    "v1-tcnn-lid0": ("v1-tcnn", train.TrainConfig()),
    "v1-tcnn-lid0.25": ("v1-tcnn", train.TrainConfig(lambda_id=0.25)),
    "e2-single": ("v1-tcnn", train.TrainConfig(batching="single_player")),
    "e3-mask-nce0": ("tcnn-masked", train.TrainConfig(objective="masked", lambda_nce=0.0)),
    "e3-mask-nce0.5": ("tcnn-masked", train.TrainConfig(objective="masked", lambda_nce=0.5)),
    "e4-single-mask-nce0.5": ("tcnn-masked", train.TrainConfig(objective="masked", lambda_nce=0.5,
                                                               batching="single_player")),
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
    def from_variant(cls, variant, seed=0, scoring="cosine", reuse=False, device=None):
        architecture, config = VARIANTS[variant]
        return cls(architecture, seed=seed, config=config, device=device, reuse=reuse, scoring=scoring,
                   run_name=variant)

    def fit(self, train_sequences, metadata, validation=None):
        """Uses the training players in ``metadata`` and the validation player; the given 2D views are not
        used, because the encoder makes its own online views of the 3D sequences. With ``reuse`` the
        fold's saved checkpoint is loaded instead of training (training time is read from its log)."""
        players = sorted(metadata.participant.unique())
        fold = next(f["fold"] for f in json.loads(datasets.SPLITS.read_text(encoding="utf-8"))["folds"]
                    if sorted(f["train"]) == players)
        run_dir = train.RUNS / self.run_name / f"fold{fold}" / f"seed{self.training_seed}"
        if self.reuse:
            return self.load(run_dir)
        spl = evaluate.load_spl()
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
