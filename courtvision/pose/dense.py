"""Dense per-token scoring (after PaDiM, Defard et al. 2020, and PatchCore, Roth et al. 2022).

Instead of one embedding per shot, every (frame, joint) token keeps its own feature and is scored
against the player's references at the same joint and nearby frames:
- Features: the v2 transformer's token features (``EncoderTokens``; 128-d, reduced to 16-d by a PCA
  per joint fitted on the training players' tokens) or the raw normalised (x, y) of each joint-frame
  (``RawTokens``, the B5 control that separates the scoring from the learning).
- Reference set at (t, j): the references' features at joint j and frames t-2..t+2 (k x 5 samples,
  fewer at the window edges; invisible reference tokens are left out).
- "mahalanobis": distance to the reference set's mean with a Ledoit-Wolf shrinkage covariance (there
  are only 5-10 references). "knn": Euclidean distance to the nearest reference token.
- ``deviation_map`` [N, 48, 17] per query (NaN for invisible query tokens); shot score = mean of the
  top 5% token scores.

Usage: python -m courtvision.pose.dense {v2,B5} [--seeds 0 1 2] [--variants ...] [--reuse]
"""
import argparse
import hashlib
import math

import numpy as np

from courtvision.pose import evaluate, models, train

WINDOW, DIMS, TOP = 2, 16, 0.05
METHODS = {"mahalanobis": "maha", "knn": "knn"}


def ledoit_wolf(samples):
    """Batched ``sklearn.covariance.LedoitWolf``: samples [..., n, d] -> (mean [..., d], covariance [..., d, d])."""
    samples = np.asarray(samples, float)
    n, d = samples.shape[-2:]
    mean = samples.mean(axis=-2)
    x = samples - mean[..., None, :]
    empirical = np.einsum("...ni,...nj->...ij", x, x) / n
    mu = np.trace(empirical, axis1=-2, axis2=-1) / d
    beta_ = np.sum(np.sum(x ** 2, axis=-1) ** 2, axis=-1)            # sum of the coefficients of <X2.T, X2>
    delta_ = np.sum(empirical ** 2, axis=(-2, -1))                     # sum of squared coefficients of <X.T, X> / n^2
    beta = (beta_ / n - delta_) / (d * n)
    delta = (delta_ - d * mu ** 2) / d
    beta = np.minimum(beta, delta)
    shrinkage = np.where(beta == 0, 0.0, beta / np.where(delta == 0, 1.0, delta))
    covariance = (1 - shrinkage)[..., None, None] * empirical + (shrinkage * mu)[..., None, None] * np.eye(d)
    return mean, covariance


def window(t, frames=48, half=WINDOW):
    """Frames t-half..t+half, truncated at the sequence edges."""
    return np.arange(max(0, t - half), min(frames, t + half + 1))


def top_mean(maps, fraction=TOP):
    """Shot score: mean of the top ``fraction`` of each map's token scores (NaN tokens ignored)."""
    flat = maps.reshape(len(maps), -1)
    count = max(1, math.ceil(fraction * flat.shape[1]))
    ordered = -np.sort(-np.where(np.isnan(flat), -np.inf, flat), axis=1)[:, :count]
    ordered = np.where(np.isinf(ordered), np.nan, ordered)
    return np.nanmean(ordered, axis=1)


def array_key(values):
    """A short key for an array's contents."""
    values = np.ascontiguousarray(values)
    return values.shape, hashlib.sha1(values.view(np.uint8)).hexdigest()


class RawTokens:
    """B5 features: the raw normalised coordinates of each joint-frame (every channel but the last, the
    visibility: x, y for 2D views; x, y, z for the 3D oracle)."""
    parameters = 0

    def fit(self, train_sequences, metadata, validation=None):
        return self

    def tokens(self, sequences):
        return np.nan_to_num(np.asarray(sequences, np.float32)[..., :-1])


class EncoderTokens:
    """v2 features: token features of a trained ``models`` encoder (trained per fold, or loaded with reuse)."""

    def __init__(self, variant, seed=0, reuse=False, device=None, run_name=None):
        self.encoder = models.EncoderScorer.from_variant(variant, seed, "cosine", reuse=reuse, device=device,
                                                         run_name=run_name)
        self.training_seed = seed

    def fit(self, train_sequences, metadata, validation=None):
        self.encoder.fit(train_sequences, metadata, validation)
        self.fold_info = self.encoder.fold_info
        return self

    def tokens(self, sequences, batch_size=256):
        import torch
        inputs = train.model_input(sequences)
        out = []
        with torch.no_grad():
            for start in range(0, len(inputs), batch_size):
                batch = torch.tensor(inputs[start:start + batch_size], device=self.encoder.device)
                out.append(self.encoder.model.tokens(batch).float().cpu().numpy())
        return np.concatenate(out)

    def identity_score(self, queries, references):
        """Identity uses the attention-pooled embedding (cosine kNN), not the dense map."""
        return self.encoder.score(queries, references)

    @property
    def parameters(self):
        return self.encoder.parameters


class DenseScorer(evaluate.Scorer):
    """Per-token deviation maps against the references; shot score = mean of the top 5% tokens."""

    def __init__(self, features, method="mahalanobis", name=None, half_window=WINDOW, dims=DIMS, top=TOP, chunk=256):
        self.features, self.method, self.half_window, self.dims, self.top, self.chunk = (
            features, method, half_window, dims, top, chunk)
        self.name = name or f"dense-{METHODS[method]}"
        self.training_seed = getattr(features, "training_seed", None)
        self.pca, self.cache = None, {}

    def fit(self, train_sequences, metadata, validation=None):
        self.features.fit(train_sequences, metadata, validation)
        self.fold_info = dict(getattr(self.features, "fold_info", {}))
        self.pca, self.cache = None, {}
        self.fit_pca(train_sequences)
        return self

    def fit_pca(self, train_sequences):
        """One PCA per joint (over all frames) of the training tokens, when they have more than ``dims`` dims."""
        sums = squares = None
        count = 0
        for start in range(0, len(train_sequences), self.chunk):
            tokens = self.features.tokens(train_sequences[start:start + self.chunk]).astype(float)
            if tokens.shape[-1] <= self.dims:
                return
            by_joint = tokens.transpose(2, 0, 1, 3).reshape(tokens.shape[2], -1, tokens.shape[-1])  # [J, n, C]
            sums = by_joint.sum(axis=1) if sums is None else sums + by_joint.sum(axis=1)
            outer = np.einsum("jni,jnk->jik", by_joint, by_joint)
            squares = outer if squares is None else squares + outer
            count += by_joint.shape[1]
        mean = sums / count
        covariance = squares / count - np.einsum("ji,jk->jik", mean, mean)
        values, vectors = np.linalg.eigh(covariance)                        # ascending eigenvalues
        self.pca = {"mean": mean.astype(np.float32),
                    "components": vectors[..., ::-1][..., :self.dims].astype(np.float32),     # [J, C, dims]
                    "explained": (values[:, ::-1][:, :self.dims].sum(axis=1) / values.sum(axis=1))}
        self.fold_info["pca_explained_variance"] = float(self.pca["explained"].mean())

    def project(self, sequences):
        """Reduced token features [N, 48, 17, D] (cached per input array)."""
        sequences = np.ascontiguousarray(sequences)
        key = array_key(sequences)
        if key in self.cache:                                           # least recently used goes first
            self.cache[key] = self.cache.pop(key)
            return self.cache[key]
        out = []
        for start in range(0, len(sequences), self.chunk):
            tokens = self.features.tokens(sequences[start:start + self.chunk])
            if self.pca is not None:
                tokens = np.einsum("ntjc,jcd->ntjd", tokens - self.pca["mean"], self.pca["components"])
            out.append(tokens.astype(np.float32))
        if len(self.cache) >= 12:
            self.cache.pop(next(iter(self.cache)))
        self.cache[key] = np.concatenate(out)
        return self.cache[key]

    @staticmethod
    def visible(sequences):
        sequences = np.asarray(sequences)
        return ~np.isnan(sequences[..., :-1]).any(axis=-1) & (np.nan_to_num(sequences[..., -1]) > 0)

    def deviation_map(self, queries, references):
        """[N, 48, 17] deviation of every query token from the references at the same joint and nearby frames."""
        q, r = self.project(queries), self.project(references).astype(float)
        q_visible, r_visible = self.visible(queries), self.visible(references)
        n, frames, joints, _ = q.shape
        maps = np.full((n, frames, joints), np.nan)
        for t in range(frames):
            near = window(t, frames, self.half_window)
            samples = r[:, near].transpose(2, 0, 1, 3).reshape(joints, -1, r.shape[-1])      # [J, k * w, D]
            valid = r_visible[:, near].transpose(2, 0, 1).reshape(joints, -1)
            current = q[:, t].astype(float)
            if valid.all():
                maps[:, t] = self.distances(current, samples)
            else:                                                       # own footage: drop invisible references
                for j in range(joints):
                    if valid[j].sum() >= 2:
                        maps[:, t, j] = self.distances(current[:, j:j + 1], samples[j:j + 1, valid[j]])[:, 0]
        maps[~q_visible] = np.nan
        return maps

    def distances(self, query, samples):
        """query [N, J, D], samples [J, n, D] -> [N, J]."""
        if self.method == "knn":
            return np.sqrt(((query[:, :, None] - samples[None]) ** 2).sum(axis=-1)).min(axis=-1)
        mean, covariance = ledoit_wolf(samples)
        precision = np.linalg.pinv(covariance)
        difference = query - mean
        return np.sqrt(np.maximum(np.einsum("nji,jik,njk->nj", difference, precision, difference), 0))

    def score(self, queries, references):
        return top_mean(self.deviation_map(queries, references), self.top)

    def identity_score(self, queries, references):
        if hasattr(self.features, "identity_score"):
            return self.features.identity_score(queries, references)
        return self.score(queries, references)

    @property
    def parameters(self):
        return int(self.features.parameters)


def v2_scorer(variant, seed, method="mahalanobis", reuse=False, device=None, run_name=None):
    """v2 tokens with dense scoring; ``run_name`` (default: the variant) names the run directory and result."""
    return DenseScorer(EncoderTokens(variant, seed, reuse, device, run_name), method,
                       name=f"{run_name or variant}-{METHODS[method]}-seed{seed}")


def raw_scorer(method="mahalanobis"):
    return DenseScorer(RawTokens(), method, name=f"B5-dense-raw-{METHODS[method]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=["v2", "B5"])
    parser.add_argument("--variants", nargs="+", default=["v2-stt-nce0", "v2-stt-nce0.1"],
                        choices=[v for v in models.VARIANTS if v.startswith("v2")])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--reuse", action="store_true", help="v2: load saved checkpoints instead of training")
    args = parser.parse_args()
    if args.model == "B5":
        scorers = [raw_scorer(method) for method in METHODS]
    else:                       # the Mahalanobis run trains; the kNN run reuses its checkpoint
        print("Parameters:", models.SpatioTemporalTransformer().parameter_counts(), flush=True)
        scorers = [v2_scorer(variant, seed, method, reuse=args.reuse or method != "mahalanobis")
                   for variant in args.variants for seed in args.seeds for method in METHODS]
    for scorer in scorers:
        results = evaluate.evaluate(scorer)
        for setting, s in results["settings"].items():
            print(f"{results['model']:30s} {setting:10s} mean AUC {s['mean_auc']['value']:.3f} "
                  f"identity {s['identity']['value']:.3f} make/miss {s['make_miss_auc']['value']:.3f}", flush=True)


if __name__ == "__main__":
    main()
