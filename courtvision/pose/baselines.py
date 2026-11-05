"""Non-deep baselines (and the earlier pilot), each implementing ``evaluate.Scorer``.

Input sequences are normalised 2D views [n, 48, 17, 3] (x, y up, confidence); only x, y are used.
B2 also accepts 3D sequences [n, 48, 17, 4] (x, y, z, visibility): it uses every channel but the last.

- B0 raw distance: mean per-joint 2D distance, frame by frame, to the nearest reference.
- B1 DTW on joint angles: elbow, knee, shoulder elevation and wrist height (above the mid-hip) for
  both sides, standardised on the training players; DTW distance to each reference; score = mean
  of the 3 nearest.
- B2 PCA + Mahalanobis: whitened PCA fitted on the training players' sequences (number of
  components chosen on the validation player); Mahalanobis distance to the reference mean with a
  Ledoit-Wolf shrinkage covariance of the references.
- B3 autoencoder: the archived pilot's conv autoencoder layer pattern (pose_01 archive), adapted to
  34 channels x 48 frames and retrained per fold; score = latent distance to the reference mean
  (``B3-latent``) or reconstruction error (``B3-recon``, which ignores the references).

Usage: python -m courtvision.pose.baselines [B0 B1 B2 B3-latent B3-recon]
"""
import argparse

import numpy as np

from courtvision.pose import evaluate, kinematics

UP = np.array([0.0, 1.0])              # normalised 2D sequences have y pointing up


def xy(sequences):
    return np.asarray(sequences, float)[..., :2]


def coordinates(sequences):
    """Every channel but the last (visibility): x, y for 2D views, x, y, z for 3D sequences."""
    return np.asarray(sequences, float)[..., :-1]


class RawDistance(evaluate.Scorer):
    name = "B0-raw-distance"

    def distances(self, queries, references, chunk=256):
        q, r = xy(queries), xy(references)
        out = []
        for start in range(0, len(q), chunk):
            difference = q[start:start + chunk, None] - r[None]            # [c, k, 48, 17, 2]
            out.append(np.nanmean(np.linalg.norm(difference, axis=-1), axis=(2, 3)))
        return np.concatenate(out)                                       # [n, k]

    def score(self, queries, references):
        return self.distances(queries, references).min(axis=1)


# ---------------------------------------------------------------- DTW on joint angles

def angle_features(sequences):
    """[n, 48, 8]: elbow, knee and shoulder elevation angles (degrees) and wrist height, both sides."""
    points = xy(sequences)
    channels = []
    for side in kinematics.SIDES:
        channels += [kinematics.elbow_angle(points, side), kinematics.knee_angle(points, side),
                     kinematics.shoulder_elevation(points, side),
                     kinematics.wrist_height(points, side, UP, relative_to="hip")]
    return np.stack(channels, axis=-1)


def dtw(a, b):
    """DTW distance for each pair: a, b [P, T, C] -> [P]; local cost = Euclidean distance between frames."""
    pairs, length = a.shape[0], a.shape[1]
    previous = np.full((pairs, b.shape[1] + 1), np.inf)
    previous[:, 0] = 0.0
    for i in range(length):
        cost = np.linalg.norm(a[:, i:i + 1] - b, axis=-1)                # [P, T]
        current = np.full_like(previous, np.inf)
        for j in range(1, b.shape[1] + 1):
            best = np.minimum(np.minimum(previous[:, j], previous[:, j - 1]), current[:, j - 1])
            current[:, j] = cost[:, j - 1] + best
        previous = current
    return previous[:, -1]


class AngleDTW(evaluate.Scorer):
    name = "B1-angle-DTW"
    nearest = 3

    def fit(self, train_sequences, metadata, validation=None):
        features = angle_features(train_sequences).reshape(-1, 8)
        self.mean, self.std = np.nanmean(features, axis=0), np.nanstd(features, axis=0) + 1e-6
        return self

    def features(self, sequences):
        return np.nan_to_num((angle_features(sequences) - self.mean) / self.std)

    def score(self, queries, references, chunk=128):
        q, r = self.features(queries), self.features(references)
        out = []
        for start in range(0, len(q), chunk):
            block = q[start:start + chunk]
            a = np.repeat(block, len(r), axis=0)
            b = np.tile(r, (len(block), 1, 1))
            distances = dtw(a, b).reshape(len(block), len(r))
            out.append(np.sort(distances, axis=1)[:, :min(self.nearest, len(r))].mean(axis=1))
        return np.concatenate(out)


# ---------------------------------------------------------------- PCA + Mahalanobis

def mahalanobis(queries, references):
    """Mahalanobis distance of feature vectors [n, d] to the mean of references [k, d], with a
    Ledoit-Wolf shrinkage covariance of the references."""
    from sklearn.covariance import LedoitWolf
    covariance = LedoitWolf().fit(references)
    difference = queries - references.mean(axis=0)
    return np.sqrt(np.einsum("ni,ij,nj->n", difference, covariance.precision_, difference))


class PCAMahalanobis(evaluate.Scorer):
    name = "B2-PCA-Mahalanobis"
    candidates = (5, 10, 20, 40, 60, 80, 120, 160, 200, 240)

    def __init__(self, components=None):
        self.fixed_components = components            # fixed number of components (no search), e.g. the live model

    def fit(self, train_sequences, metadata, validation=None):
        from sklearn.decomposition import PCA
        train = self.features(train_sequences)
        if getattr(self, "train", None) is None or not np.array_equal(train, self.train):
            self.fitted = {}                                    # a refit on the same data reuses its PCAs
        self.train = train
        largest = min(self.train.shape) - 1                     # PCA cannot have more components
        self.choices = {}
        for n in ([] if self.fixed_components else [c for c in self.candidates if c <= largest]):
            self.pca = self.fitted_pca(n)
            if validation is not None:
                self.choices[n] = validation.mean_auc(self.score(validation.queries, validation.references[:evaluate.MAX_K]))
        if self.fixed_components:
            best = min(self.fixed_components, largest)
        else:
            best = max(self.choices, key=self.choices.get) if self.choices else self.candidates[1]
        self.pca = self.fitted_pca(best)
        self.components = best
        self.fold_info = {"components": int(best), "validation_mean_auc": {int(n): v for n, v in self.choices.items()}}
        return self

    def fitted_pca(self, n):
        from sklearn.decomposition import PCA
        if n not in self.fitted:
            self.fitted[n] = PCA(n_components=n, whiten=True, random_state=0).fit(self.train)
        return self.fitted[n]

    def features(self, sequences):
        """What the PCA sees: the flattened coordinates."""
        return np.nan_to_num(coordinates(sequences).reshape(len(sequences), -1))

    def project(self, sequences):
        return self.pca.transform(self.features(sequences))

    def embed(self, sequences):
        return self.project(sequences)

    def score(self, queries, references):
        return mahalanobis(self.project(queries), self.project(references))

    @property
    def parameters(self):
        return int(self.pca.components_.size + self.pca.mean_.size)


# ---------------------------------------------------------------- pilot autoencoder

def build_autoencoder(channels=34, frames=48, latent=16):
    """The archived CoordinateAutoencoder layer pattern, sized for 17 joints x 2 coordinates x 48 frames."""
    from torch import nn
    reduced = frames // 4
    encoder = nn.Sequential(nn.Conv1d(channels, 16, 5, stride=2, padding=2), nn.ReLU(),
                            nn.Conv1d(16, 32, 5, stride=2, padding=2), nn.ReLU(),
                            nn.Flatten(), nn.Linear(32 * reduced, latent))
    decoder = nn.Sequential(nn.Linear(latent, 32 * reduced), nn.ReLU(), nn.Unflatten(1, (32, reduced)),
                            nn.Upsample(size=frames // 2, mode="linear", align_corners=False),
                            nn.Conv1d(32, 16, 3, padding=1), nn.ReLU(),
                            nn.Upsample(size=frames, mode="linear", align_corners=False),
                            nn.Conv1d(16, channels, 3, padding=1))
    return encoder, decoder


class PilotAutoencoder(evaluate.Scorer):
    """mode "latent": distance to the reference latent mean; "recon": reconstruction error."""
    epochs, learning_rate, batch_size, seed = 80, 1e-3, 64, 0

    def __init__(self, mode="latent"):
        self.mode = mode
        self.name = f"B3-autoencoder-{mode}"
        self.uses_references = mode == "latent"

    def tensor(self, sequences):
        import torch
        x = np.nan_to_num(xy(sequences)).reshape(len(sequences), 48, 34).transpose(0, 2, 1)   # [n, 34, 48]
        return torch.tensor((x - self.mean) / self.std, dtype=torch.float32)

    def fit(self, train_sequences, metadata, validation=None):
        import torch
        torch.manual_seed(self.seed)
        x = np.nan_to_num(xy(train_sequences)).reshape(len(train_sequences), 48, 34).transpose(0, 2, 1)
        self.mean, self.std = x.mean(axis=(0, 2), keepdims=True), x.std(axis=(0, 2), keepdims=True) + 1e-6
        self.encoder, self.decoder = build_autoencoder()
        data = self.tensor(train_sequences)
        optimiser = torch.optim.Adam([*self.encoder.parameters(), *self.decoder.parameters()], lr=self.learning_rate)
        generator = torch.Generator().manual_seed(self.seed)
        self.history = []
        for _ in range(self.epochs):
            order = torch.randperm(len(data), generator=generator)
            total = 0.0
            for start in range(0, len(data), self.batch_size):
                batch = data[order[start:start + self.batch_size]]
                loss = torch.nn.functional.mse_loss(self.decoder(self.encoder(batch)), batch)
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
                total += loss.item() * len(batch)
            self.history.append(total / len(data))
        self.encoder.eval(), self.decoder.eval()
        return self

    def embed(self, sequences):
        import torch
        with torch.no_grad():
            return self.encoder(self.tensor(sequences)).numpy()

    def score(self, queries, references):
        import torch
        if self.mode == "recon":
            x = self.tensor(queries)
            with torch.no_grad():
                return ((self.decoder(self.encoder(x)) - x) ** 2).mean(dim=(1, 2)).numpy()
        return np.linalg.norm(self.embed(queries) - self.embed(references).mean(axis=0), axis=1)

    @property
    def parameters(self):
        return sum(p.numel() for p in [*self.encoder.parameters(), *self.decoder.parameters()])


BASELINES = {"B0": RawDistance, "B1": AngleDTW, "B2": PCAMahalanobis,
             "B3-latent": lambda: PilotAutoencoder("latent"), "B3-recon": lambda: PilotAutoencoder("recon")}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="*", choices=list(BASELINES), help="default: all baselines")
    for name in parser.parse_args().models or list(BASELINES):
        results = evaluate.evaluate(BASELINES[name]())
        for setting, summary in results["settings"].items():
            print(f"{results['model']:24s} {setting:10s} mean AUC {summary['mean_auc']['value']:.3f} "
                  f"[{summary['mean_auc']['ci'][0]:.3f}, {summary['mean_auc']['ci'][1]:.3f}]  "
                  f"identity {summary['identity']['value']:.3f}  make/miss {summary['make_miss_auc']['value']:.3f}  "
                  f"{summary['ms_per_shot']:.2f} ms/shot", flush=True)


if __name__ == "__main__":
    main()
