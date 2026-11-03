"""Task 10b checks: does more data help (learning curves), and would 3D help (3D oracle)?

- Learning curves: v2 (``v2-stt-nce0``: masked modelling, lambda_nce = 0; dense Mahalanobis scoring) and
  B2 trained on reduced training sets: the first 1 or 2 training players by participant ID, or all 3
  players with a seeded half of each player's trials (``evaluate.training_subset``). Standard protocol,
  k = 10, fixed and random cameras, one seed. The full-data points are the task 9 v2 (seed 0) and
  section 1 B2 results.
- 3D oracle: B2 and B5-kNN on the canonical SPL 3D sequences (``evaluate.protocol_3d``), evaluated
  leave-one-fault-type-out on the same references, queries and faults as the comparator (section 5),
  with Gaussian noise of 0-0.15 torso lengths on every 3D joint (training data, references, queries).

Usage: python -m courtvision.pose.checks [curves] [oracle]
"""
import functools
import sys
import time

import numpy as np

from courtvision.pose import baselines, dense, evaluate

SUBSETS = {"players1": (1, 1.0), "players2": (2, 1.0), "trials0.5": (None, 0.5)}
NOISES = (0.0, 0.02, 0.05, 0.10, 0.15)


def subset(players, fraction):
    return lambda fold, metadata: evaluate.training_subset(fold, metadata, players, fraction)


def learning_curves(log=print):
    """B2 and v2 on each reduced training set (results named ``<model>-<subset>``)."""
    for tag, (players, fraction) in SUBSETS.items():
        scorer = baselines.PCAMahalanobis()
        scorer.name = f"B2-PCA-Mahalanobis-{tag}"
        evaluate.evaluate(scorer, ks=(10,), train_rows=subset(players, fraction), log=log)
    for tag, (players, fraction) in SUBSETS.items():
        scorer = dense.v2_scorer("v2-stt-nce0", 0, "mahalanobis", run_name=f"v2-stt-nce0-{tag}")
        evaluate.evaluate(scorer, ks=(10,), train_rows=subset(players, fraction), log=log)


def training_3d(fold, spl, noise):
    """The fold's training trials as canonical 3D sequences [n, 48, 17, 4] (+ noise, seeded per fold)."""
    sequences, metadata = spl
    rows = metadata.index[metadata.participant.isin(fold["train"])]
    train = np.concatenate([sequences[rows], np.ones(sequences[rows].shape[:-1] + (1,))], axis=-1)
    if noise:
        train = evaluate.add_noise(train, noise, np.random.default_rng([0, fold["fold"], int(round(noise * 1000))]))
    return train, metadata.loc[rows]


def oracle(noises=NOISES, log=print):
    """Leave-one-fault-type-out B2-3D and B5-kNN-3D at each noise level (``B2-3D-noise<s>``, ``B5-3D-knn-noise<s>``)."""
    for noise in noises:
        @functools.lru_cache(maxsize=8)
        def protocol(player, seed, noise=noise):
            return evaluate.protocol_3d(player, None, seed, noise)

        def source(player, condition, spl, seed, fold=None):
            return protocol(player, seed)

        def fit_b2(fold, held_out, spl, validation, noise=noise):
            return baselines.PCAMahalanobis().fit(*training_3d(fold, spl, noise), validation=validation)

        def fit_b5(fold, held_out, spl, validation, noise=noise):
            return dense.raw_scorer("knn").fit(*training_3d(fold, spl, noise), validation=validation)

        for name, fit in ((f"B2-3D-noise{noise:g}", fit_b2), (f"B5-3D-knn-noise{noise:g}", fit_b5)):
            evaluate.lofo_evaluate(name, fit, conditions=("3d",), protocols=source, log=log, extra={"noise": noise})


def main():
    parts = sys.argv[1:] or ["curves", "oracle"]
    started = time.perf_counter()

    def log(message):
        print(f"[{(time.perf_counter() - started) / 60:5.1f} min] {message}", flush=True)

    if "curves" in parts:
        learning_curves(log)
    if "oracle" in parts:
        oracle(log=log)


if __name__ == "__main__":
    main()
