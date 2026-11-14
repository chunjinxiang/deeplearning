"""Task 10e: score fusion of B2 and a frozen MotionBERT scorer.

Each scorer's distance is turned into a z-score against the player's own enrolment: the mean and SD of the references'
leave-one-out distances. The fused score is ``w z_B2 + (1 - w) z_MotionBERT``, with equal weights, or a weight chosen on
the validation player only (0 to 1 in steps of 0.1, on the mean of its fixed and random AUC; on leave-one-fault-type-out
the validation protocol already holds only the training fault types).

``Pair`` holds the two fitted scorers and remembers their distances, so the equal and weighted variants share one pass.
It fits only when a distance is missing, and refits on the same training data reuse the PCA fits (results are the same).
"""
import numpy as np

from courtvision.pose import baselines, dense, evaluate, live, motionbert

WEIGHTS = tuple(round(w, 1) for w in np.arange(0.0, 1.01, 0.1))
SD_FLOOR = 0.01                 # of the mean leave-one-out distance


def z_scores(distances, loo):
    """Distances as z-scores against leave-one-out distances, with the SD floored at 1% of their mean."""
    loo = np.asarray(loo, float)
    spread = max(float(np.std(loo, ddof=1)), SD_FLOOR * abs(float(np.mean(loo))), 1e-12)
    return (np.asarray(distances, float) - float(np.mean(loo))) / spread


def fused(z_b2, z_other, weight):
    return weight * np.asarray(z_b2, float) + (1 - weight) * np.asarray(z_other, float)


def choose_weight(auc_of_weight, weights=WEIGHTS):
    """The weight with the highest validation AUC; ties go to the weight nearest equal."""
    values = np.array([auc_of_weight(w) for w in weights])
    best = values.max()
    tied = [w for w, value in zip(weights, values) if value >= best - 1e-12]
    return min(tied, key=lambda w: abs(w - 0.5)), dict(zip(weights, values.tolist()))


class Pair:
    """B2 and one MotionBERT scorer, sharing fits and remembered distances between fusion variants."""

    def __init__(self, name="mb-frozen", kind="3d", components=None):
        self.name, self.kind, self.components = name, kind, components
        self.b2 = baselines.PCAMahalanobis(components)
        self.other = motionbert.scorers_for(name, 0)[kind]
        self.pending, self.key, self.fitted_key, self.fitted_train = None, None, None, None
        self.memo, self.counts = {}, {}

    def fit(self, train_sequences, metadata, validation):
        faults = tuple(sorted(validation.info.fault.unique()))
        train_key = tuple(sorted(metadata.participant.unique()))
        self.key = (train_key, faults)
        self.pending = (train_sequences, metadata, validation, train_key)
        return self

    def really_fit(self):
        if self.fitted_key == self.key:
            return
        train_sequences, metadata, validation, train_key = self.pending
        self.b2.fit(train_sequences, metadata, validation)
        if self.fitted_train == train_key:                 # same fold: only the component search can change
            baselines.PCAMahalanobis.fit(self.other, train_sequences, metadata, validation)
        else:
            self.other.fit(train_sequences, metadata, validation)
        self.fitted_key, self.fitted_train = self.key, train_key
        self.counts[self.key] = int(self.b2.parameters) + int(self.other.parameters)

    def remembered(self, kind, arrays, compute):
        key = (kind, self.key, *(dense.array_key(a) for a in arrays))
        if key not in self.memo:
            self.really_fit()
            self.memo[key] = compute()
        return self.memo[key]

    def distances(self, queries, references):
        return self.remembered("distances", (queries, references),
                               lambda: (self.b2.score(queries, references), self.other.score(queries, references)))

    def leave_one_out(self, references):
        return self.remembered("loo", (references,), lambda: (live.leave_one_out_distances(self.b2, references),
                                                              live.leave_one_out_distances(self.other, references)))

    def z(self, queries, references):
        b2, other = self.distances(queries, references)
        loo_b2, loo_other = self.leave_one_out(references)
        return z_scores(b2, loo_b2), z_scores(other, loo_other)

    @property
    def parameters(self):
        if self.key not in self.counts:
            self.really_fit()
        return self.counts[self.key]


class FusionScorer(evaluate.Scorer):
    def __init__(self, pair, mode="equal", spl=None):
        if mode not in ("equal", "weighted"):
            raise ValueError(f"unknown fusion mode {mode!r}")
        self.pair, self.mode, self.spl = pair, mode, spl
        self.weight = 0.5
        self.name = f"fusion-{pair.name}-{pair.kind}-{mode}"
        self.fold_info = {}

    def fit(self, train_sequences, metadata, validation=None):
        self.pair.fit(train_sequences, metadata, validation)
        self.weight, curve = 0.5, {}
        if self.mode == "weighted":
            self.weight, curve = choose_weight(self.validation_auc(validation))
        self.fold_info = {"weight": self.weight, "validation_curve": {str(k): v for k, v in curve.items()}}
        return self

    def validation_auc(self, validation):
        """A function of the weight: mean AUC of the validation player on the fixed and random cameras."""
        kinds = [f for f in validation.info.fault.unique() if f != "clean"]
        cases = [validation]
        cases.append(evaluate.restrict(evaluate.cached_protocol(validation.player, "random", self.spl), kinds))
        scored = [(case, *self.pair.z(case.queries, case.references[:evaluate.MAX_K])) for case in cases]
        return lambda w: float(np.mean([case.mean_auc(fused(a, b, w)) for case, a, b in scored]))

    def score(self, queries, references):
        return fused(*self.pair.z(queries, references), self.weight)

    @property
    def parameters(self):
        return self.pair.parameters
