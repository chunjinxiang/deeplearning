"""Shared evaluation protocol: every pose model is scored on exactly the same data.

Scorer interface (``Scorer``): ``fit(train_sequences, metadata, validation)`` on the training
players' 2D views (``validation`` is the validation player's protocol, for tuning only), then
``score(queries, references)`` -> one deviation score per query (higher = more different from the
references). ``embed`` is optional.

SPL protocol, per leave-one-player-out fold (``data/pose/splits_lopo.json``):
- References: the first k (10, also 5) of a seeded permutation of the test player's clean shots.
  Queries: the test player's shots after the first 10 (identical for k = 5 and 10), clean, plus
  faulted copies of the same shots for every fault and magnitude in ``faults.MAGNITUDES``. A
  reference is never a query.
- Faults are applied in 3D, then every sequence is projected to 2D (``project.virtual_view``).
  "fixed": one seeded camera per player for all its shots (like a tripod; primary). "random": one
  seeded camera per shot; faulted copies use their base shot's camera, so only the fault differs.
- Metrics: AUC clean vs faulted per fault and magnitude; mean AUC = mean over faults of each
  fault's mean over magnitudes; Spearman between |magnitude| (0 = clean) and score per fault;
  identity accuracy (test player's clean queries vs k references of each of the 5 players; in the
  "fixed" condition every player's references are seen through the test player's camera, as on one
  tripod, so the camera cannot give the player away);
  make/miss AUC (missed = positive) of the clean scores. Values are averaged over folds; 95% CIs
  come from bootstrapping base shots (a shot together with its faulted copies) within each fold.
- Per fold, the validation player's mean AUC (fixed and random, k = 10) is recorded for model
  selection; test players are never used for decisions.
- Sensitivity ratio (models with ``embed``; fixed camera, so only the fault differs): per fault and
  magnitude, the median embedding shift between a shot and its faulted copy divided by the median
  distance between two different clean shots of the test player (Euclidean in embedding space).
  Score sensitivity (every model that uses references; fixed camera, k = 10): the same ratio for
  the shot score, signed: median of score(faulted) - score(clean) over the median |score
  difference| between two different clean shots.
- Identity uses ``scorer.identity_score`` when the model has one (e.g. a pooled embedding next to a
  dense fault score), otherwise ``score``.
- Localisation (models with ``deviation_map`` [N, 48, 17]; k = 10, both cameras): for faulted
  queries the ground truth is the fault's affected joints x affected frames (``faults.affected``).
  Token AUC (affected vs unaffected tokens of a map), pointing (is the top token's joint an affected
  joint; is its frame an affected frame; chance = affected share), and mask overlap: the map is
  thresholded (threshold chosen on the validation player to maximise mIoU) and compared with the
  ground-truth mask by IoU and Dice, per fault and as means over faults (mIoU, mean Dice). Most
  tokens are unaffected (like background pixels), so plain token accuracy would look good for a
  map that flags nothing; IoU and Dice do not reward that.

Leave-one-fault-type-out (``lofo_evaluate``; for models trained on injected faults, and the
baselines on exactly the same query sets): for each held-out fault type and player fold, the model
is fitted without that fault type (its validation protocol is restricted to the other 4 types),
then tested on the test player's protocol restricted to clean + the held-out type (k = 10, both
cameras). Localisation thresholds also come from the validation player's other 4 fault types.

Checks (task 10b): ``training_subset`` restricts a fold's training data (fewer players or trials)
for learning curves; ``protocol_3d`` is the same protocol on the canonical SPL 3D sequences (no
camera; optional Gaussian noise in torso lengths) for the 3D oracle.

Own footage has a separate split (``data/pose/splits_own.json``, ``build_own_split``): the own
test set is used only for final own-footage results, never for decisions.

Usage: python -m courtvision.pose.evaluate own-split
"""
import argparse
import json
import pickle
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from courtvision.pose import datasets, faults, project
from courtvision.pose.shot_index import ROOT, training_shots

PROTOCOL_CACHE = ROOT / "outputs/pose/protocol"
RESULTS = ROOT / "outputs/pose/results"
SUMMARY_CSV = ROOT / "data/pose/results_summary.csv"
LOFO_RESULTS = RESULTS / "lofo"
LOFO_CSV = ROOT / "data/pose/results_lofo.csv"
OWN_SPLIT = ROOT / "data/pose/splits_own.json"
SEED, MAX_K, TRAIN_VIEWS, BOOTSTRAP = 0, 10, 2, 1000
CONDITIONS, KS = ("fixed", "random"), (10, 5)
PARTIAL = ROOT / "outputs/pose/results/partial"     # finished folds of interrupted runs
OWN_TEST_CLIPS = ("same_session_holdout_v1", "practice_mlp_test_v1")
MARGIN_S = 2.0


class Scorer:
    """Base class for every pose model evaluated with this protocol."""
    name = "scorer"

    def fit(self, train_sequences, metadata, validation=None):
        return self

    def score(self, queries, references):
        """[n] deviation of each query from the reference set; higher = more different."""
        raise NotImplementedError

    def embed(self, sequences):
        raise NotImplementedError

    @property
    def parameters(self):
        return 0


# ---------------------------------------------------------------- protocol construction

def player_number(player):
    return int(str(player).lstrip("P"))


def reference_order(n_shots, player, seed=SEED):
    """Seeded permutation of a player's shots; the first k are the references."""
    return np.random.default_rng([seed, player_number(player)]).permutation(n_shots)


def fixed_camera(player, seed=SEED):
    return project.random_camera(np.random.default_rng([seed, player_number(player), 1]))


def shot_camera(trial_index, seed=SEED, view=0):
    """Seeded camera for one shot (``view`` > 0 gives further training views)."""
    return project.random_camera(np.random.default_rng([seed, int(trial_index), 2 + view]))


def view(sequence_3d, info, camera):
    """Normalised 2D view [48, 17, 3] of a facing-normalised 3D sequence."""
    return project.virtual_view(datasets.to_feet(sequence_3d, info["torso_ft"], info["hip_height_ft"]), camera)


@dataclass
class Protocol:
    player: str
    condition: str
    references: np.ndarray          # [MAX_K, 48, 17, 3]; use references[:k]
    queries: np.ndarray             # [n, 48, 17, 3]
    info: pd.DataFrame              # per query: base, trial_id, fault ("clean" or name), magnitude, result
    reference_trials: list = field(default_factory=list)

    def mean_auc(self, scores):
        """Mean AUC over faults (no bootstrap), for tuning on a validation player."""
        return fold_metrics(arrange(np.asarray(scores, float), self.info))["mean_auc"]


def build_protocol(sequences_3d, metadata, player, condition, seed=SEED, magnitudes=None, cameras=None):
    """Protocol for one player from facing-normalised 3D sequences and their metadata rows.

    metadata needs participant, trial_id, result, torso_ft and hip_height_ft; its index is the
    global trial index used to seed per-shot cameras. ``cameras`` = (references' camera, queries'
    camera) replaces the condition's cameras (the view-shift test).
    """
    magnitudes = magnitudes or faults.MAGNITUDES
    mine = metadata[metadata.participant == player]
    order = mine.index.to_numpy()[reference_order(len(mine), player, seed)]
    reference_rows, query_rows = order[:MAX_K], order[MAX_K:]
    camera_of = (lambda i: fixed_camera(player, seed)) if condition == "fixed" else (lambda i: shot_camera(i, seed))
    reference_camera = (lambda i: cameras[0]) if cameras else camera_of
    query_camera = (lambda i: cameras[1]) if cameras else camera_of
    references = np.array([view(sequences_3d[i], metadata.loc[i], reference_camera(i)) for i in reference_rows])
    queries, info = [], []
    for base in query_rows:
        row = metadata.loc[base]
        camera = query_camera(base)
        torso_cm = row["torso_ft"] * 30.48
        variants = [("clean", 0.0, sequences_3d[base])]
        for kind, values in magnitudes.items():
            for magnitude in values:
                if magnitude != 0:
                    variants.append((kind, magnitude, faults.inject(sequences_3d[base], kind, magnitude,
                                                                    torso_cm=torso_cm)[0]))
        for kind, magnitude, sequence in variants:
            queries.append(view(sequence, row, camera))
            info.append({"base": int(base), "trial_id": row["trial_id"], "fault": kind,
                         "magnitude": float(magnitude), "result": row["result"]})
    return Protocol(player, condition, references, np.array(queries), pd.DataFrame(info),
                    [int(i) for i in reference_rows])


def identity_references(player, test_player, condition, spl, seed=SEED, k=MAX_K):
    """k reference views of ``player`` for the identity test against ``test_player``'s queries.

    Fixed condition: the references are projected through the test player's camera (one tripod for
    everybody), so viewpoint differences between players cannot identify them. Random condition:
    the player's own per-shot views, whose cameras are independent of the player.
    """
    protocol = cached_protocol(player, condition, spl, seed)
    if condition != "fixed":
        return protocol.references[:k]
    sequences, metadata = spl
    camera = fixed_camera(test_player, seed)
    return np.array([view(sequences[i], metadata.loc[i], camera) for i in protocol.reference_trials[:k]])


def load_spl():
    sequences, metadata = datasets.load("spl_3d")
    return sequences.astype(float), metadata


def cached_protocol(player, condition, spl=None, seed=SEED, cameras=None):
    """build_protocol on the SPL dataset, cached in outputs/pose/protocol/ (``condition`` names the file)."""
    path = PROTOCOL_CACHE / f"{player}_{condition}_seed{seed}.npz"
    if path.exists():
        data = np.load(path)
        info = pd.DataFrame({k[5:]: data[k] for k in data.files if k.startswith("info_")})
        return Protocol(player, condition, data["references"], data["queries"], info,
                        data["reference_trials"].tolist())
    sequences, metadata = spl or load_spl()
    protocol = build_protocol(sequences, metadata, player, condition, seed, cameras=cameras)
    PROTOCOL_CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, references=protocol.references.astype(np.float32),
                        queries=protocol.queries.astype(np.float32),
                        reference_trials=np.array(protocol.reference_trials),
                        **{f"info_{c}": (protocol.info[c].to_numpy(dtype=str) if protocol.info[c].dtype == object
                                         else protocol.info[c].to_numpy()) for c in protocol.info.columns})
    return protocol


def training_data(players, spl=None, seed=SEED, views=TRAIN_VIEWS, rows=None):
    """2D views of the given players' clean shots (``views`` seeded random cameras each); ``rows``
    optionally keeps only those SPL trial indices. ``row`` in the metadata is the SPL trial index."""
    sequences, metadata = spl or load_spl()
    chosen = metadata[metadata.participant.isin(players)]
    if rows is not None:
        chosen = chosen[chosen.index.isin(rows)]
    out, meta = [], []
    for i, row in chosen.iterrows():
        for v in range(views):
            out.append(view(sequences[i], row, shot_camera(i, seed, view=v + 1)))
            meta.append({"participant": row["participant"], "trial_id": row["trial_id"], "view": v,
                         "result": row["result"], "row": int(i)})
    return np.array(out), pd.DataFrame(meta)


def training_subset(fold, metadata, players=None, fraction=1.0, seed=SEED):
    """SPL trial indices of a reduced training set: the first ``players`` training players by participant
    ID, and a seeded random ``fraction`` of each player's trials."""
    chosen = sorted(fold["train"])[:players]
    rows = []
    for player in chosen:
        mine = metadata.index[metadata.participant == player].to_numpy()
        keep = int(round(fraction * len(mine)))
        rows += sorted(np.random.default_rng([seed, player_number(player)]).permutation(mine)[:keep].tolist())
    return sorted(rows)


def protocol_3d(player, spl=None, seed=SEED, noise=0.0, magnitudes=None):
    """``build_protocol`` on the canonical 3D sequences themselves (no camera): queries and references
    [n, 48, 17, 4] = (x, y, z, visibility 1) in torso lengths, hip-centred at release, facing +y. The
    reference trials, query bases and faults are the same as in the 2D protocols. ``noise``: Gaussian
    noise (torso lengths) added independently to every query and reference, seeded by player and noise."""
    path = PROTOCOL_CACHE / f"{player}_3d_seed{seed}.npz"
    if magnitudes is None and path.exists():
        data = np.load(path)
        info = pd.DataFrame({k[5:]: data[k] for k in data.files if k.startswith("info_")})
        protocol = Protocol(player, "3d", data["references"], data["queries"], info, data["reference_trials"].tolist())
    else:
        sequences, metadata = spl or load_spl()
        magnitudes = magnitudes or faults.MAGNITUDES
        mine = metadata[metadata.participant == player]
        order = mine.index.to_numpy()[reference_order(len(mine), player, seed)]
        reference_rows, query_rows = order[:MAX_K], order[MAX_K:]

        def with_visibility(sequence):
            return np.concatenate([sequence, np.ones(sequence.shape[:-1] + (1,))], axis=-1)

        references = np.array([with_visibility(sequences[i]) for i in reference_rows])
        queries, info = [], []
        for base in query_rows:
            row = metadata.loc[base]
            variants = [("clean", 0.0, sequences[base])]
            for kind, values in magnitudes.items():
                for magnitude in values:
                    if magnitude != 0:
                        variants.append((kind, magnitude, faults.inject(sequences[base], kind, magnitude,
                                                                        torso_cm=row["torso_ft"] * 30.48)[0]))
            for kind, magnitude, sequence in variants:
                queries.append(with_visibility(sequence))
                info.append({"base": int(base), "trial_id": row["trial_id"], "fault": kind,
                             "magnitude": float(magnitude), "result": row["result"]})
        protocol = Protocol(player, "3d", references, np.array(queries), pd.DataFrame(info),
                            [int(i) for i in reference_rows])
        if magnitudes is faults.MAGNITUDES:
            PROTOCOL_CACHE.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, references=protocol.references.astype(np.float32),
                                queries=protocol.queries.astype(np.float32),
                                reference_trials=np.array(protocol.reference_trials),
                                **{f"info_{c}": (protocol.info[c].to_numpy(dtype=str) if protocol.info[c].dtype == object
                                                 else protocol.info[c].to_numpy()) for c in protocol.info.columns})
    if noise:
        rng = np.random.default_rng([seed, player_number(player), int(round(noise * 1000))])
        protocol.references = add_noise(protocol.references, noise, rng)
        protocol.queries = add_noise(protocol.queries, noise, rng)
    return protocol


def add_noise(sequences, noise, rng):
    """Gaussian noise (std ``noise``) on the coordinates (all channels but the last, the visibility)."""
    out = np.array(sequences, float)
    out[..., :-1] += rng.normal(0.0, noise, out[..., :-1].shape)
    return out


# ---------------------------------------------------------------- metrics

def auc(negative, positive):
    """Mann-Whitney AUC: probability that a positive scores higher than a negative (ties count half)."""
    negative, positive = np.asarray(negative, float), np.asarray(positive, float)
    if len(negative) == 0 or len(positive) == 0:
        return np.nan
    ranks = rankdata(np.concatenate([negative, positive]))
    return float((ranks[len(negative):].sum() - len(positive) * (len(positive) + 1) / 2)
                 / (len(negative) * len(positive)))


def spearman(x, y):
    x, y = rankdata(x), rankdata(y)
    if x.std() == 0 or y.std() == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


@dataclass
class FoldScores:
    """Scores of one fold arranged per base shot: column 0 = clean, then one column per (fault, magnitude)."""
    test: str
    matrix: np.ndarray        # [bases, 1 + cells]
    cells: list               # [(fault, magnitude)]
    missed: np.ndarray        # [bases] bool, from the shot result
    identity: np.ndarray      # [bases] bool, identity correct for the clean query (may be empty)


def arrange(scores, info, identity=(), test=""):
    """FoldScores from flat query scores and the protocol's query table."""
    cells = sorted({(f, m) for f, m in zip(info.fault, info.magnitude) if f != "clean"})
    position = {(b, f, m): i for i, (b, f, m) in enumerate(zip(info.base, info.fault, info.magnitude))}
    clean = info[info.fault == "clean"]
    matrix = np.array([[scores[position[(b, "clean", 0.0)]]] + [scores[position[(b, f, m)]] for f, m in cells]
                       for b in clean.base])
    return FoldScores(test, matrix, cells, (clean.result == "missed").to_numpy(), np.asarray(identity, bool))


def fold_metrics(fold, rows=None):
    """All metrics for one fold (optionally on a bootstrap selection of base shots)."""
    rows = np.arange(len(fold.matrix)) if rows is None else rows
    matrix, missed = fold.matrix[rows], fold.missed[rows]
    clean = matrix[:, 0]
    cell_auc = {f"{kind}|{magnitude:g}": auc(clean, matrix[:, j + 1])
                for j, (kind, magnitude) in enumerate(fold.cells)}
    fault_auc, fault_spearman = {}, {}
    for kind in dict.fromkeys(k for k, _ in fold.cells):
        columns = [j + 1 for j, (k, _) in enumerate(fold.cells) if k == kind]
        fault_auc[kind] = float(np.mean([cell_auc[f"{kind}|{fold.cells[c - 1][1]:g}"] for c in columns]))
        x = np.concatenate([np.zeros(len(rows))] + [np.full(len(rows), abs(fold.cells[c - 1][1])) for c in columns])
        y = np.concatenate([clean] + [matrix[:, c] for c in columns])
        fault_spearman[kind] = spearman(x, y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # a constant scorer has no Spearman
        mean_spearman = float(np.nanmean(list(fault_spearman.values())))
    return {"mean_auc": float(np.mean(list(fault_auc.values()))), "fault_auc": fault_auc, "cell_auc": cell_auc,
            "spearman": fault_spearman, "mean_spearman": mean_spearman,
            "identity": float(fold.identity[rows].mean()) if len(fold.identity) else np.nan,
            "make_miss_auc": auc(clean[~missed], clean[missed])}


def aggregate(folds, n_bootstrap=BOOTSTRAP, seed=SEED):
    """Average fold metrics and bootstrap 95% CIs (base shots resampled within each fold)."""
    point = [fold_metrics(f) for f in folds]
    rng = np.random.default_rng(seed)
    samples = [[fold_metrics(f, rng.integers(0, len(f.matrix), len(f.matrix))) for f in folds]
               for _ in range(n_bootstrap)]

    def with_ci(get):
        with warnings.catch_warnings():          # all-NaN metrics (e.g. identity of a reference-free score)
            warnings.simplefilter("ignore", RuntimeWarning)
            draws = [np.nanmean([get(m) for m in boot]) for boot in samples]
            low, high = np.nanpercentile(draws, [2.5, 97.5])
            return {"value": float(np.nanmean([get(m) for m in point])), "ci": [float(low), float(high)]}

    faults_seen, cells = list(point[0]["fault_auc"]), list(point[0]["cell_auc"])
    return {
        "mean_auc": with_ci(lambda m: m["mean_auc"]),
        "fault_auc": {k: with_ci(lambda m, k=k: m["fault_auc"][k]) for k in faults_seen},
        "cell_auc": {c: with_ci(lambda m, c=c: m["cell_auc"][c]) for c in cells},
        "mean_spearman": with_ci(lambda m: m["mean_spearman"]),
        "spearman": {k: with_ci(lambda m, k=k: m["spearman"][k]) for k in faults_seen},
        "identity": with_ci(lambda m: m["identity"]),
        "make_miss_auc": with_ci(lambda m: m["make_miss_auc"]),
        "per_fold": [{"test": f.test, **{k: p[k] for k in ("mean_auc", "mean_spearman", "identity", "make_miss_auc")}}
                     for f, p in zip(folds, point)],
    }


def sensitivity(scorer, protocol):
    """Sensitivity ratio per "fault|magnitude": median ||e(faulted) - e(clean)|| over base shots, divided
    by the median distance between two different clean shots of the protocol's player."""
    embedding = np.asarray(scorer.embed(protocol.queries), float)
    info = protocol.info.reset_index(drop=True)
    clean = info[info.fault == "clean"]
    clean_row = dict(zip(clean.base, clean.index))
    c = embedding[clean.index]
    spread = float(np.median(np.linalg.norm(c[:, None] - c[None], axis=-1)[np.triu_indices(len(c), 1)]))
    ratios = {}
    for (kind, magnitude), group in info[info.fault != "clean"].groupby(["fault", "magnitude"], sort=False):
        shift = np.linalg.norm(embedding[group.index] - embedding[[clean_row[b] for b in group.base]], axis=1)
        ratios[f"{kind}|{magnitude:g}"] = float(np.median(shift)) / spread if spread > 0 else np.nan
    return ratios


def score_sensitivity(scores, info):
    """Signed sensitivity ratio of the shot score per "fault|magnitude": median over base shots of
    score(faulted) - score(clean), divided by the median |score difference| between two different clean shots."""
    scores = np.asarray(scores, float)
    info = info.reset_index(drop=True)
    clean = info[info.fault == "clean"]
    clean_score = dict(zip(clean.base, scores[clean.index]))
    c = scores[clean.index]
    spread = float(np.median(np.abs(c[:, None] - c[None])[np.triu_indices(len(c), 1)]))
    ratios = {}
    for (kind, magnitude), group in info[info.fault != "clean"].groupby(["fault", "magnitude"], sort=False):
        shift = scores[group.index] - np.array([clean_score[b] for b in group.base])
        ratios[f"{kind}|{magnitude:g}"] = float(np.median(shift)) / spread if spread > 0 else np.nan
    return ratios


# ---------------------------------------------------------------- localisation

THRESHOLD_QUANTILES = 1 - np.geomspace(0.5, 0.001, 60)      # denser near the top: small faults cover ~2% of tokens


def affected_mask(kind, magnitude, frames=48, joints=17):
    """[48, 17] bool ground truth: the fault's affected joints x affected frames."""
    joint_list, frame_list = faults.affected(kind, magnitude)
    mask = np.zeros((frames, joints), bool)
    mask[np.ix_(frame_list, joint_list)] = True
    return mask


def faulted_groups(info):
    """(fault, magnitude, query rows) for every faulted cell of a protocol."""
    info = info.reset_index(drop=True)
    for (kind, magnitude), group in info[info.fault != "clean"].groupby(["fault", "magnitude"], sort=False):
        yield kind, magnitude, group.index.to_numpy()


def overlap(maps, truth, thresholds):
    """IoU and Dice [n, C] of maps [n, 48, 17] >= each threshold [C] against one truth mask [48, 17]."""
    flat, truth = maps.reshape(len(maps), -1), truth.ravel()
    predicted = np.nan_to_num(flat, nan=-np.inf)[:, :, None] >= np.asarray(thresholds)[None, None]
    intersection = (predicted & truth[None, :, None]).sum(axis=1)
    union = (predicted | truth[None, :, None]).sum(axis=1)
    sizes = predicted.sum(axis=1) + truth.sum()
    return intersection / np.maximum(union, 1), 2 * intersection / np.maximum(sizes, 1)


def choose_threshold(maps, info):
    """Threshold (from quantiles of the faulted maps) with the highest mIoU; use on the validation player."""
    faulted = info.reset_index(drop=True).fault != "clean"
    candidates = np.nanquantile(maps[faulted.to_numpy()], THRESHOLD_QUANTILES)
    per_fault = {}
    for kind, magnitude, rows in faulted_groups(info):
        per_fault.setdefault(kind, []).append(overlap(maps[rows], affected_mask(kind, magnitude), candidates)[0])
    miou = np.mean([np.concatenate(v).mean(axis=0) for v in per_fault.values()], axis=0)
    return float(candidates[int(np.argmax(miou))])


def localisation(maps, info, threshold):
    """Per fault and magnitude: token AUC, joint/frame pointing (with chance levels), IoU and Dice."""
    rows = []
    for kind, magnitude, query_rows in faulted_groups(info):
        truth = affected_mask(kind, magnitude)
        group = maps[query_rows].reshape(len(query_rows), -1)
        finite = np.isfinite(group)
        ranks = rankdata(np.where(finite, group, -np.inf), axis=1)
        positive, negative = truth.ravel(), ~truth.ravel()
        token_auc = ((ranks[:, positive].sum(axis=1) - positive.sum() * (positive.sum() + 1) / 2)
                     / (positive.sum() * negative.sum())) if positive.any() and negative.any() else np.full(len(group), np.nan)
        top = np.argmax(np.where(finite, group, -np.inf), axis=1)
        frame, joint = np.unravel_index(top, truth.shape)
        iou, dice = overlap(maps[query_rows], truth, [threshold])
        rows.append({"fault": kind, "magnitude": float(magnitude), "token_auc": float(np.mean(token_auc)),
                     "joint_hit": float(truth[:, joint].any(axis=0).mean()),
                     "frame_hit": float(truth[frame].any(axis=1).mean()),
                     "joint_chance": float(truth.any(axis=0).mean()), "frame_chance": float(truth.any(axis=1).mean()),
                     "iou": float(iou.mean()), "dice": float(dice.mean())})
    return pd.DataFrame(rows)


def localisation_summary(cells):
    """Per-fault means of a ``localisation`` table, plus means over faults (mIoU, mean Dice, ...)."""
    by_fault = cells.drop(columns="magnitude").groupby("fault", sort=False).mean()
    return {"by_fault": by_fault.to_dict("index"), "by_cell": cells.to_dict("records"),
            "mean": by_fault.mean().rename({"iou": "miou", "dice": "mean_dice"}).to_dict()}


# ---------------------------------------------------------------- running a model

def evaluate(scorer, conditions=CONDITIONS, ks=KS, seed=SEED, n_bootstrap=BOOTSTRAP, log=print, train_rows=None,
             views=TRAIN_VIEWS):
    """Fit and score ``scorer`` on every fold; save the results JSON and summary rows.

    ``train_rows(fold, metadata)`` optionally restricts each fold's training trials (learning curves);
    ``views`` is the number of random-camera training views per trial.
    """
    splits = json.loads(datasets.SPLITS.read_text(encoding="utf-8"))
    spl = load_spl()
    players = sorted(splits["trials_per_participant"])
    raw = {(c, k): [] for c in conditions for k in ks}
    timing = {(c, k): [] for c in conditions for k in ks}
    fold_records = []
    parameters = None
    settings = {"conditions": list(conditions), "ks": list(ks), "seed": seed, "views": views, "subset": train_rows is not None}
    saved = load_partial(scorer.name, settings)
    if saved:
        raw, timing, fold_records, parameters = saved["raw"], saved["timing"], saved["fold_records"], saved["parameters"]
        log(f"{scorer.name}: resuming after {len(fold_records)} finished folds")
    for fold in splits["folds"]:
        if any(record["fold"] == fold["fold"] for record in fold_records):
            continue
        started = time.perf_counter()
        train, train_meta = training_data(fold["train"], spl, seed, views=views,
                                          rows=train_rows(fold, spl[1]) if train_rows else None)
        validation = cached_protocol(fold["validation"][0], "fixed", spl, seed)
        tic = time.perf_counter()
        scorer.fit(train, train_meta, validation=validation)
        test = fold["test"][0]
        record = {"fold": fold["fold"], "test": test, "fit_seconds": time.perf_counter() - tic,
                  "train_players": sorted(train_meta.participant.unique()), "train_trials": int(train_meta.row.nunique()),
                  **getattr(scorer, "fold_info", {})}
        record["validation_auc"] = {}
        for condition in conditions:
            held = cached_protocol(fold["validation"][0], condition, spl, seed)
            record["validation_auc"][condition] = held.mean_auc(scorer.score(held.queries, held.references[:MAX_K]))
        try:
            record["sensitivity"] = sensitivity(scorer, cached_protocol(test, "fixed", spl, seed))
        except NotImplementedError:                    # no embedding (B0, B1)
            pass
        if hasattr(scorer, "deviation_map"):
            record["localisation"] = fold_localisation(scorer, fold, conditions, spl, seed)
        fold_records.append(record)
        identity_score = getattr(scorer, "identity_score", scorer.score)
        for condition in conditions:
            protocol = cached_protocol(test, condition, spl, seed)
            clean = (protocol.info.fault == "clean").to_numpy()
            for k in ks:
                tic = time.perf_counter()
                scores = np.asarray(scorer.score(protocol.queries, protocol.references[:k]), float)
                timing[(condition, k)].append((time.perf_counter() - tic) / len(scores))
                if condition == "fixed" and k == MAX_K and getattr(scorer, "uses_references", True):
                    record["score_sensitivity"] = score_sensitivity(scores, protocol.info)
                identity = []                          # not defined for scores that ignore the references
                if getattr(scorer, "uses_references", True):
                    identity_scores = np.stack([identity_score(protocol.queries[clean],
                                                               identity_references(p, test, condition, spl, seed, k))
                                                for p in players], axis=1)
                    identity = (np.array(players)[np.argmin(identity_scores, axis=1)] == test)
                raw[(condition, k)].append(arrange(scores, protocol.info, identity, test))
        parameters = int(scorer.parameters)
        save_partial(scorer.name, settings, raw=raw, timing=timing, fold_records=fold_records, parameters=parameters)
        log(f"{scorer.name}: fold {fold['fold']} (test {test}) done in {time.perf_counter() - started:.0f} s")
    results = {"model": scorer.name, "parameters": parameters, "seed": seed,
               "training_seed": getattr(scorer, "training_seed", None), "folds": fold_records, "settings": {}}
    for key in ("sensitivity", "score_sensitivity"):
        if all(key in f for f in fold_records):
            results[key] = pd.DataFrame([f[key] for f in fold_records]).mean().to_dict()
    if all("localisation" in f for f in fold_records):
        results["localisation"] = localisation_results(fold_records, conditions)
    for (condition, k), folds in raw.items():
        summary = aggregate(folds, n_bootstrap, seed)
        summary["ms_per_shot"] = 1000 * float(np.mean(timing[(condition, k)]))
        summary["queries"] = int(sum(f.matrix.size for f in folds))
        results["settings"][f"{condition}_k{k}"] = summary
    save_results(results)
    clear_partial(scorer.name)
    return results


def load_partial(name, settings):
    """What an interrupted run of this name saved under the same settings, or None."""
    path = PARTIAL / f"{name}.pkl"
    if not path.is_file():
        return None
    with open(path, "rb") as f:
        state = pickle.load(f)
    return state if state["settings"] == settings else None


def save_partial(name, settings, **state):
    """Keep finished folds, so an interrupted run loses only the fold in progress (written whole or not at all)."""
    PARTIAL.mkdir(parents=True, exist_ok=True)
    temporary = PARTIAL / f"{name}.part"
    with open(temporary, "wb") as f:
        pickle.dump({"settings": settings, **state}, f)
    temporary.replace(PARTIAL / f"{name}.pkl")


def clear_partial(name):
    (PARTIAL / f"{name}.pkl").unlink(missing_ok=True)


def fold_localisation(scorer, fold, conditions, spl, seed=SEED):
    """Localisation of a fitted dense scorer on one fold, with thresholds from the validation player."""
    out = {}
    for condition in conditions:
        held = cached_protocol(fold["validation"][0], condition, spl, seed)
        threshold = choose_threshold(scorer.deviation_map(held.queries, held.references[:MAX_K]), held.info)
        protocol = cached_protocol(fold["test"][0], condition, spl, seed)
        cells = localisation(scorer.deviation_map(protocol.queries, protocol.references[:MAX_K]), protocol.info, threshold)
        out[condition] = {"threshold": threshold, **localisation_summary(cells)}
    return out


def localisation_results(fold_records, conditions):
    return {condition: localisation_summary(pd.concat([pd.DataFrame(f["localisation"][condition]["by_cell"])
                                                       for f in fold_records]).groupby(["fault", "magnitude"],
                                                                                       sort=False).mean().reset_index())
            for condition in conditions}


def save_results(results):
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{results['model']}.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    rows = []
    for setting, s in results["settings"].items():
        condition, k = setting.rsplit("_k", 1)
        rows.append({"model": results["model"], "condition": condition, "k": int(k),
                     "mean_auc": s["mean_auc"]["value"], "auc_ci_low": s["mean_auc"]["ci"][0],
                     "auc_ci_high": s["mean_auc"]["ci"][1], "spearman": s["mean_spearman"]["value"],
                     "identity": s["identity"]["value"], "make_miss_auc": s["make_miss_auc"]["value"],
                     "parameters": results["parameters"], "ms_per_shot": s["ms_per_shot"],
                     "seed": results.get("training_seed"),
                     "fit_seconds": sum(f.get("train_seconds", f["fit_seconds"]) for f in results.get("folds", []))})
    new = pd.DataFrame(rows)
    if SUMMARY_CSV.exists():
        old = pd.read_csv(SUMMARY_CSV)
        new = pd.concat([old[old.model != results["model"]], new], ignore_index=True)
    new.round(4).to_csv(SUMMARY_CSV, index=False, lineterminator="\n")


def load_results(model):
    return json.loads((RESULTS / f"{model}.json").read_text(encoding="utf-8"))


def per_player(models, setting="fixed_k10"):
    """Mean AUC per test player; several result files (e.g. seeds of one model) are averaged per player."""
    models = [models] if isinstance(models, str) else list(models)
    table = pd.DataFrame({m: {f["test"]: f["mean_auc"] for f in load_results(m)["settings"][setting]["per_fold"]}
                          for m in models})
    return table.mean(axis=1).sort_index()


def sensitivity_table(models, key="sensitivity"):
    """Sensitivity ratios (``key``: "sensitivity" or "score_sensitivity") averaged over folds and result
    files (e.g. seeds): fault, magnitude, ratio, std."""
    models = [models] if isinstance(models, str) else list(models)
    per_fold = pd.DataFrame([f[key] for m in models for f in load_results(m)["folds"]])
    keys = [c.split("|") for c in per_fold.columns]
    return pd.DataFrame({"fault": [k for k, _ in keys], "magnitude": [float(m) for _, m in keys],
                         "ratio": per_fold.mean().to_numpy(), "std": per_fold.std().to_numpy()})


def localisation_table(models, condition="fixed"):
    """Per-fault localisation averaged over folds and result files (seeds), with the mean over faults."""
    models = [models] if isinstance(models, str) else list(models)
    tables = [pd.DataFrame(load_results(m)["localisation"][condition]["by_fault"]).T for m in models]
    table = sum(tables) / len(tables)
    table.loc["mean over faults"] = table.mean()
    return table.rename(columns={"iou": "IoU", "dice": "Dice"})


def validation_auc(models, condition="fixed"):
    """Validation players' mean AUC averaged over folds and result files; for model selection only."""
    models = [models] if isinstance(models, str) else list(models)
    return float(np.mean([f["validation_auc"][condition] for m in models for f in load_results(m)["folds"]]))


def compare(a, b, setting="fixed_k10", names=None):
    """Model A vs model B over the test players: mean +/- std of mean AUC and how many players A beats B in.

    a, b: a model name or a list of names (seeds, averaged per player).
    """
    names = names or [a if isinstance(a, str) else a[0].rsplit("-seed", 1)[0],
                      b if isinstance(b, str) else b[0].rsplit("-seed", 1)[0]]
    players = pd.DataFrame({names[0]: per_player(a, setting), names[1]: per_player(b, setting)})
    players["difference"] = players[names[0]] - players[names[1]]
    return {"a": names[0], "b": names[1], "setting": setting,
            "a_mean": float(players[names[0]].mean()), "a_std": float(players[names[0]].std()),
            "b_mean": float(players[names[1]].mean()), "b_std": float(players[names[1]].std()),
            "wins": int((players.difference > 0).sum()), "players_compared": int(len(players)),
            "per_player": players}


# ---------------------------------------------------------------- leave-one-fault-type-out

def restrict(protocol, kinds):
    """The protocol with only clean queries and the given fault types (same cached queries)."""
    keep = protocol.info.fault.isin(["clean", *kinds]).to_numpy()
    return Protocol(protocol.player, protocol.condition, protocol.references, protocol.queries[keep],
                    protocol.info[keep].reset_index(drop=True), protocol.reference_trials)


def lofo_evaluate(name, fit_scorer, held_out_faults=None, conditions=CONDITIONS, seed=SEED, n_bootstrap=BOOTSTRAP,
                  log=print, extra=None, folds=None, protocols=None):
    """Leave-one-fault-type-out x leave-one-player-out evaluation of one model.

    ``fit_scorer(fold, held_out, spl, validation)`` returns a scorer fitted for that player fold without
    the held-out fault type; ``validation`` is the validation player's fixed protocol restricted to the
    other fault types (for any tuning). ``folds``: fold ids to run (default: all). Also records, per
    fold, the mean AUC on the test player's other ("seen") fault types: for a model trained on faults
    this is its in-distribution AUC, so seen minus held-out is the generalisation gap. Saves
    outputs/pose/results/lofo/<name>.json and rows in data/pose/results_lofo.csv. ``protocols(player,
    condition, spl, seed, fold)`` supplies the protocols (default: the cached 2D ones; e.g. ``protocol_3d``,
    or protocols lifted to 3D by the fold's own lifter, hence the fold id).
    """
    splits = json.loads(datasets.SPLITS.read_text(encoding="utf-8"))
    spl = load_spl()
    source = protocols or (lambda player, condition, spl, seed, fold=None: cached_protocol(player, condition, spl, seed))
    held_out_faults = held_out_faults or list(faults.MAGNITUDES)
    scores = {(h, c): [] for h in held_out_faults for c in conditions}
    cells = {(h, c): [] for h in held_out_faults for c in conditions}
    records = []
    settings = {"held_out": list(held_out_faults), "conditions": list(conditions), "seed": seed, "folds": folds}
    saved = load_partial(f"lofo-{name}", settings)
    if saved:
        scores, cells, records = saved["scores"], saved["cells"], saved["records"]
        log(f"{name}: resuming after {len(records)} finished held-out runs")
    for fold in [f for f in splits["folds"] if folds is None or f["fold"] in folds]:
        test, validation_player = fold["test"][0], fold["validation"][0]
        for held_out in held_out_faults:
            if any(r["fold"] == fold["fold"] and r["held_out"] == held_out for r in records):
                continue
            training_faults = [f for f in faults.MAGNITUDES if f != held_out]
            started = time.perf_counter()
            scorer = fit_scorer(fold, held_out, spl, restrict(source(validation_player, conditions[0], spl, seed,
                                                                     fold=fold["fold"]), training_faults))
            record = {"fold": fold["fold"], "test": test, "held_out": held_out,
                      "fit_seconds": time.perf_counter() - started, **getattr(scorer, "fold_info", {}),
                      "validation_auc": {}, "seen_auc": {}, "threshold": {}}
            for condition in conditions:
                held = restrict(source(validation_player, condition, spl, seed, fold=fold["fold"]), training_faults)
                record["validation_auc"][condition] = held.mean_auc(scorer.score(held.queries, held.references[:MAX_K]))
                seen = restrict(source(test, condition, spl, seed, fold=fold["fold"]), training_faults)
                record["seen_auc"][condition] = seen.mean_auc(scorer.score(seen.queries, seen.references[:MAX_K]))
                protocol = restrict(source(test, condition, spl, seed, fold=fold["fold"]), [held_out])
                fold_scores = np.asarray(scorer.score(protocol.queries, protocol.references[:MAX_K]), float)
                scores[(held_out, condition)].append(arrange(fold_scores, protocol.info, (), test))
                if hasattr(scorer, "deviation_map"):
                    threshold = choose_threshold(scorer.deviation_map(held.queries, held.references[:MAX_K]), held.info)
                    maps = scorer.deviation_map(protocol.queries, protocol.references[:MAX_K])
                    cells[(held_out, condition)].append(localisation(maps, protocol.info, threshold))
                    record["threshold"][condition] = threshold
            records.append(record)
            save_partial(f"lofo-{name}", settings, scores=scores, cells=cells, records=records)
            log(f"{name}: fold {fold['fold']} (test {test}), held out {held_out}: "
                f"{time.perf_counter() - started:.0f} s")
    results = {"model": name, "seed": seed, **(extra or {}), "folds": records, "held_out": {}}
    for (held_out, condition), folds in scores.items():
        summary = aggregate(folds, n_bootstrap, seed)
        entry = {"auc": summary["fault_auc"][held_out], "cell_auc": summary["cell_auc"],
                 "spearman": summary["spearman"][held_out],
                 "per_fold": {f.test: fold_metrics(f)["fault_auc"][held_out] for f in folds}}
        if cells[(held_out, condition)]:
            mean = pd.concat(cells[(held_out, condition)]).groupby(["fault", "magnitude"], sort=False).mean().reset_index()
            entry["localisation"] = localisation_summary(mean)["by_fault"][held_out]
        results["held_out"].setdefault(held_out, {})[condition] = entry
    save_lofo(results)
    clear_partial(f"lofo-{name}")
    return results


def save_lofo(results):
    LOFO_RESULTS.mkdir(parents=True, exist_ok=True)
    (LOFO_RESULTS / f"{results['model']}.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    rows = []
    for held_out, by_condition in results["held_out"].items():
        for condition, entry in by_condition.items():
            folds = [f for f in results["folds"] if f["held_out"] == held_out]
            loc = entry.get("localisation", {})
            rows.append({"model": results["model"], "held_out": held_out, "condition": condition,
                         "auc": entry["auc"]["value"], "auc_ci_low": entry["auc"]["ci"][0],
                         "auc_ci_high": entry["auc"]["ci"][1], "token_auc": loc.get("token_auc"),
                         "joint_hit": loc.get("joint_hit"), "frame_hit": loc.get("frame_hit"),
                         "iou": loc.get("iou"), "dice": loc.get("dice"),
                         "validation_auc": float(np.mean([f["validation_auc"][condition] for f in folds])),
                         "seed": results.get("training_seed"),
                         "fit_seconds": sum(f.get("train_seconds", f["fit_seconds"]) for f in folds)})
    new = pd.DataFrame(rows)
    if LOFO_CSV.exists():
        old = pd.read_csv(LOFO_CSV)
        new = pd.concat([old[old.model != results["model"]], new], ignore_index=True)
    new.round(4).to_csv(LOFO_CSV, index=False, lineterminator="\n")


def load_lofo(model):
    return json.loads((LOFO_RESULTS / f"{model}.json").read_text(encoding="utf-8"))


def lofo_per_player(models, condition="fixed"):
    """[players x held-out faults] AUC, averaged over result files (seeds); plus the mean over held-out faults."""
    models = [models] if isinstance(models, str) else list(models)
    tables = [pd.DataFrame({h: v[condition]["per_fold"] for h, v in load_lofo(m)["held_out"].items()}) for m in models]
    table = sum(tables) / len(tables)
    table["mean over held-out faults"] = table.mean(axis=1)
    return table.sort_index()


# ---------------------------------------------------------------- own-footage split

def shot_source_seconds(shot, ranges):
    """Time of a labelled shot's start in its source recording (clip start + frame / fps)."""
    clip = ranges[ranges["clip"] == shot.shot_uid.rsplit("_", 1)[0]]
    if clip.empty:
        return None, None
    return clip.video.iloc[0], float(clip.start_s.iloc[0] + shot.start_frame / shot.fps)


def build_own_split():
    """Own test (the shooting side's test clips) vs own adaptation (everything else, ± 2 s away)."""
    from courtvision.pose import unlabelled
    ranges = unlabelled.labelled_ranges()
    test_ranges = ranges[ranges["clip"].isin(OWN_TEST_CLIPS)]
    labelled = training_shots()
    folder = labelled.source_csv.str.split("/").str[1]
    test = labelled[folder.isin(OWN_TEST_CLIPS)]
    rows, excluded = [], []
    for shot in labelled[~folder.isin(OWN_TEST_CLIPS)].itertuples():
        video, seconds = shot_source_seconds(shot, ranges)
        rows.append((shot.shot_uid, "labelled", shot.player_id, video, seconds))
    mined = pd.read_csv(unlabelled.INDEX_CSV)
    for shot in mined[mined.status == "ok"].itertuples():
        rows.append((shot.shot_uid, "mined", shot.player_id, shot.video_id, shot.release_frame / shot.fps))
    adaptation = []
    for uid, kind, player, video, seconds in rows:
        if seconds is not None and not unlabelled.outside_labelled([seconds], video, test_ranges, MARGIN_S)[0]:
            excluded.append(uid)
        else:
            adaptation.append({"shot_uid": uid, "kind": kind, "player_id": player, "video": video,
                               "source_seconds": None if seconds is None else round(seconds, 2)})
    adaptation = pd.DataFrame(adaptation)
    split = {
        "note": "Own test is used only for final own-footage results, never for decisions.",
        "test": {"clips": list(OWN_TEST_CLIPS),
                 "source_ranges_s": test_ranges[["video", "clip", "start_s", "end_s"]].to_dict("records"),
                 "shots": sorted(test.shot_uid),
                 "counts": test.player_id.value_counts().sort_index().to_dict()},
        "adaptation": {"labelled": sorted(adaptation.shot_uid[adaptation.kind == "labelled"]),
                       "mined": sorted(adaptation.shot_uid[adaptation.kind == "mined"]),
                       "counts": {kind: g.player_id.value_counts().sort_index().to_dict()
                                  for kind, g in adaptation.groupby("kind")},
                       "source_time": {r.shot_uid: {"video": r.video, "seconds": r.source_seconds}
                                       for r in adaptation.itertuples()}},
        "excluded_near_test_ranges": sorted(excluded),
        "margin_s": MARGIN_S,
    }
    OWN_SPLIT.write_text(json.dumps(split, indent=1) + "\n", encoding="utf-8", newline="\n")
    return split


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["own-split"])
    parser.parse_args()
    split = build_own_split()
    print("test:", split["test"]["counts"], "| adaptation:", split["adaptation"]["counts"],
          "| excluded:", len(split["excluded_near_test_ranges"]))


if __name__ == "__main__":
    main()
