"""MotionBERT-Lite as a pretrained skeleton backbone (task 10d, pose_02 section 6.2).

The model code is vendored in third_party/motionbert/; the weights are downloaded to .cache/models/ and
checked against the sha256 in data/pose/motionbert_provenance.json.

Input adapter (``adapt``): our normalised COCO-17 windows (x right, y up, torso lengths, right-handed after
mirroring) -> H36M-17 (x, y, confidence), y down, scaled to [-1, 1]:
- the joint mapping is the repo's ``coco2h36m``. Unlike the repo's action loader, confidence is mapped with the
  joints: a joint built from others takes the lowest of their confidences, and is invisible if any is;
- "crop" is the repo's ``crop_scale`` with one scale per window; "fixed" divides by ``FIXED_EXTENT`` torso
  lengths, so a fault that widens the window cannot rescale the whole shot.

Scorers, all under the standard protocol: ``dense_scorer`` (per-token Mahalanobis, as v2), ``pooled_scorer``
(reduced tokens -> PCA + Mahalanobis, as B2) and ``lifted_scorer`` (B2 on the model's own 3D output, rotated to
a body-facing frame from the predicted hips and shoulders, with no camera knowledge). ``VARIANTS`` names the
backbones: frozen, or fine-tuned per fold on the SPL training players (masked motion modelling as v2, or
supervised lifting in the camera or canonical frame). Backbone 1e-5, heads 1e-4.

Usage: python -m courtvision.pose.motionbert sanity | check-weights
       python -m courtvision.pose.motionbert evaluate [--variants ...] [--seeds 0]
       python -m courtvision.pose.motionbert retention --variants mb-frozen mb-lift-camera mb-lift-canonical
       python -m courtvision.pose.motionbert relocalise --variants mb-frozen
"""
import argparse
import gc
import json
import sys
import urllib.request
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from courtvision.pose import baselines, datasets, dense, evaluate, extract, faults, lifting, preprocess, project, train
from courtvision.pose.shot_index import ROOT

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from third_party.motionbert.DSTformer import DSTformer  # noqa: E402

PROVENANCE = json.loads((ROOT / "data/pose/motionbert_provenance.json").read_text(encoding="utf-8"))
WEIGHTS = ROOT / ".cache/models/motionbert_lite.bin"
WEIGHTS_URL = (f"{PROVENANCE['weights']['repository']}/resolve/{PROVENANCE['weights']['revision']}/"
               f"{PROVENANCE['weights']['file']}")
LITE = dict(dim_in=3, dim_out=3, dim_feat=256, dim_rep=512, depth=5, num_heads=8, mlp_ratio=4, maxlen=243, num_joints=17)
FIXED_EXTENT = 5.0                # torso lengths across the [-1, 1] box in "fixed" normalisation
BACKBONE_LR, HEAD_LR = 1e-5, 1e-4
FIGURE = ROOT / "outputs/pose/figures/motionbert_sanity.png"
RETENTION_JSON = ROOT / "data/pose/motionbert_fault_retention.json"

# H36M joint -> the COCO joints it is the mean of (repeats weight a joint's share).
H36M_SOURCES = [(11, 12, 11, 12), (12,) * 4, (14,) * 4, (16,) * 4, (11,) * 4, (13,) * 4, (15,) * 4, (11, 12, 5, 6),
                (5, 6, 5, 6), (0,) * 4, (1, 2, 1, 2), (5,) * 4, (7,) * 4, (9,) * 4, (6,) * 4, (8,) * 4, (10,) * 4]
H36M_NAMES = ["root", "right hip", "right knee", "right ankle", "left hip", "left knee", "left ankle", "belly", "neck",
              "nose", "head", "left shoulder", "left elbow", "left wrist", "right shoulder", "right elbow", "right wrist"]
H36M_EDGES = [(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (0, 7), (7, 8), (8, 9), (9, 10), (8, 11), (11, 12), (12, 13),
              (8, 14), (14, 15), (15, 16)]
ROOT_JOINT, NECK, LEFT_HIP, RIGHT_HIP, LEFT_SHOULDER, RIGHT_SHOULDER = 0, 8, 4, 1, 11, 14
# COCO joint -> the H36M token that stands for it (the eyes and ears share the head token).
COCO_FROM_H36M = [9, 10, 10, 10, 10, 11, 14, 12, 15, 13, 16, 4, 1, 5, 2, 6, 3]


# ---------------------------------------------------------------- weights and model

def weights(path=WEIGHTS):
    """The pinned pretrained weights, downloaded once and always checked."""
    expected = PROVENANCE["weights"]["sha256"]
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(WEIGHTS_URL, path.with_suffix(".part"))
        path.with_suffix(".part").replace(path)
    if extract.digest(path) != expected:
        raise ValueError(f"{path.name} does not match the recorded sha256.")
    return path


class Backbone(nn.Module):
    """DSTformer plus a small decoder for masked motion modelling. Inputs come from ``adapt``."""

    def __init__(self, decoder=True, **config):
        super().__init__()
        self.net = DSTformer(**{**LITE, **config})
        self.decoder = nn.Sequential(nn.Linear(config.get("dim_rep", LITE["dim_rep"]), 256), nn.GELU(),
                                     nn.Linear(256, 2)) if decoder else None

    def forward(self, x):
        """3D output [B, F, 17, 3]."""
        return self.net(x)

    def tokens(self, x):
        """Per-frame, per-joint features [B, F, 17, dim_rep]."""
        return self.net.get_representation(x)

    def layer_tokens(self, x, block):
        """Output of block ``block`` (1 to depth) [B, F, 17, dim_feat]: the steps of ``DSTformer.forward`` up to there."""
        net, (batch, frames, joints, channels) = self.net, x.shape
        out = net.joints_embed(x.reshape(-1, joints, channels)) + net.pos_embed
        out = out.reshape(batch, frames, joints, -1) + net.temp_embed[:, :frames, :, :]
        out = net.pos_drop(out.reshape(batch * frames, joints, -1))
        for index in range(block):
            spatial, temporal = net.blocks_st[index](out, frames), net.blocks_ts[index](out, frames)
            if net.att_fuse:
                alpha = net.ts_attn[index](torch.cat([spatial, temporal], dim=-1)).softmax(dim=-1)
                out = spatial * alpha[:, :, 0:1] + temporal * alpha[:, :, 1:2]
            else:
                out = (spatial + temporal) * 0.5
        return out.reshape(batch, frames, joints, -1)

    def masked_forward(self, x, mask):
        """(a pooled embedding, predicted x, y [B, F, 17, 2]) with masked joint-frames zeroed, as ``train.apply_mask``."""
        visible = x.masked_fill(mask[..., None], 0.0)
        tokens = self.tokens(visible)
        return tokens.mean(dim=(1, 2)), self.decoder(tokens)

    def freeze_blocks(self, count):
        for blocks in (self.net.blocks_st, self.net.blocks_ts):
            for block in blocks[:count]:
                block.requires_grad_(False)

    def parameter_groups(self):
        """Low rate for the pretrained backbone, higher for the output heads."""
        heads = list(self.net.head.parameters()) + (list(self.decoder.parameters()) if self.decoder is not None else [])
        ids = {id(p) for p in heads}
        return [{"params": [p for p in self.parameters() if id(p) not in ids and p.requires_grad], "lr": BACKBONE_LR},
                {"params": heads, "lr": HEAD_LR}]

    @property
    def parameter_count(self):
        return sum(p.numel() for p in self.net.parameters())


def load_checkpoint(path=None, device="cpu"):
    """The model state of the pretrained checkpoint (no pickled code: ``weights_only``)."""
    state = torch.load(path or weights(), map_location=device, weights_only=True)["model_pos"]
    return {key.removeprefix("module."): value for key, value in state.items()}


def pretrained(device=None, decoder=True):
    """MotionBERT-Lite with the pinned pretrained weights, in eval mode."""
    model = Backbone(decoder)
    model.net.load_state_dict(load_checkpoint())
    return model.to(device or ("cuda" if torch.cuda.is_available() else "cpu")).eval()


# ---------------------------------------------------------------- input adapter

SOURCES = np.array(H36M_SOURCES)


def coco_to_h36m(values):
    """COCO-17 [..., 17, C] -> H36M-17: the mean of each joint's sources; the last channel, if C == 3 (visibility or
    confidence), is the lowest of them instead, and a joint with an invisible source is zeroed."""
    values = np.asarray(values, np.float32)
    out = values[..., SOURCES, :].mean(axis=-2)
    if values.shape[-1] == 3:
        out[..., 2] = values[..., SOURCES, 2].min(axis=-1)
        out[out[..., 2] <= 0] = 0.0
    return out


def coco_to_h36m_3d(points):
    """3D points [..., 17, 3] -> H36M-17; every channel is a coordinate."""
    return np.asarray(points, np.float32)[..., SOURCES, :].mean(axis=-2)


def normalise(h36m, mode="crop"):
    """(H36M windows [..., 48, 17, 3] with y flipped and scaled to [-1, 1], scale per window). The scale is the
    width in the input's units of the [-1, 1] box."""
    h36m = np.array(h36m, np.float32)
    if mode not in ("crop", "fixed"):
        raise ValueError(f"unknown normalisation {mode!r}")
    visible = h36m[..., 2] > 0
    xy = h36m[..., :2] * [1.0, -1.0]
    if mode == "fixed":
        scale = np.full(h36m.shape[:-3], FIXED_EXTENT, np.float32)
        centre = np.zeros(h36m.shape[:-3] + (2,), np.float32)
    else:
        axes = (-3, -2)
        low = np.where(visible[..., None], xy, np.inf).min(axis=axes)
        high = np.where(visible[..., None], xy, -np.inf).max(axis=axes)
        scale = np.maximum((high - low).max(axis=-1), 1e-6)
        centre = (low + high) / 2
    box = np.clip((xy - centre[..., None, None, :]) / scale[..., None, None, None] * 2, -1, 1)
    out = np.concatenate([box, h36m[..., 2:3]], axis=-1).astype(np.float32)
    out[~visible] = 0.0
    return out, scale


def adapt(views, mode="crop"):
    """Our normalised COCO windows [..., 48, 17, 3] (NaN if missing) -> MotionBERT input [..., 48, 17, 3]."""
    return normalise(coco_to_h36m(train.model_input(views)), mode)[0]


def facing_frame(points):
    """Camera-frame 3D [..., 48, 17, 3] (y down, H36M) -> root-relative, torso-scaled, rotated about the vertical so
    the mean hip and shoulder lines point along +x. Uses only the predicted joints."""
    points = np.asarray(points, np.float32)
    line = (points[..., RIGHT_HIP, :] - points[..., LEFT_HIP, :]
            + points[..., RIGHT_SHOULDER, :] - points[..., LEFT_SHOULDER, :]).mean(axis=-2)
    angle = np.arctan2(line[..., 2], line[..., 0])
    cos, sin = np.cos(angle)[..., None, None], np.sin(angle)[..., None, None]
    relative = points - points[..., ROOT_JOINT:ROOT_JOINT + 1, :]
    x, y, z = relative[..., 0], relative[..., 1], relative[..., 2]
    rotated = np.stack([x * cos + z * sin, y, z * cos - x * sin], axis=-1)
    torso = np.linalg.norm(relative[..., NECK, :], axis=-1)
    return rotated / np.maximum(np.median(torso, axis=-1), 1e-6)[..., None, None, None]


# ---------------------------------------------------------------- features and scorers

@dataclass(frozen=True)
class Variant:
    objective: str = "frozen"         # "frozen", "masked", "lift-camera" or "lift-canonical"
    normalisation: str = "crop"
    freeze_blocks: int = 0
    block: int | None = None          # use this block's output (1 to depth) instead of the last layer


VARIANTS = {"mb-frozen": Variant(), "mb-frozen-fixed": Variant(normalisation="fixed"),
            "mb-masked": Variant("masked"), "mb-lift-camera": Variant("lift-camera"),
            "mb-lift-canonical": Variant("lift-canonical"), "mb-frozen-block1-fixed": Variant(normalisation="fixed", block=1),
            **{f"mb-frozen-block{block}": Variant(block=block) for block in range(1, LITE["depth"] + 1)}}
# v2's budget, at batch 32: this objective runs two views per step, so 64 needs about 25 GB and spills out of a 16 GB GPU.
MASKED_CONFIG = train.TrainConfig(objective="masked", lambda_nce=0.0, stop_on="recon", amp=True, batch_size=32)
LIFT_CONFIG = lifting.LifterConfig()


def flushed(message):
    print(message, flush=True)


def fold_of(metadata, validation):
    folds = json.loads(datasets.SPLITS.read_text(encoding="utf-8"))["folds"]
    if validation is not None:
        return next(f["fold"] for f in folds if f["validation"][0] == validation.player)
    players = sorted(metadata.participant.unique())
    return next(f["fold"] for f in folds if sorted(f["train"]) == players)


def run_dir(name, fold, seed):
    return train.RUNS / name / f"fold{fold}" / f"seed{seed}"


def motion_loss(prediction, target, config):
    """MPJPE and velocity (the bone term of ``lifting.lifter_loss`` is for COCO joints)."""
    parts = {"mpjpe": lifting.mpjpe(prediction, target), "velocity": lifting.velocity_error(prediction, target)}
    parts["loss"] = parts["mpjpe"] + config.velocity_weight * parts["velocity"]
    return parts


def camera_target(sequence_3d, info, camera, scale):
    """The window's 3D joints in the model's output frame: root-relative camera coordinates (x right, y down, depth),
    at the scale of the adapted 2D input (weak perspective at the root's median depth)."""
    points = datasets.to_feet(sequence_3d, info["torso_ft"], info["hip_height_ft"])
    _, torso = preprocess.normalise_2d(project.project(points, camera))
    position, right, up, forward = camera.axes()
    relative = points * project.FEET_TO_METRES - position
    coordinates = coco_to_h36m_3d(np.stack([relative @ right, -(relative @ up), relative @ forward], axis=-1))
    depth = np.median(coordinates[:, ROOT_JOINT, 2])
    return (coordinates - coordinates[:, ROOT_JOINT:ROOT_JOINT + 1]) / depth / torso * 2 / scale


class LiftSamples:
    """Training and validation samples for ``lifting.train_lifter``: model input and 3D target in H36M joints."""

    def __init__(self, target, mode):
        self.target, self.mode = target, mode

    def make(self, sequences, metadata, row, rng, limbs, noise, dropout, swap):
        info, camera = metadata.loc[row], project.random_camera(rng)
        canonical = sequences[row]
        if limbs:
            canonical, _ = lifting.augment_limbs(canonical, rng, limbs[0], limbs[1])
        view = evaluate.view(canonical, info, camera)
        if noise or dropout:
            view = project.augment(view, rng, noise, dropout)
        if swap:
            view = lifting.swap_wrists(view, rng, swap)
        x, scale = normalise(coco_to_h36m(train.model_input(view)), self.mode)
        target = camera_target(canonical, info, camera, float(scale)) if self.target == "camera" else coco_to_h36m_3d(canonical)
        return x, np.asarray(target, np.float32)

    def train(self, sequences, metadata, row, rng, config):
        return self.make(sequences, metadata, row, rng, (config.limb_probability, config.max_degrees), config.noise,
                         config.dropout, config.swap_probability)

    def validation(self, sequences, metadata, row, rng, config):
        return self.make(sequences, metadata, row, rng, None, 0.0, 0.0, 0.0)


class MotionBERTTokens:
    """Backbone features: frozen pretrained weights, or a fine-tuned checkpoint per fold (trained if missing)."""

    def __init__(self, name="mb-frozen", seed=0, device=None, reuse=True, batch_size=256):
        self.name, self.variant, self.training_seed = name, VARIANTS[name], seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.reuse, self.batch_size, self.model = reuse, batch_size, None
        self.fold_info = {}

    def fit(self, train_sequences, metadata, validation=None):
        if self.variant.objective == "frozen":
            if self.model is None:
                self.model = pretrained(self.device)
            return self
        return self.fine_tune(metadata, validation)

    def fine_tune(self, metadata, validation):
        fold = fold_of(metadata, validation)
        folder = run_dir(self.name, fold, self.training_seed)
        if self.reuse and (folder / "model.pt").is_file():
            self.load(folder)
            return self
        self.model = None                              # free the previous fold's model and cached inference memory
        gc.collect()
        torch.cuda.empty_cache()
        spl = evaluate.load_spl()
        players = sorted(metadata.participant.unique())
        train_rows = spl[1].index[spl[1].participant.isin(players)]
        validation_rows = spl[1].index[spl[1].participant == validation.player]

        def make_model():
            model = pretrained("cpu")
            model.freeze_blocks(self.variant.freeze_blocks)
            return model

        if self.variant.objective == "masked":
            prepare = lambda views: normalise(coco_to_h36m(views), self.variant.normalisation)[0]    # noqa: E731
            self.model, _ = train.train_encoder(make_model, spl, train_rows, validation_rows, MASKED_CONFIG,
                                                self.training_seed, folder, self.device, prepare=prepare, log=flushed)
        else:
            samples = LiftSamples(self.variant.objective.split("-")[1], self.variant.normalisation)
            self.model, _ = lifting.train_lifter(make_model, spl, train_rows, validation_rows, LIFT_CONFIG, self.training_seed,
                                                 folder, self.device, log=flushed, sample=samples.train,
                                                 validation_sample=samples.validation, loss=motion_loss)
        self.fold_info = dict(self.model.fold_info)
        return self

    def load(self, folder):
        checkpoint = torch.load(folder / "model.pt", map_location="cpu", weights_only=False)
        model = Backbone()
        model.load_state_dict(checkpoint["state_dict"])
        self.model = model.to(self.device).eval()
        log = pd.read_csv(folder / "log.csv")
        self.fold_info = {"epochs": int(len(log)), "best_epoch": int(checkpoint["best_epoch"]),
                          "train_seconds": float(log.seconds.iloc[-1])}

    def run(self, sequences, method):
        inputs = adapt(sequences, self.variant.normalisation)
        autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(self.device).startswith("cuda"))
        out = []
        with torch.no_grad(), autocast:
            for start in range(0, len(inputs), self.batch_size):
                batch = torch.tensor(inputs[start:start + self.batch_size], device=self.device)
                out.append(method(batch).float().cpu().numpy())
        return np.concatenate(out)

    def tokens(self, sequences):
        block = self.variant.block
        return self.run(sequences, self.model.tokens if block is None else lambda batch: self.model.layer_tokens(batch, block))

    def output_3d(self, sequences):
        """The model's 3D output in a body-facing frame (or as trained, for the canonical objective)."""
        points = self.run(sequences, self.model)
        return points if self.variant.objective == "lift-canonical" else facing_frame(points)

    @property
    def parameters(self):
        return self.model.parameter_count if self.model is not None else Backbone().parameter_count


class H36MDense(dense.DenseScorer):
    """Dense scoring on H36M tokens: visibility follows the tokens' joint order, the shot score uses the tokens as
    they are, and ``deviation_map`` is in COCO joint order, as localisation and the app expect."""

    @staticmethod
    def visible(sequences):
        return dense.DenseScorer.visible(coco_to_h36m(train.model_input(sequences)))

    def token_map(self, queries, references):
        """[N, 48, 17] deviation of every H36M token."""
        return super().deviation_map(queries, references)

    def deviation_map(self, queries, references):
        return self.token_map(queries, references)[..., COCO_FROM_H36M]

    def score(self, queries, references):
        return dense.top_mean(self.token_map(queries, references), self.top)


def dense_scorer(name="mb-frozen", seed=0, method="mahalanobis"):
    return H36MDense(MotionBERTTokens(name, seed), method, name=f"{name}-dense-{dense.METHODS[method]}-seed{seed}")


class PooledScorer(baselines.PCAMahalanobis):
    """B2 on reduced backbone tokens instead of coordinates: all frames and joints, then PCA + Mahalanobis."""

    def __init__(self, name="mb-frozen", seed=0, components=None):
        super().__init__(components)
        self.name = f"{name}-pooled-seed{seed}"
        self.training_seed = seed
        self.tokens = H36MDense(MotionBERTTokens(name, seed))

    def fit(self, train_sequences, metadata, validation=None):
        self.tokens.fit(train_sequences, metadata, validation)
        super().fit(train_sequences, metadata, validation)
        self.fold_info.update(self.tokens.fold_info)
        return self

    def features(self, sequences):
        reduced = self.tokens.project(sequences)
        return np.nan_to_num(reduced.reshape(len(reduced), -1))


class LiftedScorer(baselines.PCAMahalanobis):
    """B2 on the backbone's own 3D output."""

    def __init__(self, name="mb-frozen", seed=0, components=None):
        super().__init__(components)
        self.name = f"{name}-3d-b2-seed{seed}"
        self.training_seed = seed
        self.backbone = MotionBERTTokens(name, seed)
        self.cache = {}

    def fit(self, train_sequences, metadata, validation=None):
        self.backbone.fit(train_sequences, metadata, validation)
        if self.backbone.variant.objective != "frozen":
            self.cache = {}
        super().fit(train_sequences, metadata, validation)
        self.fold_info.update(self.backbone.fold_info)
        return self

    def features(self, sequences):
        key = dense.array_key(sequences)
        if key not in self.cache:                      # the component search scores the same arrays again and again
            if len(self.cache) >= 12:
                self.cache.pop(next(iter(self.cache)))
            points = self.backbone.output_3d(sequences)
            self.cache[key] = np.nan_to_num(points.reshape(len(points), -1))
        return self.cache[key]


# ---------------------------------------------------------------- sanity plot

def sanity(path=FIGURE, seed=evaluate.SEED):
    """Input (left) next to the 3D output at release (front and side view), for 3 own and 3 SPL windows."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from courtvision.pose import score_diagnosis
    from courtvision.pose.preprocess import GRID48
    backbone = MotionBERTTokens().fit(None, None)
    own, table = score_diagnosis.own_shots()
    rows = table.groupby(["recording", "player"]).head(1).row.to_numpy()[:3]
    protocol = evaluate.cached_protocol("P0002", "fixed", None, seed)
    clean = protocol.queries[(protocol.info.fault == "clean").to_numpy()][:3]
    windows = np.concatenate([own[rows], clean])
    labels = [f"own {row.recording} {row.player}" for row in table[table.row.isin(rows)].itertuples()] + ["SPL P0002"] * 3
    inputs = adapt(windows)
    points = backbone.run(windows, backbone.model)
    frame = int(np.argmin(np.abs(GRID48)))
    ink, line, surface = "#0b0b0b", "#e4e3df", "#fcfcfb"
    figure, axes = plt.subplots(len(windows), 3, figsize=(8, 2.6 * len(windows)), facecolor=surface)
    for row, label, shot, output in zip(axes, labels, inputs, points):
        panels = ((shot[frame, :, 0], shot[frame, :, 1], "input x, y"), (output[frame, :, 0], output[frame, :, 1], "3D output: front"),
                  (output[frame, :, 2], output[frame, :, 1], "3D output: side (depth, y)"))
        for axis, (x, y, title) in zip(row, panels):
            for a, b in H36M_EDGES:
                colour = "#2a78d6" if a in (14, 15) or b in (14, 15, 16) else "#eb6834" if a in (11, 12) or b in (11, 12, 13) else "#a9a8a2"
                axis.plot(x[[a, b]], y[[a, b]], color=colour, linewidth=2)
            axis.invert_yaxis()
            axis.set_aspect("equal", "datalim")
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_facecolor(surface)
            for spine in axis.spines.values():
                spine.set_color(line)
            axis.set_title(title, color=ink, fontsize=9)
        row[0].set_ylabel(label, color=ink, fontsize=9)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, facecolor=surface, dpi=130)
    plt.close(figure)
    return points


# ---------------------------------------------------------------- runs

def scorers_for(name, seed):
    return {"dense": dense_scorer(name, seed), "pooled": PooledScorer(name, seed), "3d": LiftedScorer(name, seed)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["sanity", "check-weights", "evaluate", "retention", "relocalise"])
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS),
                        default=[name for name, variant in VARIANTS.items() if variant.block is None])
    parser.add_argument("--kinds", nargs="+", default=["dense", "pooled", "3d"], choices=["dense", "pooled", "3d"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = parser.parse_args()
    if args.command == "check-weights":
        path = weights()
        print(f"{path.name}: sha256 ok, {path.stat().st_size} bytes, {pretrained('cpu').parameter_count} parameters")
    elif args.command == "sanity":
        sanity()
        print(f"Saved {FIGURE.relative_to(ROOT)}")
    elif args.command == "relocalise":
        for name in args.variants:
            relocalise(name, log=lambda m: print(m, flush=True))
    elif args.command == "retention":
        saved = json.loads(RETENTION_JSON.read_text(encoding="utf-8")) if RETENTION_JSON.is_file() else {}
        for name in [None] + args.variants:                # None: our lifter from task 10b
            saved[name or "lifter (task 10b)"] = fault_retention(name, log=lambda m: print(m, flush=True))
            RETENTION_JSON.write_text(json.dumps(saved, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps(saved, indent=1))
    else:
        for name in args.variants:
            for seed in args.seeds:
                for kind in args.kinds:
                    scorer = scorers_for(name, seed)[kind]
                    evaluate.evaluate(scorer, ks=(10,), log=lambda m: print(m, flush=True))
                    if kind == "3d":
                        evaluate.lofo_evaluate(f"{name}-3d-b2-lofo-seed{seed}", lofo_fit(name, seed), log=lambda m: print(m, flush=True))


def retention_ratios(lifted, truth, faulted, clean, kind):
    """Per shot, three ratios for one fault, both inputs H36M [n, 48, 17, 3] in torso lengths.

    all_joints: the task 10b measure, mean change over all joints, lifted over true. A model that moves every joint a
    little when a fault changes its input scores high on this without keeping the fault, so it needs the other two.
    fault_joints: the same on the fault's own joints, root-relative in both, as MotionBERT's output is.
    leak: mean lifted change on the other joints over the true change on the fault's joints.
    """
    def change(points):
        return np.linalg.norm(points[faulted] - points[clean], axis=-1).mean(axis=1)

    def relative(points):
        return points - points[..., ROOT_JOINT:ROOT_JOINT + 1, :]

    joints = sorted({COCO_FROM_H36M[j] for j in faults.AFFECTED_JOINTS[kind]})
    others = [j for j in range(lifted.shape[-2]) if j not in joints and j != ROOT_JOINT]
    true_change, lifted_change = change(relative(truth)), change(relative(lifted))
    on_fault = true_change[:, joints].mean(axis=1)
    return {"all_joints": change(lifted).mean(axis=1) / change(truth).mean(axis=1),
            "fault_joints": lifted_change[:, joints].mean(axis=1) / on_fault,
            "leak": lifted_change[:, others].mean(axis=1) / on_fault}


def fault_retention(variant=None, seed=0, log=print):
    """How much of an injected fault survives lifting: ``retention_ratios`` at each fault's largest size, on the fixed
    camera, median per fold, then mean over folds. ``all_joints`` is the measure behind the 47-72% of our lifter
    (task 10b). ``variant`` None measures that lifter again, on the same H36M joints as the backbone."""
    folds = json.loads(datasets.SPLITS.read_text(encoding="utf-8"))["folds"]
    spl = evaluate.load_spl()
    rows = {}
    for fold in folds:
        player = fold["test"][0]
        flat, deep = evaluate.cached_protocol(player, "fixed", spl), evaluate.protocol_3d(player)
        if variant is None:
            lifted = coco_to_h36m_3d(lifting.lift(lifting.load_lifter(fold["fold"]), flat.queries))
        else:
            backbone = MotionBERTTokens(variant, seed)
            views, metadata = evaluate.training_data(fold["train"], spl, evaluate.SEED)
            backbone.fit(views, metadata, evaluate.cached_protocol(fold["validation"][0], "fixed", spl))
            lifted = backbone.output_3d(flat.queries)
        truth = coco_to_h36m_3d(deep.queries[..., :3])
        info = flat.info.reset_index(drop=True)
        clean = dict(zip(info.base[info.fault == "clean"], info.index[info.fault == "clean"]))
        for (kind, magnitude), group in info[info.fault != "clean"].groupby(["fault", "magnitude"]):
            if abs(magnitude) != max(abs(m) for m in info.magnitude[info.fault == kind]):
                continue
            rows_faulted, rows_clean = group.index.to_numpy(), np.array([clean[b] for b in group.base])
            ratios = retention_ratios(lifted, truth, rows_faulted, rows_clean, kind)
            for measure, values in ratios.items():
                rows.setdefault(measure, {}).setdefault(kind, []).append(float(np.median(values)))
        log(f"{variant or 'lifter'}: fold {fold['fold']} done")
    return {measure: {kind: float(np.mean(values)) for kind, values in kinds.items()} for measure, kinds in rows.items()}


def relocalise(name, seed=0, log=print):
    """Recompute localisation of a saved dense result with the COCO-order map; its shot scores do not change."""
    scorer = dense_scorer(name, seed)
    results = evaluate.load_results(scorer.name)
    folds = json.loads(datasets.SPLITS.read_text(encoding="utf-8"))["folds"]
    spl = evaluate.load_spl()
    for fold, record in zip(folds, results["folds"]):
        views, metadata = evaluate.training_data(fold["train"], spl, evaluate.SEED)
        scorer.fit(views, metadata, validation=evaluate.cached_protocol(fold["validation"][0], "fixed", spl))
        record["localisation"] = evaluate.fold_localisation(scorer, fold, evaluate.CONDITIONS, spl)
        log(f"{scorer.name}: localisation of fold {fold['fold']} done")
    results["localisation"] = evaluate.localisation_results(results["folds"], evaluate.CONDITIONS)
    evaluate.save_results(results)
    return results["localisation"]


def lofo_fit(name, seed):
    """For ``evaluate.lofo_evaluate``: B2 on this backbone's 3D output, on the same queries as the lifter."""
    def fit(fold, held_out, spl, validation):
        views, metadata = evaluate.training_data(fold["train"], spl, evaluate.SEED)
        return LiftedScorer(name, seed).fit(views, metadata, validation)
    return fit


if __name__ == "__main__":
    main()
