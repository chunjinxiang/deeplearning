"""Task 10b checks: does more data help (learning curves), and would 3D help (3D oracle)?

- Learning curves: v2 (``v2-stt-nce0``: masked modelling, lambda_nce = 0; dense Mahalanobis scoring) and
  B2 trained on reduced training sets: the first 1 or 2 training players by participant ID, or all 3
  players with a seeded half of each player's trials (``evaluate.training_subset``). Standard protocol,
  k = 10, fixed and random cameras, one seed. The full-data points are the task 9 v2 (seed 0) and
  section 1 B2 results.
- 3D oracle: B2 and B5-kNN on the canonical SPL 3D sequences (``evaluate.protocol_3d``), evaluated
  leave-one-fault-type-out on the same references, queries and faults as the comparator (section 5),
  with Gaussian noise of 0-0.15 torso lengths on every 3D joint (training data, references, queries).

- Navy check (task 10d): 5 navy and 5 red adaptation windows as skeletons on a plain background, after
  mirroring, with the release frame marked, plus per-shot numbers: does the shooting arm sit on the same side
  and peak at the same time for both players?

Usage: python -m courtvision.pose.checks [curves] [oracle] [navy]
"""
import functools
import json
import sys
import time

import numpy as np
import pandas as pd

from courtvision.pose import baselines, dense, evaluate, extract, kinematics
from courtvision.pose.preprocess import GRID48
from courtvision.pose.shot_index import ROOT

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


NAVY_FIGURE = ROOT / "outputs/pose/figures/navy_check.png"
NAVY_JSON = ROOT / "data/pose/navy_check.json"
STRIP_TIMES = (-0.6, -0.3, -0.1, 0.0, 0.1, 0.3)
SHOOTING_SHOULDER, SHOOTING_ELBOW, SHOOTING_WRIST, GUIDE_WRIST = 6, 8, 10, 9


def window_numbers(window):
    """Per-window checks on a normalised window (right-handed after mirroring, x right, y up)."""
    release = int(np.argmin(np.abs(GRID48)))
    wrist, guide = window[:, SHOOTING_WRIST, :2], window[:, GUIDE_WRIST, :2]
    shoulder, elbow = window[:, SHOOTING_SHOULDER, :2], window[:, SHOOTING_ELBOW, :2]
    return {"wrist_above_shoulder_at_release": float(wrist[release, 1] - shoulder[release, 1]),
            "shooting_above_guide_at_release": float(wrist[release, 1] - window[release, GUIDE_WRIST, 1]),
            "wrist_peak_after_release_s": float(GRID48[int(np.argmax(wrist[:, 1]))]),
            "elbow_angle_at_release": float(kinematics.joint_angle(shoulder[release:release + 1], elbow[release:release + 1],
                                                                   wrist[release:release + 1])[0]),
            "shooting_shoulder_x": float(np.median(shoulder[:, 0] - window[:, 5, 0])),
            "guide_wrist_above_shoulder": float(np.median(guide[release - 6:release + 1, 1] - window[release - 6:release + 1, 5, 1]))}


def navy_check(write=True):
    from courtvision.pose import score_diagnosis
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sequences, table = score_diagnosis.own_shots()
    numbers = pd.DataFrame([{"player": row.player, "recording": row.recording, "shot_uid": row.shot_uid,
                             **window_numbers(sequences[row.row])} for row in table.itertuples()])
    chosen = []
    for player in ("navy", "red"):
        for recording, count in (("01", 3), ("02", 2)):
            rows = table[(table.player == player) & (table.recording == recording)]
            chosen += [rows.iloc[int(i)] for i in np.linspace(0, len(rows) - 1, count).round()]
    ink, muted, surface, line = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
    shooting, guide, release = "#2a78d6", "#eb6834", "#0b0b0b"
    figure, axes = plt.subplots(len(chosen), len(STRIP_TIMES) + 1, figsize=(13, 2.1 * len(chosen)), facecolor=surface,
                                gridspec_kw={"width_ratios": [1] * len(STRIP_TIMES) + [1.7]})
    for row, shot in zip(axes, chosen):
        window = sequences[shot.row]
        for axis, moment in zip(row, STRIP_TIMES):
            pose = window[int(np.argmin(np.abs(GRID48 - moment))), :, :2]
            for a, b in extract.EDGES:
                colour = shooting if (a, b) in ((6, 8), (8, 10)) else guide if (a, b) in ((5, 7), (7, 9)) else "#a9a8a2"
                axis.plot(pose[[a, b], 0], pose[[a, b], 1], color=colour, linewidth=2)
            axis.set_xlim(-2, 2)
            axis.set_ylim(-2.3, 2.7)
            axis.set_aspect("equal")
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_color(release if moment == 0.0 else line)
                spine.set_linewidth(2 if moment == 0.0 else 0.8)
            axis.set_facecolor(surface)
        row[0].set_ylabel(f"{shot.player} {shot.recording}", color=ink, fontsize=9)
        curve = row[-1]
        curve.plot(GRID48, window[:, SHOOTING_WRIST, 1], color=shooting, linewidth=2, label="shooting wrist height")
        curve.plot(GRID48, window[:, GUIDE_WRIST, 1], color=guide, linewidth=2, label="guide wrist height")
        curve.axvline(0, color=release, linewidth=1)
        curve.grid(axis="y", color=line, linewidth=0.8)
        curve.tick_params(colors=muted, length=0, labelsize=8)
        for spine in ("top", "right", "left"):
            curve.spines[spine].set_visible(False)
        curve.spines["bottom"].set_color(line)
        curve.set_facecolor(surface)
    for axis, moment in zip(axes[0], STRIP_TIMES):
        axis.set_title("release" if moment == 0.0 else f"{moment:+.1f} s", color=ink, fontsize=9)
    axes[0, -1].set_title("wrist height, torso lengths", color=ink, fontsize=9)
    axes[0, -1].legend(frameon=False, fontsize=7, labelcolor=muted, loc="upper left")
    axes[-1, -1].set_xlabel("seconds from release", color=muted, fontsize=9)
    figure.tight_layout()
    summary = {f"{player} {recording}": {"shots": int(len(rows)), **rows.drop(columns=["player", "recording", "shot_uid"]).median().to_dict(),
                                         "share_wrist_above_shoulder": float((rows.wrist_above_shoulder_at_release > 0).mean()),
                                         "share_shooting_above_guide": float((rows.shooting_above_guide_at_release > 0).mean())}
               for (player, recording), rows in numbers.groupby(["player", "recording"])}
    if write:
        NAVY_FIGURE.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(NAVY_FIGURE, facecolor=surface, dpi=130)
        NAVY_JSON.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8", newline="\n")
    plt.close(figure)
    return summary


def main():
    parts = sys.argv[1:] or ["curves", "oracle"]
    started = time.perf_counter()

    def log(message):
        print(f"[{(time.perf_counter() - started) / 60:5.1f} min] {message}", flush=True)

    if "curves" in parts:
        learning_curves(log)
    if "oracle" in parts:
        oracle(log=log)
    if "navy" in parts:
        log(json.dumps(navy_check(), indent=1))


if __name__ == "__main__":
    main()
