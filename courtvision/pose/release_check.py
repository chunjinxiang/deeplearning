"""Manual check of the ball-free release on own footage.

For 10 random training-eligible shots per player (seed 0), draw the shooter's skeleton on a plain
background for frames detected_release - 12 ... detected_release + 6, each labelled with its video
frame, and write data/pose/release_check.csv for the true release frame (the frame where the ball
leaves the hand) to be filled in by hand.

Usage: python -m courtvision.pose.release_check
"""
import argparse

import numpy as np
import pandas as pd

from courtvision.pose import kinematics
from courtvision.pose.extract import EDGES, OUT as KEYPOINTS
from courtvision.pose.release import own_shot_release
from courtvision.pose.shot_index import ROOT, training_shots

CHECK_CSV = ROOT / "data/pose/release_check.csv"
STRIPS = ROOT / "outputs/pose/release_check"
BEFORE, AFTER, PER_PLAYER, SEED = 12, 6, 10, 0


def detected_release(shot):
    """(npz data, release) for one shot-index row."""
    data = np.load(KEYPOINTS / f"{shot.shot_uid}.npz")
    found = own_shot_release(data["frame_indices"], data["times"], data["keypoints"],
                             shot.start_frame, shot.end_frame)
    return data, found


def draw_strip(path, title, frames, points, detected_index):
    """One row of skeleton panels on a plain background, all at the same scale."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    first, last = max(0, detected_index - BEFORE), min(len(frames) - 1, detected_index + AFTER)
    shown = range(first, last + 1)
    xy = points[first:last + 1]
    low, high = np.nanmin(xy, axis=(0, 1)), np.nanmax(xy, axis=(0, 1))
    pad = 0.08 * (high - low).max()
    fig, axes = plt.subplots(1, len(shown), figsize=(1.15 * len(shown), 3.2))
    for ax, index in zip(axes, shown):
        pose = points[index]
        for a, b in EDGES:
            ax.plot(pose[[a, b], 0], pose[[a, b], 1], color="tab:orange" if a % 2 == 0 else "tab:blue", lw=1.8)
        ax.set_xlim(low[0] - pad, high[0] + pad)
        ax.set_ylim(high[1] + pad, low[1] - pad)                 # image y points down
        ax.set_aspect("equal")
        ax.set_xticks([]), ax.set_yticks([])
        detected = index == detected_index
        ax.set_title(f"{frames[index]}" + ("\ndetected" if detected else "\n"), fontsize=8,
                     color="tab:red" if detected else "black", fontweight="bold" if detected else "normal")
        for spine in ax.spines.values():
            spine.set_color("tab:red" if detected else "0.8")
            spine.set_linewidth(2 if detected else 0.8)
    fig.suptitle(title + "   (blue = YOLO left, orange = YOLO right; numbers are video frames)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    if CHECK_CSV.exists() and pd.read_csv(CHECK_CSV).true_release_frame.notna().any():
        raise FileExistsError(f"{CHECK_CSV} already has true_release_frame values; not overwriting them.")
    shots = training_shots()
    rng = np.random.default_rng(SEED)
    chosen = pd.concat([shots[shots.player_id == player].iloc[
        np.sort(rng.choice((shots.player_id == player).sum(), PER_PLAYER, replace=False))]
        for player in ("red", "navy")])
    STRIPS.mkdir(parents=True, exist_ok=True)
    rows = []
    for shot in chosen.itertuples():
        data, found = detected_release(shot)
        if not found.found:
            raise RuntimeError(f"{shot.shot_uid}: no release detected ({found.reason}).")
        frames = data["frame_indices"]
        draw_strip(STRIPS / f"{shot.shot_uid}.png", f"{shot.shot_uid} ({shot.player_id}) - {shot.video_id}",
                   frames, kinematics.image_points(data["keypoints"]), found.frame)
        rows.append({"shot_uid": shot.shot_uid, "video_id": shot.video_id,
                     "detected_release_frame": int(frames[found.frame]), "true_release_frame": ""})
    pd.DataFrame(rows).to_csv(CHECK_CSV, index=False, lineterminator="\n")
    print(f"{len(rows)} strips in {STRIPS.relative_to(ROOT).as_posix()}; fill true_release_frame in "
          f"{CHECK_CSV.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
