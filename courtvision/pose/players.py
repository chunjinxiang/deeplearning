"""Player identity for own footage: a hue-based proposal plus a review sheet for manual labels.

The proposal is only a starting point. data/pose/player_labels.csv holds the confirmed
player_id (red / navy / unsure), which the shot index copies.

Usage: python -m courtvision.pose.players
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from courtvision.pose.extract import OUT, QUALITY_CSV, torso_box
from courtvision.pose.shot_index import ROOT, training_shots

LABELS = ROOT / "data/pose/player_labels.csv"
REVIEW = OUT / "player_review.jpg"
TILE_W, TILE_H, COLUMNS = 250, 180, 8


def propose_players(hues, iterations=20):
    """Two-cluster split of OpenCV hues (0-179) on the colour circle -> "red" / "navy" ("" if NaN)."""
    hues = np.asarray(hues, float)
    valid = np.isfinite(hues)
    angle = np.radians(hues[valid] * 2)
    vectors = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    centres = np.array([[1.0, 0.0], [np.cos(np.radians(240)), np.sin(np.radians(240))]])  # red, navy start
    for _ in range(iterations):
        nearest = np.argmax(vectors @ centres.T, axis=1)
        for k in range(2):
            if (nearest == k).any():
                mean = vectors[nearest == k].mean(axis=0)
                centres[k] = mean / np.linalg.norm(mean)
    nearest = np.argmax(vectors @ centres.T, axis=1)
    red = int(np.argmax(centres[:, 0]))          # the centre nearer hue 0 is red
    out = np.full(len(hues), "", dtype=object)
    out[valid] = np.where(nearest == red, "red", "navy")
    return out


def hue_order(hues):
    """Sort key that keeps red (around 0 and 179) together."""
    return (np.asarray(hues, float) + 30) % 180


def hue_angle_distance(a, b):
    """Distance on the hue circle, in OpenCV hue units (0-90)."""
    difference = np.abs(np.asarray(a, float) - np.asarray(b, float)) % 180
    return np.minimum(difference, 180 - difference)


def circular_mean_hue(hues):
    angle = np.radians(np.asarray(hues, float) * 2)
    return (np.degrees(np.arctan2(np.sin(angle).mean(), np.cos(angle).mean())) / 2) % 180


def assign_players(hues, reference_hues=()):
    """Hue-based player and a confidence for each hue (no manual check).

    The two-cluster split (``propose_players``) runs on ``reference_hues`` (e.g. shots with confirmed
    labels) together with ``hues``, so the clusters are anchored by known shots. Confidence is
    1 - d_near / (d_near + d_far) from the two cluster centres: 0.5 means halfway, 1 means at a centre.
    Returns (labels, confidence, centres {player: hue}); NaN hues get "" and NaN confidence.
    """
    hues = np.asarray(hues, float)
    combined = np.concatenate([np.asarray(reference_hues, float), hues])
    labels = propose_players(combined)
    centres = {player: circular_mean_hue(combined[(labels == player) & np.isfinite(combined)])
               for player in ("red", "navy")}
    mine = labels[len(combined) - len(hues):]
    to_red, to_navy = hue_angle_distance(hues, centres["red"]), hue_angle_distance(hues, centres["navy"])
    near = np.where(mine == "red", to_red, to_navy)
    far = np.where(mine == "red", to_navy, to_red)
    with np.errstate(invalid="ignore", divide="ignore"):
        confidence = np.where(np.isfinite(hues), 1 - near / (near + far), np.nan)
    return mine, confidence, centres


def torso_crop(video, frame_index, keypoints, capture_cache):
    capture = capture_cache.setdefault(video, cv2.VideoCapture(str(ROOT / video)))
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, image = capture.read()
    box = torso_box(keypoints, shrink=0.0)
    if not ok or box is None:
        return None
    x1, y1, x2, y2 = np.clip(box, 0, [image.shape[1], image.shape[0]] * 2)
    return image[y1:y2, x1:x2] if x2 > x1 and y2 > y1 else None


def tile(crop, label):
    canvas = np.full((TILE_H + 22, TILE_W, 3), 24, np.uint8)
    if crop is not None:
        scale = min(TILE_W / crop.shape[1], TILE_H / crop.shape[0])
        small = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))))
        y, x = (TILE_H - small.shape[0]) // 2, (TILE_W - small.shape[1]) // 2
        canvas[y:y + small.shape[0], x:x + small.shape[1]] = small
    cv2.putText(canvas, label, (4, TILE_H + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (235, 235, 235), 1, cv2.LINE_AA)
    return canvas


def make_player_review():
    """Write the torso review sheet and a player_labels.csv with empty player_id."""
    if LABELS.exists() and pd.read_csv(LABELS, dtype=str).player_id.notna().any():
        raise FileExistsError(f"{LABELS} already has player_id values; not overwriting them.")
    quality = pd.read_csv(QUALITY_CSV)
    shots = training_shots(quality=quality).merge(quality[["shot_uid", "torso_h", "peak_frame"]], on="shot_uid")
    shots = shots.iloc[np.argsort(hue_order(shots.torso_h), kind="stable")].reset_index(drop=True)
    shots["proposed_player"] = propose_players(shots.torso_h)
    captures, tiles = {}, []
    for number, shot in enumerate(shots.itertuples(), 1):
        data = np.load(OUT / f"{shot.shot_uid}.npz")
        row = int(np.flatnonzero(data["frame_indices"] == shot.peak_frame)[0])
        crop = torso_crop(shot.video_path, int(shot.peak_frame), data["keypoints"][row], captures)
        tiles.append(tile(crop, f"{number} {shot.shot_uid}"))
    for capture in captures.values():
        capture.release()
    tiles += [np.full_like(tiles[0], 24)] * (-len(tiles) % COLUMNS)
    sheet = np.vstack([np.hstack(tiles[r:r + COLUMNS]) for r in range(0, len(tiles), COLUMNS)])
    cv2.imwrite(str(REVIEW), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    labels = shots[["shot_uid", "proposed_player"]].assign(player_id="", notes="")
    labels.to_csv(LABELS, index=False, lineterminator="\n")
    print(f"{len(shots)} shots; proposal: {labels.proposed_player.value_counts().to_dict()}")
    print(f"Review sheet: {REVIEW.relative_to(ROOT).as_posix()}; labels: {LABELS.relative_to(ROOT).as_posix()}")
    return labels


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    make_player_review()
