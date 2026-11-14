"""Mine unlabelled own shots from the full recordings (pre-training and adaptation only).

1. The pose-only detector (``shot_detect``) scans IMG_3110.MOV and IMG_3111.MOV.
2. Detections whose release falls inside the source time range of a labelled clip (+/- 2 s) are
   dropped, so no labelled shot is counted twice. Ranges come from each clip's selection.json /
   protocol.json; the 330 s clip has no recorded start and is taken as 0-330 s from its name.
3. The remaining shots are extracted with the same settings as labelled shots
   (``extract.extract_shots``): each gets the pseudo window start_frame = detected release,
   end_frame = release + 15, so the 60/15 padding covers release - 2.0 s ... + 1.0 s.
4. player_id comes from torso hue (``players.assign_players``, anchored by the confirmed labels),
   with a confidence; nobody checked these by hand.

Outputs: data/pose/unlabelled_index.csv (committed), outputs/pose/unlabelled/ (keypoints, quality,
review sheet) and outputs/pose/sequences/own_unlabelled_2d.npz. There are no outcomes: these
shots are never used for outcome or make/miss analysis.

Usage: python -m courtvision.pose.unlabelled
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from courtvision.pose import datasets, extract, kinematics, players, release, shot_detect
from courtvision.pose.shot_index import ROOT, SOURCES, load_shot_index

RECORDINGS = {"IMG_3111.MOV": "practice_recording_01", "IMG_3110.MOV": "practice_recording_02"}
SOURCE_RECORDING = {"practice_session_01_camera_a.MOV": "IMG_3111.MOV",
                    "practice_session_02_camera_A.MOV": "IMG_3110.MOV"}
MARGIN_S = 2.0
OUT_DIR = ROOT / "outputs/pose/unlabelled"
KEYPOINTS_DIR = OUT_DIR / "keypoints"
QUALITY_CSV = OUT_DIR / "quality.csv"
INDEX_CSV = ROOT / "data/pose/unlabelled_index.csv"
SEQUENCES = datasets.SEQUENCES / "own_unlabelled_2d.npz"
PSEUDO_END = 15                                  # frames after the detected release used as the "label"


def labelled_ranges(root=ROOT):
    """Source-recording time ranges (seconds) covered by the labelled clips."""
    rows = [{"video": "IMG_3111.MOV", "start_s": 0.0, "end_s": 330.0, "clip": "independent_test",
             "note": "first_330s clip: no recorded start, taken from the clip name"}]
    for source in SOURCES:
        folder = Path(source["versions"][0]).parent
        record = {}
        for name in ("selection.json", "protocol.json"):
            path = root / folder / name
            if path.is_file():
                record = {**json.loads(path.read_text(encoding="utf-8")), **record}
        if "requested_start_seconds" in record:
            rows.append({"video": SOURCE_RECORDING[record["source_video"]], "start_s": float(record["requested_start_seconds"]),
                         "end_s": float(record["requested_end_seconds"]), "clip": source["name"], "note": ""})
    return pd.DataFrame(rows)


def outside_labelled(times, video, ranges, margin=MARGIN_S):
    """True for release times (s) not within ``margin`` of a labelled clip's range in this recording."""
    mine = ranges[ranges.video == video]
    times = np.asarray(times, float)
    inside = np.zeros(len(times), bool)
    for clip in mine.itertuples():
        inside |= (times >= clip.start_s - margin) & (times <= clip.end_s + margin)
    return ~inside


def detect(device="cuda:0"):
    """Detected shots outside the labelled ranges, as a shot-index-like DataFrame."""
    ranges = labelled_ranges()
    found = []
    for video, recording in RECORDINGS.items():
        path = ROOT / "videos" / video
        frames, times, detections, fps = shot_detect.scan_video(path, device=device,
                                                                log=lambda m: extract.log(m, OUT_DIR))
        n_frames = int(cv2.VideoCapture(str(path)).get(cv2.CAP_PROP_FRAME_COUNT))
        shots = shot_detect.find_shots(frames, times, detections, fps, n_frames)
        keep = outside_labelled(shots.release_time, video, ranges)
        extract.log(f"{video}: {len(shots)} detections, {int((~keep).sum())} inside labelled clips, "
                    f"{int(keep.sum())} kept", OUT_DIR)
        shots = shots[keep]
        found.append(pd.DataFrame({
            "shot_uid": [f"unlabelled_{Path(video).stem}_{f:06d}" for f in shots.release_frame],
            "recording_id": recording, "video_id": video, "video_path": f"videos/{video}", "fps": round(fps, 4),
            "detected_release_frame": shots.release_frame.to_numpy(),
            "start_frame": shots.release_frame.to_numpy(), "end_frame": shots.release_frame.to_numpy() + PSEUDO_END,
            "window_start": shots.window_start.to_numpy(), "window_end": shots.window_end.to_numpy()}))
    return pd.concat(found, ignore_index=True)


def refine_release(shot):
    """Full-rate ball-free release from the extracted keypoints (same rule as labelled shots)."""
    data = np.load(KEYPOINTS_DIR / f"{shot.shot_uid}.npz")
    found = release.own_shot_release(data["frame_indices"], data["times"], data["keypoints"],
                                     shot.start_frame, shot.end_frame)
    return int(data["frame_indices"][found.frame]) if found.found else None


def review_sheet(index, n=40, seed=0, columns=8):
    """Torso crop (no face) and skeleton at release on a plain background, for random mined shots."""
    usable = index[(index.status == "ok") & index.release_frame.notna()]
    chosen = usable.sample(n=min(n, len(usable)), random_state=seed)
    captures, tiles = {}, []
    for shot in chosen.sort_values(["video_id", "release_frame"]).itertuples():
        frame = int(shot.release_frame)
        data = np.load(KEYPOINTS_DIR / f"{shot.shot_uid}.npz")
        pose = data["keypoints"][int(np.flatnonzero(data["frame_indices"] == frame)[0])]
        tile = np.full((202, 250, 3), 24, np.uint8)
        crop = players.torso_crop(shot.video_path, frame, pose, captures)
        if crop is not None:                                  # torso on the left half
            scale = min(120 / crop.shape[1], 175 / crop.shape[0])
            small = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))))
            tile[3:3 + small.shape[0], 3:3 + small.shape[1]] = small
        tile[3:178, 127:247] = 245                            # skeleton on a plain right half
        points = kinematics.image_points(pose[None])[0]
        if np.isfinite(points).any():
            low, high = np.nanmin(points, axis=0), np.nanmax(points, axis=0)
            scale = 160 / np.max(high - low)
            xy = (points - low) * scale + [127 + (120 - (high - low)[0] * scale) / 2, 10]
            for a, b in extract.EDGES:
                if np.isfinite(xy[[a, b]]).all():
                    cv2.line(tile, tuple(xy[a].astype(int)), tuple(xy[b].astype(int)),
                             (40, 140, 255) if a % 2 == 0 else (235, 200, 40), 2, cv2.LINE_AA)
        label = f"{shot.player_id} {shot.hue_confidence:.2f} {Path(shot.video_id).stem} f{frame}"
        cv2.putText(tile, label, (4, 195), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (235, 235, 235), 1, cv2.LINE_AA)
        tiles.append(tile)
    for capture in captures.values():
        capture.release()
    tiles += [np.full_like(tiles[0], 24)] * (-len(tiles) % columns)
    sheet = np.vstack([np.hstack(tiles[r:r + columns]) for r in range(0, len(tiles), columns)])
    path = OUT_DIR / "review_sheet.jpg"
    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return path


def main(device="cuda:0"):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    index = detect(device)
    quality = extract.extract_shots(index, KEYPOINTS_DIR, QUALITY_CSV, device=device)
    index = index.merge(quality[["shot_uid", "status", "reason", "torso_h"]], on="shot_uid", how="left")
    index["release_frame"] = [refine_release(shot) for shot in index.itertuples()]
    labelled_hues = pd.read_csv(extract.QUALITY_CSV).merge(load_shot_index()[["shot_uid", "player_id"]])
    labelled_hues = labelled_hues[labelled_hues.player_id.isin(["red", "navy"])]
    index["player_id"], index["hue_confidence"], centres = players.assign_players(index.torso_h, labelled_hues.torso_h)
    check, _, _ = players.assign_players(labelled_hues.torso_h, index.torso_h)
    extract.log(f"hue centres {centres}; confirmed labels reproduced: {(check == labelled_hues.player_id).mean():.3f}",
                OUT_DIR)
    index["label_status"], index["source"] = "unlabelled", "own"
    columns = ["shot_uid", "recording_id", "video_id", "source", "label_status", "detected_release_frame",
               "release_frame", "window_start", "window_end", "start_frame", "end_frame", "fps", "player_id",
               "hue_confidence", "torso_h", "status", "reason"]
    index = index[columns].sort_values(["video_id", "detected_release_frame"])
    index.round({"hue_confidence": 3, "torso_h": 1}).to_csv(INDEX_CSV, index=False, lineterminator="\n")

    build_sequences(index)
    review_sheet(index.assign(video_path="videos/" + index.video_id))
    print(pd.crosstab([index.recording_id, index.player_id], index.status, margins=True))


def build_sequences(index):
    """Windows of the usable mined shots. The shooting hand comes from the shot's hue-based player, which is unconfirmed."""
    sequences, rows, rejected = [], [], []
    for shot in index[index.status == "ok"].itertuples():
        sequence, info = datasets.own_sequence(shot, keypoints_dir=KEYPOINTS_DIR)
        if sequence is None:
            rejected.append((shot.shot_uid, info))
            continue
        sequences.append(sequence)
        rows.append({"shot_uid": shot.shot_uid, "recording_id": shot.recording_id, "player_id": shot.player_id,
                     "hue_confidence": shot.hue_confidence, "video_id": shot.video_id, **info})
    datasets.save(SEQUENCES, np.array(sequences), pd.DataFrame(rows))
    extract.log(f"sequences: {len(sequences)} kept, {len(rejected)} rejected {rejected}", OUT_DIR)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--sequences-only", action="store_true", help="rebuild the windows from the saved index")
    arguments = parser.parse_args()
    build_sequences(pd.read_csv(INDEX_CSV)) if arguments.sequences_only else main(arguments.device)
