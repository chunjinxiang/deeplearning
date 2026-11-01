"""Shot detection from pose alone (no ball, no hoop).

1. ``scan_video``: YOLO11-pose on every 2nd frame (15 fps for 30 fps video), read sequentially so
   frame numbers match the shot index. Per-frame people are cached in 1-minute chunks under
   outputs/pose/detect_cache/<video>/ so a long scan can be resumed.
2. ``find_shots``: people are tracked by box IoU (``extract.track_people``). For each track and arm,
   a raise event is a run of frames with the wrist above its shoulder that began within 1.5 s of
   the wrist being below the shoulder. The candidate release in each event is found with the
   ball-free rule (``release.ballfree_release``). Candidates from any track closer than 1.5 s are
   merged, keeping the one whose wrist rose highest; each shot gets the window release - 2.0 s ...
   release + 1.0 s and the shooter's track.
3. ``match`` / ``validate``: a detection matches a labelled shot if its release lies in
   [start_frame - 15, end_frame + 15]; one-to-one matching gives recall and precision on the six
   labelled clips.

Usage: python -m courtvision.pose.shot_detect validate
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from courtvision.pose import extract, kinematics, release
from courtvision.pose.shot_index import ROOT, load_shot_index

CACHE = ROOT / "outputs/pose/detect_cache"
REVIEW = ROOT / "outputs/pose/shot_detect"
VALIDATION_CSV = ROOT / "data/pose/shot_detect_validation.csv"
STRIDE, CHUNK = 2, 1800
RISE_FROM_BELOW_S = 1.5      # the wrist must have been below the shoulder this recently
MERGE_S = 1.5                # candidates closer than this are one shot
WINDOW_S = (2.0, 1.0)        # seconds before / after the release
MIN_RISE = 0.12              # box heights the wrist must rise above the shoulder. Chosen on the six
                             # labelled clips (0.05 -> 0.12: false positives 70 -> 27, recall unchanged),
                             # just below the weakest labelled shot's extraction score (0.133)
MIN_TRACK_FRAMES = 8         # processed frames a track needs to be considered
MATCH_MARGIN = 15            # frames around a labelled window that still count as a match


# ---------------------------------------------------------------- scanning

def scan_video(video, model_name=extract.DEFAULT_MODEL, stride=STRIDE, device="cuda:0", cache_root=CACHE,
               log=print):
    """(frames, times, detections, fps) for a whole video; detections[i] = (boxes [N, 4], keypoints [N, 17, 3])."""
    video = Path(video)
    cache = cache_root / video.stem
    cache.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video))
    n_frames, fps = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), capture.get(cv2.CAP_PROP_FPS)
    starts = list(range(0, n_frames, CHUNK))
    done = {start for start in starts if (cache / f"{start:07d}.npz").exists()}
    model, frame, started = None, 0, time.perf_counter()
    for number, start in enumerate(starts):
        end = min(start + CHUNK, n_frames)
        if start in done:
            if not set(starts[number + 1:]) - done:
                break                                    # everything later is cached too
            while frame < end and capture.grab():        # keep the sequential frame count
                frame += 1
            continue
        model = model or extract.load_model(model_name)
        processed, people_frame, boxes, keypoints, batch = [], [], [], [], []

        def flush():
            for (index, _), (b, k) in zip(batch, extract.detect(model, [image for _, image in batch], device)):
                processed.append(index)
                people_frame.extend([index] * len(b))
                boxes.extend(b)
                keypoints.extend(k)
            batch.clear()

        while frame < end:
            if frame % stride:
                ok = capture.grab()
            else:
                ok, image = capture.read()
                if ok:
                    batch.append((frame, image))
                    if len(batch) == extract.BATCH:
                        flush()
            if not ok:
                break
            frame += 1
        flush()
        np.savez_compressed(cache / f"{start:07d}.npz", processed=np.array(processed, int),
                            people_frame=np.array(people_frame, int), boxes=np.array(boxes, float).reshape(-1, 4),
                            keypoints=np.array(keypoints, float).reshape(-1, 17, 3), fps=fps)
        elapsed = time.perf_counter() - started
        log(f"{video.name}: frames {start}-{end - 1} scanned ({number + 1}/{len(starts)} chunks, {elapsed:.0f} s)")
        if frame < end:
            break                                        # video ended early
    capture.release()
    return load_scan(cache, fps)


def load_scan(cache, fps=None):
    """(frames, times, detections, fps) from a scan cache; fps is read from the cache if not given."""
    frames, detections = [], []
    for path in sorted(Path(cache).glob("*.npz")):
        data = np.load(path)
        fps = fps or float(data["fps"])
        for index in data["processed"]:
            mine = data["people_frame"] == index
            frames.append(int(index))
            detections.append((data["boxes"][mine], data["keypoints"][mine]))
    frames = np.array(frames, int)
    return frames, frames / fps, detections, fps


# ---------------------------------------------------------------- finding shots

def raise_events(rise, times, from_below_s=None, min_rise=None):
    """(first, last) index runs where rise > 0, preceded by rise < 0 within ``from_below_s`` seconds."""
    from_below_s = RISE_FROM_BELOW_S if from_below_s is None else from_below_s
    min_rise = MIN_RISE if min_rise is None else min_rise
    raised = np.nan_to_num(rise, nan=-np.inf) > 0
    events, i = [], 0
    while i < len(rise):
        if not raised[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(rise) and raised[j + 1]:
            j += 1
        before = (times >= times[i] - from_below_s) & (times < times[i])
        if (rise[before] < 0).any() and np.nanmax(rise[i:j + 1]) >= min_rise:
            events.append((i, j))
        i = j + 1
    return events


def track_candidates(track, track_id):
    """Release candidates for one track: one per raise event and arm."""
    frames, boxes, keypoints = track["frames"], track["boxes"], track["keypoints"]
    times = track["times"]
    rise = extract.wrist_rise(keypoints, boxes)                # [K, 2] box heights, NaN if unseen
    points = kinematics.image_points(keypoints)
    found = []
    for side_index, side in enumerate(kinematics.SIDES):
        for first, last in raise_events(rise[:, side_index], times):
            peak = first + int(np.nanargmax(rise[first:last + 1, side_index]))
            candidate = release.ballfree_release(points, times, side=side, up=kinematics.UP_IMAGE,
                                                 search=(max(0, first - 1), peak))
            if candidate.found:
                found.append({"release_frame": int(frames[candidate.frame]), "release_time": float(times[candidate.frame]),
                              "track": track_id, "side": side, "peak_rise": float(rise[peak, side_index]),
                              "box": boxes[candidate.frame].tolist()})
    return found


def merge(candidates, merge_s=MERGE_S):
    """Group candidates whose releases are within ``merge_s`` of the previous one; keep the highest rise."""
    shots, group = [], []
    for candidate in sorted(candidates, key=lambda c: c["release_time"]):
        if group and candidate["release_time"] - group[-1]["release_time"] >= merge_s:
            shots.append(max(group, key=lambda c: c["peak_rise"]))
            group = []
        group.append(candidate)
    if group:
        shots.append(max(group, key=lambda c: c["peak_rise"]))
    return shots


def find_shots(frames, times, detections, fps, n_frames=None):
    """DataFrame of detected shots with release frame, window and shooter track."""
    tracks = extract.track_people(frames, detections)
    candidates = []
    for track_id, track in enumerate(tracks):
        if len(track["frames"]) < MIN_TRACK_FRAMES:
            continue
        track["times"] = track["frames"] / fps
        candidates += track_candidates(track, track_id)
    shots = pd.DataFrame(merge(candidates), columns=["release_frame", "release_time", "track", "side",
                                                     "peak_rise", "box"])
    last = n_frames - 1 if n_frames else np.inf
    shots["window_start"] = (shots.release_frame - round(WINDOW_S[0] * fps)).clip(lower=0).astype(int)
    shots["window_end"] = (shots.release_frame + round(WINDOW_S[1] * fps)).clip(upper=last).astype(int)
    return shots


# ---------------------------------------------------------------- validation

def match(releases, labelled, margin=MATCH_MARGIN):
    """One-to-one matching. labelled: DataFrame with start_frame, end_frame.

    Returns (matched label index per detection or -1, matched detection index per label or -1).
    Each labelled shot takes the closest unused detection (to its start) inside its widened window.
    """
    releases = np.asarray(releases, int)
    detection_to_label = np.full(len(releases), -1)
    label_to_detection = np.full(len(labelled), -1)
    for i, shot in enumerate(labelled.itertuples()):
        inside = np.flatnonzero((releases >= shot.start_frame - margin) & (releases <= shot.end_frame + margin)
                                & (detection_to_label < 0))
        if len(inside):
            best = inside[np.argmin(np.abs(releases[inside] - shot.start_frame))]
            detection_to_label[best], label_to_detection[i] = i, best
    return detection_to_label, label_to_detection


def false_positive_sheet(video, shots, path, columns=6):
    """Crops around each unmatched detection at its release (seeking is fine for a visual check)."""
    capture = cv2.VideoCapture(str(video))
    tiles = []
    for shot in shots.itertuples():
        capture.set(cv2.CAP_PROP_POS_FRAMES, shot.release_frame)
        ok, image = capture.read()
        if not ok:
            continue
        x1, y1, x2, y2 = shot.box
        h = y2 - y1
        crop = image[int(max(0, y1 - 0.8 * h)):int(y2), int(max(0, x1 - 0.6 * h)):int(x2 + 0.6 * h)]
        tile = np.full((360, 300, 3), 24, np.uint8)
        scale = min(300 / crop.shape[1], 330 / crop.shape[0])
        small = cv2.resize(crop, (int(crop.shape[1] * scale), int(crop.shape[0] * scale)))
        tile[30:30 + small.shape[0], :small.shape[1]] = small
        cv2.putText(tile, f"{Path(video).stem[-12:]} f{shot.release_frame}", (4, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (235, 235, 235), 1, cv2.LINE_AA)
        tiles.append(tile)
    capture.release()
    if not tiles:
        return None
    tiles += [np.full_like(tiles[0], 24)] * (-len(tiles) % columns)
    sheet = np.vstack([np.hstack(tiles[r:r + columns]) for r in range(0, len(tiles), columns)])
    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return path


def validate(device="cuda:0"):
    """Detector recall and precision on every labelled own clip."""
    index = load_shot_index()
    own = index[index.source == "own"]
    REVIEW.mkdir(parents=True, exist_ok=True)
    rows, all_detections = [], []
    for video_id, labelled in own.groupby("video_id"):
        labelled = labelled.sort_values("start_frame").reset_index(drop=True)
        video = ROOT / labelled.video_path.iloc[0]
        frames, times, detections, fps = scan_video(video, device=device)
        n_frames = int(cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FRAME_COUNT))
        shots = find_shots(frames, times, detections, fps, n_frames)
        to_label, to_detection = match(shots.release_frame, labelled)
        shots["video_id"] = video_id
        shots["matched_shot_uid"] = [labelled.shot_uid[i] if i >= 0 else "" for i in to_label]
        all_detections.append(shots)
        rows.append({"video_id": video_id, "labelled": len(labelled), "detected": len(shots),
                     "matched": int((to_label >= 0).sum()), "recall": float((to_detection >= 0).mean()),
                     "precision": float((to_label >= 0).mean()) if len(shots) else np.nan,
                     "missed": " ".join(labelled.shot_uid[to_detection < 0])})
        false_positive_sheet(video, shots[to_label < 0], REVIEW / f"false_positives_{Path(video_id).stem}.jpg")
    table = pd.DataFrame(rows)
    total = {"video_id": "all", "labelled": table.labelled.sum(), "detected": table.detected.sum(),
             "matched": table.matched.sum(), "missed": ""}
    total["recall"], total["precision"] = total["matched"] / total["labelled"], total["matched"] / total["detected"]
    table = pd.concat([table, pd.DataFrame([total])], ignore_index=True)
    table.to_csv(VALIDATION_CSV, index=False, lineterminator="\n")
    pd.concat(all_detections).to_csv(REVIEW / "validation_detections.csv", index=False, lineterminator="\n")
    print(table.drop(columns="missed").round(3).to_string(index=False))
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["validate"])
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    validate(args.device)


if __name__ == "__main__":
    main()
