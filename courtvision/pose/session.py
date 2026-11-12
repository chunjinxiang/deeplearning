"""Intake of the 6 Nov recording session: registers the videos and prepares them for labelling and later evaluation. It
computes no form score, identity result or model comparison: this footage is locked test data, and this module imports no
scorer (a test checks).

Committed files use recording IDs and shooter IDs. Filenames holding people's names stay in a git-ignored local file,
data/raw/session_20261106/local_ids.json. The videos are only read.

1. ``register``: the manifest of one phone's videos.
2. ``candidates``: yolo11m-pose at 1280 px on every 2nd frame (``shot_detect.scan_video``), people tracked, and the ball-free
   release rule on each track. Unlike ``shot_detect.find_shots``, candidates are merged per track, so two people releasing at
   the same moment stay two rows; a person whose track broke is joined only when the boxes overlap. Also lists the stretches
   where several people raise their arms, so that missed shots can be added by hand.
3. ``sheet``: a strip per candidate (load, release, follow-through) in an HTML sheet in outputs/. Faces show, as the owner
   has to see who is shooting, so the sheet stays local.
4. ``poses``: every frame of every candidate window, for Accurate and for the distilled Lite. All people are saved, as the
   shooter isn't labelled yet.
5. ``ball``: a labelling aid, not a result. A stock COCO detector looks for the ball around each candidate's release, and the
   review table is sorted so that likely attempts come first. Nothing is deleted: candidates of one person within 1.5 s stay as
   rows, marked ``merged_into``.
6. ``phone-b``: everything for phone B in one command: register, sync from the audio, matched frames, shot times, poses, and the
   shooter on phone B. ``--sync-only`` stops after the sync. A file with no phone A partner is registered and left out.

Shot IDs are <recording>-<release frame>-<n>, with n by box position. A re-run keeps existing rows and the owner's columns and
only adds new rows, so the IDs are stable.

Usage: python -m courtvision.pose.session register [--phone A] | candidates | sheet | poses [--models accurate lite] | ball | phone-b [--sync-only]
"""
import argparse
import html
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd
from scipy import signal

from courtvision.pose import distill, extract, shot_detect
from courtvision.pose.shot_index import ROOT, digest

SESSION = "session_20261106"
VIDEOS = ROOT / "videos" / SESSION
LOCAL_IDS = ROOT / "data/raw" / SESSION / "local_ids.json"
MANIFEST = ROOT / "data/pose" / f"{SESSION}_manifest.csv"
REVIEW_CSV = ROOT / "data/pose" / f"{SESSION}_review.csv"
RAISED_CSV = ROOT / "data/pose" / f"{SESSION}_raised_arms.csv"
POSES_CSV = ROOT / "data/pose" / f"{SESSION}_poses.csv"
SYNC_CSV = ROOT / "data/pose" / f"{SESSION}_sync.csv"
PHONE_B_CHECK_CSV = ROOT / "data/pose" / f"{SESSION}_phone_b_check.csv"
OUT = ROOT / "outputs/pose" / SESSION
SCAN = OUT / "scan"
SHEET = OUT / "review"
POSES = OUT / "poses"
SYNC_FRAMES = OUT / "sync"
BALLS = OUT / "balls"
MANIFEST_COLUMNS = ["file", "phone", "recording", "duration_s", "resolution", "fps", "frames", "sha256", "recorded_utc", "note"]
SHOT_COLUMNS = ["shot_id", "recording", "phone", "release_frame", "release_s", "window_start", "window_end", "track", "side", "peak_rise",
                "x1", "y1", "x2", "y2"]
OWNER_COLUMNS = ["real shot (Y/N)", "shooter", "made/missed", "spot (rough)", "notes"]
JOIN_IOU = 0.3                 # boxes at least this close, within shot_detect.MERGE_S, are one person whose track broke
STRIP_TIMES = {"load": -0.6, "release": 0.0, "follow-through": 0.3}       # seconds from release, inside the scoring window
TILE_HEIGHT = 240
# People rarely hold an arm up together for long (longest run on 4ppl_part1: 0.73 s at the shot rule's rise), so a stretch can be
# brief, and its rise is below the shot rule's: the point is to catch what that rule missed.
RAISED_PEOPLE, RAISED_RISE, RAISED_MIN_S, RAISED_BRIDGE_S = 2, 0.05, 0.3, 1.0
POSE_MODELS = {"accurate": (extract.DEFAULT_MODEL, extract.IMGSZ), "lite": ("distill-own-trackid-960", 960)}
BALL_MODEL, BALL_CLASS, BALL_CONF, BALL_IMGSZ = "yolo11x", 32, 0.10, 1280     # COCO "sports ball"
BALL_SPAN_S = (-0.5, 1.0)      # frames looked at, from release
NEAR_S = (-0.4, 0.2)           # the ball must be within reach of a hand in this span around release ...
RISE_S = 1.0                   # ... and above the head, away from the hands, within this long after release
REACH = 0.5                    # box heights from a wrist
LIKENESS_S = 0.2               # shot-likeness uses the best frame this close to release
FULL_WRIST_RISE = 0.3          # wrist this many box heights above the nose counts as fully raised
MIN_JOINT_CONF = 0.3
BALL_COLUMNS = ["ball_near", "ball_rises", "ball_conf", "ball_attempt", "shot_likeness", "merged_into", "review_order"]
ARMS = {"left": (5, 7, 9), "right": (6, 8, 10)}      # COCO shoulder, elbow, wrist
CHECK_SEED, CHECK_COUNT = 0, 10
ARM_WINDOW_S, ARM_BEFORE_S = 0.5, 0.6     # the shooting arm must peak this close to the matched release, compared with before ...
ARM_GAIN = 0.15                           # ... rising at least this many box heights, and ending shot_detect.MIN_RISE above the shoulder
COLOUR_BINS, COLOUR_LIMIT, COLOUR_MARGIN = (12, 4), 0.6, 0.1   # as the app's torso colour; the best must be within the limit and clear of the next
MATCHED = ("confident", "colour")
SYNC_SEARCH_S = 15.0                      # the clap lag is searched this close to what the phones' clocks say
PHONE_B_COUNT = 20
NO_PARTNER = "No phone A partner: overlaps no phone A recording by audio or clock. Not in the session test."
AUDIO_RATE, ENVELOPE_RATE, FINE_RATE = 16000, 500, 4000    # samples per second
HEAD_S, CHECK_EVERY_S, CHECK_S, CHECK_SEARCH_S = 60, 120, 20, 2.0
MIN_STRENGTH = 1.5             # correlation peak over the next peak, outside +/- 0.2 s
SYNC_FRAME_COUNT = 6


def log(message):
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


# ---------------------------------------------------------------- recording IDs

def recording_ids(stems_by_start):
    """{recording ID: real file stem}. Individual recordings have people's names in the file name, so they are numbered
    in order of start time; the others keep their stem. ``stems_by_start``: real stems, earliest first."""
    ids, individual = {}, 0
    for stem in stems_by_start:
        if stem.startswith("individual"):
            individual += 1
            ids[f"individual_{individual}"] = stem
        else:
            ids[stem] = stem
    return ids


def names_in(stems):
    """{name: shooter ID} for the names in individual recordings' file names, as a first guess for the owner to correct."""
    names = [name for stem in stems if stem.startswith("individual") for name in stem.split("_")[1:]]
    return {name: f"p{number}" for number, name in enumerate(dict.fromkeys(names), 1)}


def load_ids():
    if not LOCAL_IDS.is_file():
        raise FileNotFoundError(f"{LOCAL_IDS.relative_to(ROOT)} is missing. It maps recording IDs to file names and is not in git.")
    return json.loads(LOCAL_IDS.read_text(encoding="utf-8"))


def video_of(recording, phone="A"):
    """The real video file of a recording on one phone, or None if it isn't there."""
    found = sorted((VIDEOS / phone).glob(f"{load_ids()['recordings'][recording]}.*")) if (VIDEOS / phone).is_dir() else []
    return found[0] if found else None


# ---------------------------------------------------------------- registering videos

def probe(path):
    """Duration, resolution, frame rate, frames and start time of a video. Location metadata is not read out."""
    capture = cv2.VideoCapture(str(path))
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps, frames = capture.get(cv2.CAP_PROP_FPS), int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    text = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-i", str(path)], capture_output=True, text=True, errors="replace").stderr
    hours, minutes, seconds = re.search(r"Duration: (\d+):(\d+):([\d.]+)", text).groups()
    recorded = re.search(r"creation_time\s*:\s*(\S+)", text)
    return {"duration_s": round(int(hours) * 3600 + int(minutes) * 60 + float(seconds), 2), "resolution": f"{width}x{height}",
            "fps": round(fps, 3), "frames": frames, "recorded_utc": recorded.group(1) if recorded else None}


def write_table(table, path, columns=None):
    (table if columns is None else table[columns]).to_csv(path, index=False, lineterminator="\n")


def manifest_row(path, recording, phone):
    return {"file": f"{phone}/{recording}{path.suffix}", "phone": phone, "recording": recording, **probe(path), "sha256": digest(path)}


def upsert_manifest(rows):
    """Add or replace rows by phone and recording, and keep the file in order of start time."""
    table = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    if MANIFEST.is_file():
        old = pd.read_csv(MANIFEST).reindex(columns=MANIFEST_COLUMNS)
        keep = ~old.set_index(["phone", "recording"]).index.isin(table.set_index(["phone", "recording"]).index)
        table = pd.concat([old[keep], table], ignore_index=True)
    write_table(table.sort_values(["recorded_utc", "phone"]), MANIFEST, MANIFEST_COLUMNS)


def register(phone="A"):
    """Register a phone's videos. The first run writes the local ID file, which is never overwritten."""
    paths = sorted(path for path in (VIDEOS / phone).iterdir() if path.is_file())
    if not paths:
        raise FileNotFoundError(f"no videos in {(VIDEOS / phone).relative_to(ROOT)}")
    if not LOCAL_IDS.is_file():
        stems = [path.stem for path in sorted(paths, key=lambda p: probe(p)["recorded_utc"])]
        LOCAL_IDS.parent.mkdir(parents=True, exist_ok=True)
        LOCAL_IDS.write_text(json.dumps({"note": "Not in git. Shooter IDs are a first guess from file names: correct them when labelling.",
                                         "recordings": recording_ids(stems), "shooters": names_in(stems), "shooting_hand": {}}, indent=1) + "\n", encoding="utf-8")
    real = {stem: recording for recording, stem in load_ids()["recordings"].items()}
    rows = [manifest_row(path, real[path.stem], phone) for path in paths]
    upsert_manifest(rows)
    for row in rows:
        log(f"{row['file']}: {row['duration_s']} s, {row['resolution']}, {row['fps']} fps, {row['frames']} frames")
    return rows


def phone_a():
    """Phone A's rows of the manifest, in order of start time."""
    table = pd.read_csv(MANIFEST)
    return table[table.phone == "A"].sort_values("recorded_utc").reset_index(drop=True)


# ---------------------------------------------------------------- candidate shots

def join_tracks(shots, within=shot_detect.MERGE_S, iou=JOIN_IOU):
    """Candidates of different tracks that are one person whose track broke: close in time, with overlapping boxes.
    The highest rise stays. People at the same moment in different places stay separate."""
    kept = []
    for shot in sorted(shots, key=lambda c: -c["peak_rise"]):
        twin = any(abs(shot["release_time"] - other["release_time"]) < within
                   and extract.box_iou(np.array([shot["box"]]), np.array([other["box"]]))[0, 0] >= iou for other in kept)
        if not twin:
            kept.append(shot)
    return sorted(kept, key=lambda c: c["release_time"])


def gap_frames(fps):
    """The tracking gap in frames at this frame rate: ``extract.MAX_GAP`` holds at 30 fps. Session videos stay at 5."""
    return round(extract.MAX_GAP * fps / 30)


def track_shots(frames, detections, fps):
    """Candidate shots with a track per person: the existing release rule on each track, merged within the track."""
    shots = []
    for track_id, track in enumerate(extract.track_people(frames, detections, max_gap=gap_frames(fps))):
        if len(track["frames"]) < shot_detect.MIN_TRACK_FRAMES:
            continue
        track["times"] = track["frames"] / fps
        shots += shot_detect.merge(shot_detect.track_candidates(track, track_id))
    return join_tracks(shots)


def shot_rows(shots, recording, fps, n_frames, phone="A"):
    """Table rows with stable IDs: n counts boxes from the left among shots with the same release frame."""
    rows, order = [], sorted(shots, key=lambda c: (c["release_frame"], c["box"][0]))
    for shot in order:
        n = sum(row["release_frame"] == shot["release_frame"] for row in rows)
        x1, y1, x2, y2 = (round(float(value), 1) for value in shot["box"])
        rows.append({"shot_id": f"{recording}-{shot['release_frame']:06d}-{n}", "recording": recording, "phone": phone,
                     "release_frame": shot["release_frame"], "release_s": round(shot["release_time"], 3),
                     "window_start": max(0, shot["release_frame"] - round(shot_detect.WINDOW_S[0] * fps)),
                     "window_end": min(n_frames - 1, shot["release_frame"] + round(shot_detect.WINDOW_S[1] * fps)),
                     "track": shot["track"], "side": shot["side"], "peak_rise": round(shot["peak_rise"], 3), "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return rows


def merge_review(old, new):
    """Keep every existing row and all the owner's columns; only add rows with new IDs."""
    new = new.assign(**{column: None for column in OWNER_COLUMNS})
    if old is None:
        return new
    added = new[~new.shot_id.isin(old.shot_id)]
    return pd.concat([old, added.reindex(columns=old.columns)], ignore_index=True) if len(added) else old


def load_review():
    return pd.read_csv(REVIEW_CSV, dtype={column: "string" for column in OWNER_COLUMNS})


def raised_stretches(frames, detections, fps, people=RAISED_PEOPLE, min_rise=RAISED_RISE, min_s=RAISED_MIN_S, bridge_s=RAISED_BRIDGE_S):
    """Moments when at least ``people`` have a wrist above the shoulder by ``min_rise`` box heights, joined across gaps up to
    ``bridge_s`` and kept if at least ``min_s`` long: (start frame, end frame, most people at once)."""
    counts = np.zeros(len(frames), int)
    for index, (boxes, keypoints) in enumerate(detections):
        if len(boxes):
            rise = np.nan_to_num(extract.wrist_rise(keypoints, boxes), nan=-np.inf)
            counts[index] = int((rise.max(axis=1) >= min_rise).sum())
    runs, start, last = [], None, None
    for index in np.flatnonzero(counts >= people):
        if start is not None and (frames[index] - frames[last]) / fps > bridge_s:
            runs.append((start, last))
            start = None
        start = index if start is None else start
        last = index
    if start is not None:
        runs.append((start, last))
    return [(int(frames[a]), int(frames[b]), int(counts[a:b + 1].max())) for a, b in runs if (frames[b] - frames[a]) / fps >= min_s]


def candidates():
    """Scan every phone A video, then write the review table and the raised-arm list. A scan is resumed from its cache."""
    rows, raised = [], []
    for video in phone_a().itertuples():
        started = time.perf_counter()
        frames, _, detections, fps = shot_detect.scan_video(video_of(video.recording), cache_root=SCAN, log=lambda m: log(m.split(": ", 1)[-1]))
        found = shot_rows(track_shots(frames, detections, fps), video.recording, fps, video.frames)
        stretches = raised_stretches(frames, detections, fps)
        releases = np.array([row["release_frame"] for row in found], int)
        raised += [{"recording": video.recording, "start_s": round(a / fps, 2), "end_s": round(b / fps, 2), "peak_people": peak,
                    "candidates_inside": int(((releases >= a) & (releases <= b)).sum())} for a, b, peak in stretches]
        rows += found
        log(f"{video.recording}: {len(found)} candidates, {len(stretches)} raised-arm stretches, {time.perf_counter() - started:.0f} s")
    review = merge_review(load_review() if REVIEW_CSV.is_file() else None, pd.DataFrame(rows, columns=SHOT_COLUMNS))
    write_table(review, REVIEW_CSV)
    write_table(pd.DataFrame(raised, columns=["recording", "start_s", "end_s", "peak_people", "candidates_inside"]), RAISED_CSV)
    log(f"{len(review)} rows in {REVIEW_CSV.relative_to(ROOT)}")


# ---------------------------------------------------------------- review sheet

def crop_area(box, shape):
    """The shooter with room for raised arms and a little context, in frame pixels."""
    x1, y1, x2, y2 = box
    height = y2 - y1
    return max(0, int(x1 - height)), max(0, int(y1 - 0.7 * height)), min(shape[1], int(x2 + height)), min(shape[0], int(y2 + 0.25 * height))


def tile(image, box, label, draw_box):
    left, top, right, bottom = crop_area(box, image.shape)
    crop = image[top:bottom, left:right].copy()
    if draw_box:
        cv2.rectangle(crop, (int(box[0] - left), int(box[1] - top)), (int(box[2] - left), int(box[3] - top)), (40, 220, 250), 2)
    scale = TILE_HEIGHT / max(crop.shape[0], 1)
    crop = cv2.resize(crop, (max(1, round(crop.shape[1] * scale)), TILE_HEIGHT), interpolation=cv2.INTER_AREA)
    cv2.putText(crop, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(crop, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
    return crop


def strip_frames(table, fps, n_frames):
    """{frame: [(shot_id, slot), ...]} for the strips of one recording."""
    wanted = {}
    for shot in table.itertuples():
        for slot, seconds in STRIP_TIMES.items():
            frame = int(np.clip(shot.release_frame + round(seconds * fps), 0, n_frames - 1))
            wanted.setdefault(frame, []).append((shot.shot_id, slot))
    return wanted


def write_strips(table, video, fps, n_frames, folder=None):
    """Read the video once, in order, and save a strip per shot. Strips that exist are kept."""
    folder = folder or SHEET / "strips"
    folder.mkdir(parents=True, exist_ok=True)
    todo = table[[not (folder / f"{shot_id}.jpg").exists() for shot_id in table.shot_id]]
    if not len(todo):
        return
    wanted, boxes, tiles = strip_frames(todo, fps, n_frames), {}, {}
    for shot in todo.itertuples():
        boxes[shot.shot_id] = (shot.x1, shot.y1, shot.x2, shot.y2)
    capture, frame, last = cv2.VideoCapture(str(video)), 0, max(wanted)
    while frame <= last and capture.grab():
        if frame in wanted:
            ok, image = capture.retrieve()
            if ok:
                for shot_id, slot in wanted[frame]:
                    tiles.setdefault(shot_id, {})[slot] = tile(image, boxes[shot_id], slot, slot == "release")
                    if len(tiles[shot_id]) == len(STRIP_TIMES):
                        parts = tiles.pop(shot_id)
                        cv2.imwrite(str(folder / f"{shot_id}.jpg"), np.hstack([parts[name] for name in STRIP_TIMES]), [cv2.IMWRITE_JPEG_QUALITY, 80])
        frame += 1
    capture.release()


def page(title, body):
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>body{{font-family:sans-serif;margin:16px;"
            "color:#222}table{border-collapse:collapse}td,th{border-bottom:1px solid #ddd;padding:6px 10px;text-align:left;vertical-align:middle}"
            f"img{{display:block;height:{TILE_HEIGHT}px}}code{{font-size:13px}}</style></head><body><h1>{html.escape(title)}</h1>{body}</body></html>")


def clock(seconds):
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def write_sheet():
    """Strips, one HTML page per recording, and an index. Local only: the strips show faces."""
    review = load_review()
    raised = pd.read_csv(RAISED_CSV)
    links = []
    for video in phone_a().itertuples():
        started = time.perf_counter()
        table = review[review.recording == video.recording].sort_values("release_frame")
        write_strips(table, video_of(video.recording), video.fps, video.frames)
        rows = "".join(f"<tr><td><code>{html.escape(s.shot_id)}</code><br>{clock(s.release_s)}<br>{html.escape(s.side)} arm, rise {s.peak_rise}</td>"
                       f"<td><img loading='lazy' src='strips/{html.escape(s.shot_id)}.jpg' alt='{html.escape(s.shot_id)}'></td></tr>" for s in table.itertuples())
        stretches = raised[raised.recording == video.recording]
        listed = "".join(f"<tr><td>{clock(r.start_s)} to {clock(r.end_s)}</td><td>{r.peak_people}</td><td>{r.candidates_inside}</td></tr>" for r in stretches.itertuples())
        body = (f"<p>{len(table)} candidates. The box marks the person this row is about. Fill the columns in <code>data/pose/{SESSION}_review.csv</code>.</p>"
                f"<table><tr><th>Shot</th><th>Load, release, follow-through</th></tr>{rows}</table>"
                f"<h2>Stretches with several arms up ({len(stretches)})</h2><p>Check these for shots with no candidate.</p>"
                f"<table><tr><th>Time</th><th>Most people at once</th><th>Candidates inside</th></tr>{listed}</table>")
        (SHEET / f"{video.recording}.html").write_text(page(f"{video.recording}, phone A", body), encoding="utf-8")
        links.append(f"<li><a href='{html.escape(video.recording)}.html'>{html.escape(video.recording)}</a>: {len(table)} candidates, {len(stretches)} stretches</li>")
        log(f"{video.recording}: sheet done, {time.perf_counter() - started:.0f} s")
    (SHEET / "index.html").write_text(page(f"{SESSION} review sheet", f"<ul>{''.join(links)}</ul>"), encoding="utf-8")


# ---------------------------------------------------------------- poses

def load_pose_model(name):
    weights, _ = POSE_MODELS[name]
    if weights in extract.MODELS:
        return extract.load_model(weights)
    path = ROOT / ".cache/models" / f"{weights}.pt"
    recorded = json.loads(distill.RESULTS_JSON.read_text(encoding="utf-8"))["students"][weights]["sha256"]
    if digest(path) != recorded:
        raise ValueError(f"{path.name} does not match the sha256 recorded in task 12.")
    return extract.load_weights(path)


def save_window(path, frames, detections):
    """Every detected person of every frame: frames [n], counts [n], boxes [m, 4], keypoints [m, 17, 3]."""
    counts = np.array([len(boxes) for boxes, _ in detections], int)
    boxes = np.concatenate([b for b, _ in detections]).astype(np.float32) if counts.sum() else np.zeros((0, 4), np.float32)
    keypoints = np.concatenate([k for _, k in detections]).astype(np.float32) if counts.sum() else np.zeros((0, 17, 3), np.float32)
    np.savez_compressed(path, frames=np.array(frames, int), counts=counts, boxes=boxes, keypoints=keypoints)


def load_window(path):
    """(frames [n], per frame (boxes, keypoints)), as saved by ``save_window``."""
    data = np.load(path)
    edges = np.concatenate([[0], np.cumsum(data["counts"])])
    return data["frames"], [(data["boxes"][a:b], data["keypoints"][a:b]) for a, b in zip(edges, edges[1:])]


def pose_file(shot_id):
    """The Accurate poses of a phone A candidate."""
    return POSES / "accurate" / "A" / f"{shot_id}.npz"


def write_pose_index():
    """One row per saved window: what the later evaluation can check without reading the files."""
    rows = []
    for path in sorted(POSES.glob("*/*/*.npz")):
        data = np.load(path)
        rows.append({"shot_id": path.stem, "phone": path.parent.name, "model": path.parent.parent.name, "frames": len(data["frames"]),
                     "frames_with_people": int((data["counts"] > 0).sum()), "people_per_frame": round(float(data["counts"].mean()), 2),
                     "sha256": digest(path)})
    write_table(pd.DataFrame(rows, columns=["shot_id", "phone", "model", "frames", "frames_with_people", "people_per_frame", "sha256"]), POSES_CSV)
    return rows


def extract_poses(names=tuple(POSE_MODELS), phone="A", real_only=False):
    """Poses of every candidate window on one phone, one video read per model and recording. Saved windows are skipped.
    ``real_only``: only shots labelled as real."""
    review = load_review()
    review = review[review["real shot (Y/N)"] == "Y"] if real_only else review
    start, end = ("window_start", "window_end") if phone == "A" else ("phone_b_window_start", "phone_b_window_end")
    for name in names:
        model, (_, imgsz), folder = None, POSE_MODELS[name], POSES / name / phone
        folder.mkdir(parents=True, exist_ok=True)
        for recording, table in review.groupby("recording", sort=False):
            usable = table.dropna(subset=[start, end])
            windows = {s.shot_id: (int(getattr(s, start)), int(getattr(s, end))) for s in usable.itertuples() if not (folder / f"{s.shot_id}.npz").exists()}
            if not windows:
                continue
            model, started, timings = model or load_pose_model(name), time.perf_counter(), []
            extract.run_windows(model, video_of(recording, phone), windows, "cuda:0",
                                lambda key, frames, detections, thumbs, scale: save_window(folder / f"{key}.npz", frames, detections), timings, imgsz)
            log(f"{name}, phone {phone}, {recording}: {len(windows)} windows, {sum(n for _, n in timings)} frames, {time.perf_counter() - started:.0f} s")
    return write_pose_index()


# ---------------------------------------------------------------- the ball, as a labelling aid

def ball_frames(table, fps, n_frames):
    """The frames to look at for a recording's candidates, sorted."""
    first, last = (round(seconds * fps) for seconds in BALL_SPAN_S)
    frames = set()
    for release in table.release_frame:
        frames.update(range(max(0, release + first), min(n_frames, release + last + 1)))
    return sorted(frames)


def detect_balls(recording, frames, model, log_every=5000, video=None, folder=None):
    """Ball boxes and scores of the given frames, read in order and cached per recording."""
    folder = folder or BALLS
    path = folder / f"{recording}.npz"
    if path.is_file():
        return path
    wanted, capture, frame, batch, rows, started = set(frames), cv2.VideoCapture(str(video or video_of(recording))), 0, [], [], time.perf_counter()

    def flush():
        if batch:
            results = model.predict([image for _, image in batch], imgsz=BALL_IMGSZ, conf=BALL_CONF, classes=[BALL_CLASS], device="cuda:0", verbose=False)
            for (number, _), result in zip(batch, results):
                rows.append((number, result.boxes.xyxy.cpu().numpy().astype(np.float32), result.boxes.conf.cpu().numpy().astype(np.float32)))
            batch.clear()

    while frame <= frames[-1] and capture.grab():
        if frame in wanted:
            ok, image = capture.retrieve()
            if ok:
                batch.append((frame, image))
            if len(batch) == extract.BATCH:
                flush()
                if len(rows) % log_every < extract.BATCH:
                    log(f"{recording}: {len(rows)} of {len(wanted)} frames, {time.perf_counter() - started:.0f} s")
        frame += 1
    flush()
    capture.release()
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, frames=np.array([row[0] for row in rows], int), counts=np.array([len(row[1]) for row in rows], int),
                        boxes=np.concatenate([row[1] for row in rows]) if rows else np.zeros((0, 4), np.float32),
                        scores=np.concatenate([row[2] for row in rows]) if rows else np.zeros(0, np.float32))
    return path


def load_balls(path):
    """{frame: (centres [n, 2], scores [n])}."""
    data = np.load(path)
    edges = np.concatenate([[0], np.cumsum(data["counts"])])
    centres = (data["boxes"][:, :2] + data["boxes"][:, 2:]) / 2
    return {int(frame): (centres[a:b], data["scores"][a:b]) for frame, a, b in zip(data["frames"], edges, edges[1:]) if b > a}


def person_track(frames, detections, box, release_frame, max_gap=extract.MAX_GAP):
    """The candidate's person in a pose window: the track overlapping the candidate's box most at release, or None."""
    best, best_overlap = None, 0.0
    for track in extract.track_people(list(frames), detections, max_gap=max_gap):
        at = np.flatnonzero(track["frames"] == release_frame)
        if len(at):
            overlap = float(extract.box_iou(np.array([box], float), track["boxes"][at])[0, 0])
            if overlap > best_overlap:
                best, best_overlap = track, overlap
    return best


def wrists_at(track, index):
    """Wrists of a track frame that were seen: [w, 2]."""
    points = track["keypoints"][index, [9, 10]]
    return points[points[:, 2] >= MIN_JOINT_CONF, :2]


def ball_check(track, release_frame, fps, balls):
    """(near, rises, best score): is a ball within reach of the hands around release, and does a ball then go above the head?"""
    near, rises, score = False, False, 0.0
    for index, frame in enumerate(track["frames"].astype(int)):
        if frame not in balls:
            continue
        seconds = (frame - release_frame) / fps
        centres, scores = balls[frame]
        height = float(track["boxes"][index, 3] - track["boxes"][index, 1])
        wrists = wrists_at(track, index)
        distance = np.linalg.norm(centres[:, None] - wrists[None], axis=2).min(axis=1) if len(wrists) else np.full(len(centres), np.inf)
        if NEAR_S[0] <= seconds <= NEAR_S[1] and (distance <= REACH * height).any():
            near = True
            score = max(score, float(scores[distance <= REACH * height].max()))
        if 0 < seconds <= RISE_S:
            above = (centres[:, 1] < track["boxes"][index, 1]) & (distance > REACH * height)
            if above.any():
                rises = True
                score = max(score, float(scores[above].max()))
    return near, rises, score


def shot_likeness(track, release_frame, fps, side):
    """0 to 1: the best frame near release, as the mean of wrist above the head and elbow straightness on the candidate's arm."""
    shoulder_joint, elbow_joint, wrist_joint = ARMS[side]
    best = 0.0
    for index in np.flatnonzero(np.abs(track["frames"] - release_frame) / fps <= LIKENESS_S):
        points = track["keypoints"][index]
        if min(points[[0, shoulder_joint, elbow_joint, wrist_joint], 2]) < MIN_JOINT_CONF:
            continue
        height = float(track["boxes"][index, 3] - track["boxes"][index, 1])
        raised = np.clip((points[0, 1] - points[wrist_joint, 1]) / height / FULL_WRIST_RISE, 0.0, 1.0)
        upper, lower = points[shoulder_joint, :2] - points[elbow_joint, :2], points[wrist_joint, :2] - points[elbow_joint, :2]
        cosine = float(upper @ lower / max(np.linalg.norm(upper) * np.linalg.norm(lower), 1e-9))
        straight = np.clip((np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))) - 90.0) / 90.0, 0.0, 1.0)
        best = max(best, float(raised + straight) / 2)
    return best


def same_person(track, frame, box):
    """Is ``box`` at ``frame`` the person of this track?"""
    at = np.flatnonzero(track["frames"] == frame)
    return bool(len(at)) and float(extract.box_iou(np.array([box], float), track["boxes"][at])[0, 0]) >= JOIN_IOU


def merged_into(shots, tracks, within=shot_detect.MERGE_S):
    """{shot_id: the shot it merges into}: same person within ``within`` seconds, in one recording. The highest rise stays.
    ``shots``: rows with shot_id, release_s, release_frame, peak_rise, x1...y2; ``tracks``: {shot_id: track or None}."""
    kept, merged = [], {}
    for shot in sorted(shots, key=lambda row: -row["peak_rise"]):
        box = [shot["x1"], shot["y1"], shot["x2"], shot["y2"]]
        twin = next((other for other in kept if abs(other["release_s"] - shot["release_s"]) < within and tracks[other["shot_id"]] is not None
                     and same_person(tracks[other["shot_id"]], shot["release_frame"], box)), None)
        if twin is None:
            kept.append(shot)
        else:
            merged[shot["shot_id"]] = twin["shot_id"]
    return merged


def sort_review(review):
    """Solo videos first; within each, ball attempts, then rows where a ball rose but wasn't seen near the hands, then the rest;
    then not merged, then the most shot-like pose. Every row stays."""
    rank = np.where(review.ball_attempt == "Y", 0, np.where(review.ball_rises == "Y", 1, 2))
    order = review.assign(_group=~review.recording.str.startswith("individual"), _ball=rank, _merged=review.merged_into.notna())
    order = order.sort_values(["_group", "_ball", "_merged", "shot_likeness", "shot_id"], ascending=[True, True, True, False, True], kind="stable")
    return order.drop(columns=["_group", "_ball", "_merged"]).assign(review_order=lambda table: range(1, len(table) + 1)).reset_index(drop=True)


def order_review():
    """Run the ball detector where needed, apply the rule, and sort the review table."""
    review, model, found = load_review().drop(columns=BALL_COLUMNS, errors="ignore"), None, {}
    videos = {video.recording: video for video in phone_a().itertuples()}
    for recording, table in review.groupby("recording", sort=False):
        video, started = videos[recording], time.perf_counter()
        if not (BALLS / f"{recording}.npz").is_file():
            model = model or extract.load_model(BALL_MODEL)
        balls = load_balls(detect_balls(recording, ball_frames(table, video.fps, video.frames), model))
        tracks = {}
        for shot in table.itertuples():
            frames, detections = load_window(POSES / "accurate" / "A" / f"{shot.shot_id}.npz")
            tracks[shot.shot_id] = person_track(frames.astype(float), detections, [shot.x1, shot.y1, shot.x2, shot.y2], shot.release_frame)
        merged = merged_into(table.to_dict("records"), tracks)
        for shot in table.itertuples():
            track = tracks[shot.shot_id]
            near, rises, score = ball_check(track, shot.release_frame, video.fps, balls) if track is not None else (False, False, 0.0)
            likeness = shot_likeness(track, shot.release_frame, video.fps, shot.side) if track is not None else 0.0
            found[shot.shot_id] = {"ball_near": "Y" if near else "N", "ball_rises": "Y" if rises else "N", "ball_conf": round(score, 3),
                                   "ball_attempt": "Y" if near and rises else "N", "shot_likeness": round(likeness, 3), "merged_into": merged.get(shot.shot_id)}
        log(f"{recording}: {sum(row['ball_attempt'] == 'Y' for row in (found[s] for s in table.shot_id))} of {len(table)} Y, "
            f"{len(merged)} merged, {len(balls)} frames with a ball, {time.perf_counter() - started:.0f} s")
    added = pd.DataFrame([found[shot_id] for shot_id in review.shot_id])
    write_table(sort_review(pd.concat([review, added], axis=1)), REVIEW_CSV)


def strip_row(shot):
    merged = f"<br>merged into {html.escape(shot.merged_into)}" if isinstance(shot.merged_into, str) else ""
    return (f"<tr><td>{shot.review_order}</td><td><code>{html.escape(shot.shot_id)}</code><br>{clock(shot.release_s)}<br>ball near {shot.ball_near}, rises {shot.ball_rises}<br>"
            f"shot-likeness {shot.shot_likeness}{merged}</td><td><img loading='lazy' src='strips/{html.escape(shot.shot_id)}.jpg' alt='{html.escape(shot.shot_id)}'></td></tr>")


def write_labelling_sheet():
    """The review table in its sorted order, one section per group. A labelling aid: Y and N are not results."""
    review, parts = load_review(), []
    solo = review.recording.str.startswith("individual")
    attempts, rises = review.ball_attempt == "Y", (review.ball_attempt != "Y") & (review.ball_rises == "Y")
    for title, chosen in (("Solo videos, ball attempts", solo & attempts), ("Solo videos, ball rises only", solo & rises), ("Solo videos, no ball attempt found", solo & ~attempts & ~rises),
                          ("Group videos, ball attempts", ~solo & attempts), ("Group videos, ball rises only", ~solo & rises), ("Group videos, no ball attempt found", ~solo & ~attempts & ~rises)):
        rows = "".join(strip_row(shot) for shot in review[chosen].itertuples())
        parts.append(f"<h2>{title} ({int(chosen.sum())})</h2><table><tr><th>Order</th><th>Shot</th><th>Load, release, follow-through</th></tr>{rows}</table>")
    (SHEET / "labelling.html").write_text(page(f"{SESSION}: labelling order", "<p>This order is only an aid. N doesn't mean no shot, and nothing was removed.</p>" + "".join(parts)), encoding="utf-8")


def write_filter_check():
    """10 random Y and 10 random N, for the owner to check the filter, as a local page and a picture of each group."""
    review, parts = load_review(), []
    for label in ("Y", "N"):
        table = review[review.ball_attempt == label]
        picked = table.sample(min(CHECK_COUNT, len(table)), random_state=CHECK_SEED).sort_values("shot_id")
        parts.append(f"<h2>ball_attempt {label}</h2><table><tr><th>Order</th><th>Shot</th><th>Load, release, follow-through</th></tr>{''.join(strip_row(s) for s in picked.itertuples())}</table>")
        tiles = [cv2.imread(str(SHEET / "strips" / f"{shot_id}.jpg")) for shot_id in picked.shot_id]
        width = max(image.shape[1] for image in tiles)
        rows = []
        for shot_id, image in zip(picked.shot_id, tiles):
            image = cv2.copyMakeBorder(image, 22, 2, 0, width - image.shape[1], cv2.BORDER_CONSTANT, value=(30, 30, 30))
            cv2.putText(image, shot_id, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)
            rows.append(image)
        cv2.imwrite(str(SHEET / f"filter_check_{label}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    (SHEET / "filter_check.html").write_text(page(f"{SESSION}: filter check", "".join(parts)), encoding="utf-8")


# ---------------------------------------------------------------- phone B

def read_audio(path, start=0.0, seconds=None, rate=AUDIO_RATE):
    """Mono audio of a video as floats, from ``start`` for ``seconds``."""
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-ss", str(max(0.0, start)), "-i", str(path)]
    command += ["-t", str(seconds)] if seconds else []
    raw = subprocess.run(command + ["-vn", "-ac", "1", "-ar", str(rate), "-f", "s16le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


def envelope(audio, rate=AUDIO_RATE, envelope_rate=ENVELOPE_RATE):
    """Loudness of sudden sounds, such as claps, at ``envelope_rate``. Two phones hear a clap alike even if the rooms differ."""
    step = rate // envelope_rate
    rough = np.abs(np.diff(audio, prepend=audio[:1]))
    usable = len(rough) // step * step
    blocks = rough[:usable].reshape(-1, step).sum(axis=1)
    return blocks - blocks.mean()


def best_lag(a, b, rate=AUDIO_RATE, envelope_rate=ENVELOPE_RATE, around=None):
    """(lag in seconds, strength): a sound at time t in ``a`` is at t + lag in ``b``. Strength is the correlation peak over the
    next highest value outside +/- 0.2 s; a low value means the match can't be trusted. ``around``: only look at lags within
    SYNC_SEARCH_S of this one."""
    first, second = envelope(a, rate, envelope_rate), envelope(b, rate, envelope_rate)
    correlation = signal.correlate(second, first, mode="full", method="fft")
    lags = signal.correlation_lags(len(second), len(first), mode="full")
    allowed = np.ones(len(lags), bool) if around is None else np.abs(lags / envelope_rate - around) <= SYNC_SEARCH_S
    peak = int(np.flatnonzero(allowed)[np.argmax(correlation[allowed])])
    away = np.abs(lags - lags[peak]) > 0.2 * envelope_rate
    rival = correlation[away].max() if away.any() else 0.0
    return lags[peak] / envelope_rate, float(correlation[peak] / rival) if rival > 0 else float("inf")


def refine_lag(a, b, lag, rate=AUDIO_RATE):
    """A finer lag around the loudest moment of ``a``, searching +/- 0.25 s around ``lag``."""
    centre = int(np.argmax(np.abs(np.diff(a))))
    half, search = rate, rate // 4
    first = a[max(0, centre - half):centre + half]
    start = max(0, max(0, centre - half) + int(lag * rate) - search)
    second = b[start:start + len(first) + 2 * search]
    if not len(first) or len(second) < len(first):
        return lag
    found, _ = best_lag(first, second, rate, FINE_RATE)
    return (start + found * rate - max(0, centre - half)) / rate


def fit_drift(times, residuals, duration, frame_s):
    """Seconds of drift per second of recording, or 0 if the fit moves less than a frame over the recording or has too few
    points."""
    if len(times) < 3:
        return 0.0
    slope = float(np.polyfit(times, residuals, 1)[0])
    return slope if abs(slope) * duration >= frame_s else 0.0


def to_phone_b(seconds, offset, drift):
    """Time on phone B of a time on phone A."""
    return seconds + offset + drift * seconds


def clock_offset(recorded_a, recorded_b):
    """Seconds into phone B at which phone A started, from the phones' clocks: only a guide for where to look."""
    return float((pd.Timestamp(recorded_a) - pd.Timestamp(recorded_b)).total_seconds())


def sync_pair(path_a, path_b, duration, fps, expected=0.0):
    """Clap sync of one A/B pair: the offset from the first minute of phone A, then checks across the recording for drift.
    ``expected``: the clocks' offset. A phone that started much earlier has its first minute before the other even starts, so
    enough of it is read to reach the claps."""
    extra = 2 * SYNC_SEARCH_S
    head_a, head_b = read_audio(path_a, seconds=HEAD_S + max(0.0, -expected) + extra), read_audio(path_b, seconds=HEAD_S + max(0.0, expected) + extra)
    coarse, strength = best_lag(head_a, head_b, around=expected)
    offset = refine_lag(head_a, head_b, coarse)
    times, residuals = [], []
    for start in range(CHECK_EVERY_S, max(0, int(duration) - CHECK_S), CHECK_EVERY_S):
        lag, check = best_lag(read_audio(path_a, start, CHECK_S), read_audio(path_b, start + offset - CHECK_SEARCH_S, CHECK_S + 2 * CHECK_SEARCH_S))
        if check >= MIN_STRENGTH:
            times.append(start)
            residuals.append(lag - CHECK_SEARCH_S)
    frame_s = 1.0 / fps
    drift = fit_drift(times, residuals, duration, frame_s)
    spread = float(np.std(np.array(residuals) - drift * np.array(times))) if residuals else float("nan")
    trusted = strength >= MIN_STRENGTH and (not residuals or spread <= 2 * frame_s)
    measured = float(np.polyfit(times, residuals, 1)[0]) * 60000 if len(times) >= 3 else float("nan")
    return {"offset_s": round(float(offset), 4), "clock_offset_s": round(expected, 1), "strength": round(strength, 2), "drift_ms_per_min": round(drift * 60000, 3),
            "measured_drift_ms_per_min": round(measured, 3), "checks": len(times), "check_spread_ms": round(spread * 1000, 1) if residuals else None, "trusted": bool(trusted)}


def side_by_side(path_a, path_b, offset, drift, duration, target):
    """Frames at matched times, phone A on the left, to check the sync by eye."""
    rows, first, second = [], cv2.VideoCapture(str(path_a)), cv2.VideoCapture(str(path_b))
    for seconds in np.linspace(5, max(6, duration - 5), SYNC_FRAME_COUNT):
        first.set(cv2.CAP_PROP_POS_MSEC, 1000 * seconds)
        second.set(cv2.CAP_PROP_POS_MSEC, 1000 * to_phone_b(seconds, offset, drift))
        (ok_a, image_a), (ok_b, image_b) = first.read(), second.read()
        if ok_a and ok_b:
            rows.append(np.hstack([cv2.resize(image, (960, 540), interpolation=cv2.INTER_AREA) for image in (image_a, image_b)]))
    first.release()
    second.release()
    if rows:
        target.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(target), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def add_phone_b_columns(review, sync, fps, frames):
    """Phone B's release and window for each shot, as new columns only. ``sync``: {recording: row}; ``fps``, ``frames``:
    {recording: value} on phone B. Shots outside the phone B video stay empty."""
    review = review.copy()
    columns = {"phone_b_release_frame": "release_s", "phone_b_window_start": "window_start", "phone_b_window_end": "window_end"}
    for column in columns:
        review[column] = pd.array([pd.NA] * len(review), dtype="Int64")
    review["phone_b_release_s"] = np.nan
    fps_a = {row.recording: row.fps for row in phone_a().itertuples()}
    for index, shot in review.iterrows():
        if shot.recording not in sync:
            continue
        row, rate, count = sync[shot.recording], fps[shot.recording], frames[shot.recording]
        moved = lambda seconds: to_phone_b(seconds, row["offset_s"], row["drift_ms_per_min"] / 60000)
        first = round(moved(shot.window_start / fps_a[shot.recording]) * rate)
        last = round(moved(shot.window_end / fps_a[shot.recording]) * rate)
        if first < 0 or last >= count:
            continue
        review.loc[index, ["phone_b_release_s"]] = round(moved(shot.release_s), 3)
        review.loc[index, "phone_b_release_frame"] = round(moved(shot.release_s) * rate)
        review.loc[index, "phone_b_window_start"], review.loc[index, "phone_b_window_end"] = first, last
    return review


def rise_of_arm(track, release_frame, fps, side):
    """(peak, gain) of one arm around release, in box heights: how far the wrist gets above the shoulder, and how much it rose
    from before the shot. None if the arm can't be seen there."""
    rise = extract.wrist_rise(track["keypoints"], track["boxes"])[:, 0 if side == "left" else 1]
    seconds = (track["frames"] - release_frame) / fps
    near, before = np.abs(seconds) <= ARM_WINDOW_S, seconds <= -ARM_BEFORE_S
    if not near.any() or np.isnan(rise[near]).all():
        return None
    peak = float(np.nanmax(rise[near]))
    start = float(np.nanmedian(rise[before])) if before.any() and np.isfinite(rise[before]).any() else peak - ARM_GAIN
    return peak, peak - start


def arm_candidates(tracks, release_frame, fps, side):
    """[(peak, track)], highest first: people whose shooting arm rises at the matched release."""
    found = []
    for track in tracks:
        arm = rise_of_arm(track, release_frame, fps, side)
        if arm is not None and arm[0] >= shot_detect.MIN_RISE and arm[1] >= ARM_GAIN:
            found.append((arm[0], track))
    return sorted(found, key=lambda item: -item[0])


def torso_histogram(frame, keypoints):
    """Hue x saturation histogram of the shoulder-to-hip box, or None if those joints aren't seen."""
    joints = keypoints[[5, 6, 11, 12]]
    if (joints[:, 2] < MIN_JOINT_CONF).any():
        return None
    x1, y1, x2, y2 = int(joints[:, 0].min()), int(joints[:, 1].min()), int(joints[:, 0].max()), int(joints[:, 1].max())
    crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
    if crop.size == 0:
        return None
    histogram = cv2.calcHist([cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)], [0, 1], None, list(COLOUR_BINS), [0, 180, 0, 256])
    return cv2.normalize(histogram, None).flatten()


def colour_distance(a, b):
    return float(cv2.compareHist(a.astype(np.float32), b.astype(np.float32), cv2.HISTCMP_BHATTACHARYYA))


def choose_shooter(candidates, distances):
    """(match, index). One person rising is confident. Several: the closest shirt colour to phone A, if clearly so.
    ``distances``: colour distance of each candidate, None if unknown. ``match``: confident, colour, ambiguous or no_arm."""
    if not candidates:
        return "no_arm", None
    if len(candidates) == 1:
        return "confident", 0
    known = sorted((distance, index) for index, distance in enumerate(distances) if distance is not None)
    if known and known[0][0] <= COLOUR_LIMIT and (len(known) == 1 or known[1][0] - known[0][0] >= COLOUR_MARGIN):
        return "colour", known[0][1]
    return "ambiguous", None


def frame_at(path, frame):
    capture = cv2.VideoCapture(str(path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, image = capture.read()
    capture.release()
    return image if ok else None


def track_row(track, frame):
    """(box, keypoints) of a track at the frame nearest ``frame``."""
    index = int(np.argmin(np.abs(track["frames"] - frame)))
    return track["boxes"][index], track["keypoints"][index]


def match_on_phone_b(shot, hand, rate, path):
    """(match, box, rise, colour distance) for one candidate, from the phone B poses at ``path``. Reads phone A's poses and, only if
    several people raise an arm, a frame from each phone."""
    frames, detections = load_window(path)
    release = int(shot.phone_b_release_frame)
    candidates = arm_candidates(extract.track_people(list(frames.astype(float)), detections), release, rate, hand)
    distances = [None] * len(candidates)
    if len(candidates) > 1:
        image_a, image_b = frame_at(video_of(shot.recording), int(shot.release_frame)), frame_at(video_of(shot.recording, "B"), release)
        shots_a = load_window(POSES / "accurate" / "A" / f"{shot.shot_id}.npz")
        person = person_track(shots_a[0].astype(float), shots_a[1], [float(shot.x1), float(shot.y1), float(shot.x2), float(shot.y2)], int(shot.release_frame))
        reference = torso_histogram(image_a, track_row(person, int(shot.release_frame))[1]) if person is not None and image_a is not None and image_b is not None else None
        if reference is not None:
            for number, (_, track) in enumerate(candidates):
                mine = torso_histogram(image_b, track_row(track, release)[1])
                distances[number] = colour_distance(reference, mine) if mine is not None else None
    match, chosen = choose_shooter(candidates, distances)
    if chosen is None:
        return match, None, None, None
    return match, track_row(candidates[chosen][1], release)[0], candidates[chosen][0], distances[chosen]


def match_shots():
    """For each labelled real shot, find the shooter on phone B from the saved poses. Adds columns only."""
    review, hands, fps = load_review(), load_ids()["shooting_hand"], pd.read_csv(MANIFEST).query("phone == 'B'").set_index("recording").fps
    columns = {"phone_b_match": "string", "phone_b_rise": float, "phone_b_colour": float, "phone_b_x1": float, "phone_b_y1": float, "phone_b_x2": float, "phone_b_y2": float}
    for column, kind in columns.items():
        review[column] = pd.array([pd.NA] * len(review), dtype="string") if kind == "string" else np.nan
    for index, shot in review[review["real shot (Y/N)"] == "Y"].iterrows():
        path = POSES / "accurate" / "B" / f"{shot.shot_id}.npz"
        if pd.isna(shot.phone_b_release_frame) or not path.is_file():
            review.loc[index, "phone_b_match"] = "outside"
            continue
        match, box, rise, colour = match_on_phone_b(shot, hands[shot.shooter], fps[shot.recording], path)
        review.loc[index, "phone_b_match"] = match
        if box is not None:
            review.loc[index, ["phone_b_x1", "phone_b_y1", "phone_b_x2", "phone_b_y2"]] = [round(float(value), 1) for value in box]
            review.loc[index, "phone_b_rise"] = round(rise, 3)
            if colour is not None:
                review.loc[index, "phone_b_colour"] = round(colour, 3)
    write_table(review, REVIEW_CSV)
    return review


def write_phone_b_check():
    """20 random matched shots, phone A beside phone B at release, for the owner to mark. Local: the pictures show faces."""
    review = load_review()
    matched = review[review.phone_b_match.isin(MATCHED)]
    picked = matched.sample(min(PHONE_B_COUNT, len(matched)), random_state=CHECK_SEED).sort_values("shot_id").reset_index(drop=True)
    folder, rows, page_rows = SHEET / "phone_b", [], []
    folder.mkdir(parents=True, exist_ok=True)
    for number, shot in enumerate(picked.itertuples(), start=1):
        image_a, image_b = frame_at(video_of(shot.recording), int(shot.release_frame)), frame_at(video_of(shot.recording, "B"), int(shot.phone_b_release_frame))
        left = tile(image_a, (shot.x1, shot.y1, shot.x2, shot.y2), "phone A", True)
        right = tile(image_b, (shot.phone_b_x1, shot.phone_b_y1, shot.phone_b_x2, shot.phone_b_y2), "phone B", True)
        pair = np.hstack([left, right])
        pair = cv2.copyMakeBorder(pair, 22, 2, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
        cv2.putText(pair, f"{number}: {shot.shot_id}, {shot.shooter}, {shot.phone_b_match}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.imwrite(str(folder / f"{shot.shot_id}.jpg"), pair, [cv2.IMWRITE_JPEG_QUALITY, 85])
        rows.append(pair)
        page_rows.append(f"<tr><td>{number}</td><td><code>{html.escape(shot.shot_id)}</code><br>{shot.shooter}, {shot.phone_b_match}</td><td><img src='phone_b/{html.escape(shot.shot_id)}.jpg' alt='{html.escape(shot.shot_id)}'></td></tr>")
    width = max(row.shape[1] for row in rows)
    cv2.imwrite(str(SHEET / "phone_b_check.jpg"), np.vstack([cv2.copyMakeBorder(row, 0, 0, 0, width - row.shape[1], cv2.BORDER_CONSTANT, value=(30, 30, 30)) for row in rows]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    (SHEET / "phone_b_check.html").write_text(page(f"{SESSION}: phone B check", f"<p>Mark <code>correct (owner)</code> in <code>data/pose/{SESSION}_phone_b_check.csv</code>.</p><table><tr><th>Number</th><th>Shot</th><th>Phone A and phone B at release</th></tr>{''.join(page_rows)}</table>"), encoding="utf-8")
    table = picked.assign(number=range(1, len(picked) + 1))[["number", "shot_id", "recording", "shooter", "phone_b_match"]].assign(**{"correct (owner)": None})
    write_table(table, PHONE_B_CHECK_CSV)


def sync_phone_b():
    """Register phone B and sync every pair. Returns {recording: phone A row}, or None if no phone B file is there."""
    pairs = {video.recording: video for video in phone_a().itertuples() if video_of(video.recording, "B") is not None}
    missing = [video.recording for video in phone_a().itertuples() if video.recording not in pairs]
    if not pairs:
        log(f"No phone B files yet. Put them in {(VIDEOS / 'B').relative_to(ROOT)} with the same names as phone A's.")
        return None
    if missing:
        log(f"No phone B file for {', '.join(missing)}: those recordings are skipped, and a later run adds them.")
    rows = [manifest_row(video_of(recording, "B"), recording, "B") for recording in pairs]
    known = {load_ids()["recordings"][recording] for recording in pairs}
    names = set(load_ids()["shooters"])
    for path in sorted((VIDEOS / "B").iterdir()):
        if path.is_file() and path.stem not in known:
            assert not names & set(path.stem.split("_")), "a file name with a person's name needs a recording ID"
            rows.append({**manifest_row(path, path.stem, "B"), "note": NO_PARTNER})
    upsert_manifest(rows)
    rows = {row["recording"]: row for row in rows}
    sync = {}
    for recording, video in pairs.items():
        expected = clock_offset(video.recorded_utc, rows[recording]["recorded_utc"])
        sync[recording] = {"recording": recording, **sync_pair(video_of(recording), video_of(recording, "B"), video.duration_s, video.fps, expected)}
        side_by_side(video_of(recording), video_of(recording, "B"), sync[recording]["offset_s"], sync[recording]["drift_ms_per_min"] / 60000,
                     video.duration_s, SYNC_FRAMES / f"{recording}.jpg")
        log(f"{recording}: {sync[recording]}")
    write_table(pd.DataFrame(sync.values()), SYNC_CSV)
    review = add_phone_b_columns(load_review(), sync, {r: row["fps"] for r, row in rows.items()}, {r: row["frames"] for r, row in rows.items()})
    write_table(review, REVIEW_CSV)
    untrusted = [recording for recording, row in sync.items() if not row["trusted"]]
    log(f"Sync done. Check {SYNC_FRAMES.relative_to(ROOT)}." + (f" Not trusted: {', '.join(untrusted)}." if untrusted else ""))
    return sync


def phone_b(sync_only=False):
    """Everything for phone B, in one command. Returns 2 if no file is there. Poses cover labelled real shots: label more and run
    this again to add theirs."""
    sync = sync_phone_b()
    if sync is None:
        return 2
    if sync_only:
        return 0
    extract_poses(("accurate",), "B", real_only=True)
    review = match_shots()
    write_phone_b_check()
    extract_poses(("lite",), "B", real_only=True)
    log(f"{review.phone_b_match.value_counts().to_dict()}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["register", "candidates", "sheet", "poses", "ball", "phone-b"])
    parser.add_argument("--phone", default="A")
    parser.add_argument("--models", nargs="+", default=list(POSE_MODELS), choices=list(POSE_MODELS))
    parser.add_argument("--sync-only", action="store_true", help="phone-b: stop after the sync")
    args = parser.parse_args()
    if args.command == "register":
        register(args.phone)
    elif args.command == "candidates":
        candidates()
    elif args.command == "sheet":
        write_sheet()
    elif args.command == "poses":
        extract_poses(tuple(args.models), args.phone)
    elif args.command == "ball":
        order_review()
        write_labelling_sheet()
        write_filter_check()
    else:
        sys.exit(phone_b(args.sync_only))


if __name__ == "__main__":
    main()
