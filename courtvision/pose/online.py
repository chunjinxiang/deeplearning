"""Intake of the online test videos: public free-throw videos of adult shooters, one shooter each. It computes no form score, identity result or
model comparison: this is a locked test set, used only after the 12 Nov freeze (docs/pose_plan.md), and this module imports no
scorer (a test checks).

The videos stay in videos/online/ and are only read. Frames, clips and poses stay in outputs/, which git ignores. Committed files
hold tables only.

1. ``register``: the manifest, with the usable stretch of each video, jumps in the picture, camera movement and repeated frames, and
   a local page of the frames either side of each boundary. A sudden jump is not always an edit: these videos jump when the camera
   wobbles or a foot passes the lens, so each jump gets a kind, and only ``cut`` means the picture really changed to something else.
2. ``candidates``: the session's scan and release rule, unchanged, with the tracking gap and stride set to the same time at any
   frame rate. Only releases inside the usable stretch are kept, and windows are clipped to it. A re-run keeps the owner's columns.
3. ``poses``: every candidate window, for Accurate and for the distilled Lite.
4. ``ball``: the session's ball filter, as a labelling aid: it sorts the table and removes nothing.
5. ``sheet``: strips and a labelling page. Local only: they show faces.

Usage: python -m courtvision.pose.online register | candidates | poses [--models accurate lite] | ball | sheet
"""
import argparse
import html
import math
import subprocess
import time

import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd

from courtvision.pose import extract, session, shot_detect
from courtvision.pose.session import gap_frames, load_window, person_track
from courtvision.pose.shot_index import ROOT, digest

VIDEOS = ROOT / "videos/online"
MANIFEST = ROOT / "data/pose/online_manifest.csv"
JUMPS_CSV = ROOT / "data/pose/online_jumps.csv"
REVIEW_CSV = ROOT / "data/pose/online_review.csv"
POSES_CSV = ROOT / "data/pose/online_poses.csv"
OUT = ROOT / "outputs/pose/online"
MOTION = OUT / "motion"
SCAN = OUT / "scan"
POSES = OUT / "poses"
BALLS = OUT / "balls"
SHEET = OUT / "review"
BOUNDARIES = SHEET / "boundaries"
NO_LICENCE = "not stated on the page"
# Title, channel and listing are as the page gave them on 6 Nov. page_s is the length the page gives.
SOURCES = {
    "olsino": {"prefix": "01 - ", "title": "Uncut Free Throw 100 Shots - Shooting Challenge!", "channel": "Peter Olsino Jr.",
               "url": "https://www.youtube.com/watch?v=hzY3IyfOcQE", "page_s": 739,
               "note": "Burned-in title until 5.3 s, a score counter under the shooter, outro text from about 734.5 s."},
    "babic": {"prefix": "02 - ", "title": "100 Free Throw Challenge", "channel": "Joe Babic",
              "url": "https://www.youtube.com/watch?v=C8Z1lVMWJrk", "page_s": 943,
              "note": "Intro animation and rules card until about 14.1 s, outro cards after 921.4 s, a score counter on the floor at times."},
    "hamforfree": {"prefix": "05 - ", "title": "91/100 FREE THROWS (No Rebounder) #freethrows", "channel": "Ham For Free",
                   "url": "https://www.youtube.com/watch?v=Tcj-aJOss-8", "page_s": 1028,
                   "note": "No overlays. Camera on the ground, with the shooter backlit against the sky. The shooter walks past the lens at times."},
}
MANIFEST_COLUMNS = ["recording", "file", "title", "channel", "url", "licence", "duration_s", "resolution", "fps", "frames", "sha256",
                    "usable_start_s", "usable_end_s", "boundary_source", "camera", "slow_motion", "note"]
EXCLUDED_NOTE = "Excluded for consent reasons ({}), before any pose extraction, shot detection, label or score. Nothing derived from this video is kept."
EXCLUDED = {"excluded_1": "unlisted on YouTube", "excluded_2": "may show a minor"}
JUMP_COLUMNS = ["recording", "frame", "time_s", "shift_px", "changed_share", "kind"]
# Overlays on live footage don't change the scene, so the frame comparison can't see them. Set from the frames, seconds.
BY_EYE = {"olsino": (5.3, 734.0),           # the title leaves at 5.3 s; the outro text slides in from about 734.5 s
          "babic": (14.2, 921.4)}           # the zoom into the court is over by 14.2 s; the zoom out starts after 921.4 s
PASS_SIZE = (320, 180)                      # the low-resolution pass
SAMPLE_S = 0.5                              # one frame kept this often
CUT_MIN, CUT_RATIO, CUT_SPAN_S = 2.0, 5.0, 0.5   # a jump: one frame's change in grey levels, far above the frames around it
SKY_ROW = 70                                # rows of PASS_SIZE left out at the top when following the camera: clouds drift
WOBBLE_PX = 0.1                             # a shift of the picture at a jump, in PASS_SIZE pixels, that means the camera moved
CHANGE_LEVEL, CUT_SHARE, PERSIST_S = 25, 0.2, 2.0  # a cut changes this share of the picture by this many grey levels, after the camera
                                            # shift is taken out, and the picture this long either side is unlike the video's typical frame
MIDDLE = (0.2, 0.8)                         # the part of a video that sets its typical frame
SIMILAR_MIN, SIMILAR_MADS = 8.0, 6.0        # grey levels from the typical frame, beyond the middle's usual level
MIN_RUN_S = 5.0                             # the usable stretch starts and ends with a run of similar frames this long
SNAP_S = 1.0                                # a boundary moves to a hard cut this close
REPEAT_LEVEL, MOVING_LEVEL = 0.05, 0.3      # a repeated frame, as a share of the movement around it; and what counts as movement
CAMERA_STEP_S = 1.0                         # point tracking between frames this far apart
FIXED_RANGE, SHAKE_RANGE = 1.0, 3.0         # % of the frame width: largest drift of a fixed camera, then of a shaking one
MOVE_STEP = 1.0                             # % of the frame width in one step that counts as a camera move
PATH_POINTS = 24                            # frames compared directly with the first usable frame, as small steps add up tracking errors
MIN_POINTS = 12
RATE_TOLERANCE = 0.002                      # frames against fps x duration
SHEET_FRAMES = 12
SCAN_RATE = 15                              # the session's samples a second
RISE_SPAN_S, SLOW_SHARE = 0.4, 0.4          # slow_hint: the wrist rises at under this share of the video's median speed, this close to release
SPEED_COLUMNS = ["rise_speed", "slow_hint"]


def log(message):
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def video_of(recording):
    found = sorted(VIDEOS.glob(f"{SOURCES[recording]['prefix']}*"))
    if len(found) != 1:
        raise FileNotFoundError(f"expected one video for {recording} in {VIDEOS.relative_to(ROOT)}, found {len(found)}")
    return found[0]


# ---------------------------------------------------------------- jumps, stretch, repeated frames

def local_median(values, half):
    """The median of each value's neighbours within ``half`` places, leaving out the value itself."""
    values = np.asarray(values, float)
    padded = np.pad(values, half, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1)
    return np.median(np.delete(windows, half, axis=1), axis=1)


def jumps(diff, fps):
    """Frames where the picture jumps: the difference from the frame before is far above the frames around it. ``diff[i]`` compares
    frame i with frame i - 1, and diff[0] is 0."""
    around = local_median(diff, max(2, round(CUT_SPAN_S * fps)))
    return np.flatnonzero((diff >= CUT_MIN) & (diff >= CUT_RATIO * around))


def typical_gap(samples):
    """How far each sampled frame is from the video's typical frame, in grey levels, and the limit of a similar frame."""
    first, last = (int(len(samples) * share) for share in MIDDLE)
    typical = np.median(samples[first:last], axis=0)
    gap = np.abs(samples.astype(float) - typical).mean(axis=(1, 2))
    middle = gap[first:last]
    level = np.median(middle)
    return gap, float(level + max(SIMILAR_MADS * 1.4826 * np.median(np.abs(middle - level)), SIMILAR_MIN))


def similar_stretch(similar, step_s, min_s=MIN_RUN_S):
    """(first, last) sample of the stretch that starts and ends with a run of similar samples at least ``min_s`` long."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(similar, int), [0]])))
    runs = [(a, b - 1) for a, b in zip(edges[::2], edges[1::2]) if (b - a) * step_s >= min_s]
    if not runs:
        return None
    return int(runs[0][0]), int(runs[-1][1])


def snap(seconds, cuts_s, within=SNAP_S):
    """The nearest cut within ``within`` seconds, or the time itself."""
    if not len(cuts_s):
        return seconds
    nearest = cuts_s[int(np.argmin(np.abs(cuts_s - seconds)))]
    return float(nearest) if abs(nearest - seconds) <= within else seconds


def repeat_share(diff, fps):
    """The share of frames, while there is movement, that repeat the frame before: how slow motion made by repeating frames shows."""
    around = local_median(diff, max(2, round(fps / 4)))
    moving = around >= MOVING_LEVEL
    return float((diff[moving] <= REPEAT_LEVEL * around[moving]).mean()) if moving.any() else 0.0


# ---------------------------------------------------------------- camera movement

def changed_share(before, after, shift):
    """The share of the picture that changed between two frames, with the camera's shift taken out."""
    if shift is not None:
        before = cv2.warpAffine(before, np.float32([[1, 0, shift[0]], [0, 1, shift[1]]]), before.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
    changed = (np.abs(after.astype(float) - before) > CHANGE_LEVEL).astype(np.uint8)
    return float(cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)).mean())


def jump_kind(shift, share, unlike_either_side):
    """cut: most of the picture changed for good. wobble: the picture shifted. local: only a part changed, such as a text or a foot."""
    if unlike_either_side and (shift is None or share >= CUT_SHARE):
        return "cut"
    return "wobble" if shift is not None and np.hypot(shift[0], shift[1]) >= WOBBLE_PX else "local"


def camera_shift(before, after):
    """(dx, dy, scale) from ``before`` to ``after``, from tracked points and a robust fit that ignores people moving, or None."""
    points = cv2.goodFeaturesToTrack(before, 200, 0.01, 7)
    if points is None or len(points) < MIN_POINTS:
        return None
    moved, status, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None)
    seen = status.ravel() == 1
    if seen.sum() < MIN_POINTS:
        return None
    matrix, inliers = cv2.estimateAffinePartial2D(points[seen], moved[seen], method=cv2.RANSAC, ransacReprojThreshold=1.0)
    if matrix is None or inliers.sum() < MIN_POINTS:
        return None
    return float(matrix[0, 2]), float(matrix[1, 2]), float(np.hypot(matrix[0, 0], matrix[1, 0]))


def describe_camera(times, steps, path, width):
    """A line for the manifest: fixed, shake or moves, with the times of any larger move. ``steps``: (dx, dy, scale) between frames;
    ``path``: (dx, dy) from the first usable frame."""
    if len(steps) == 0 or len(path) == 0:
        return "unknown: too few tracked points"
    steps, path = np.asarray(steps, float), np.asarray(path, float)
    drift = float(max(np.ptp(path[:, 0]), np.ptp(path[:, 1])) / width * 100)
    jumps = np.linalg.norm(steps[:, :2], axis=1) / width * 100
    moves = [session.clock(seconds) for seconds in np.asarray(times)[jumps >= MOVE_STEP]]
    kind = "fixed" if drift < FIXED_RANGE and not moves else "shake" if drift < SHAKE_RANGE and len(moves) <= 3 else "moves"
    shown = f"; moves at {', '.join(moves[:8])}{' and more' if len(moves) > 8 else ''}" if moves else ""
    return f"{kind}: drift {drift:.1f}% of width, largest step {float(jumps.max()):.1f}%, scale {float(steps[:, 2].min()):.3f}-{float(steps[:, 2].max()):.3f}{shown}"


def camera_path(samples, times, start, end, count=PATH_POINTS):
    """(dx, dy) of frames across the usable stretch, each measured directly from the first."""
    inside = np.flatnonzero((times >= start) & (times <= end))
    picks = np.linspace(inside[0], inside[-1], min(count, len(inside))).astype(int)
    shifts = [camera_shift(samples[picks[0]], samples[index]) for index in picks]
    return [shift[:2] for shift in shifts if shift is not None]


def track_camera(samples, times, cuts_s, start, end, step):
    """Shifts between frames ``step`` samples apart inside the usable stretch, leaving out steps across a cut."""
    kept_times, steps = [], []
    for a in range(0, len(samples) - step, step):
        b = a + step
        if times[a] < start or times[b] > end or ((cuts_s > times[a]) & (cuts_s <= times[b])).any():
            continue
        shift = camera_shift(samples[a], samples[b])
        if shift is not None:
            kept_times.append(float(times[b]))
            steps.append(shift)
    return kept_times, steps


# ---------------------------------------------------------------- the low-resolution pass

def read_motion(recording, fps):
    """{diff [frames], samples [n, h, w], sample_frames [n]} from one pass over every frame, cached."""
    path = MOTION / f"{recording}.npz"
    if not path.is_file():
        width, height = PASS_SIZE
        command = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(video_of(recording)), "-map", "0:v:0", "-fps_mode", "passthrough",
                   "-vf", f"scale={width}:{height}:flags=area", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
        process = subprocess.Popen(command, stdout=subprocess.PIPE)
        step, diffs, samples, sample_frames, last, frame = max(1, round(SAMPLE_S * fps)), [], [], [], None, 0
        while True:
            data = process.stdout.read(width * height)
            if len(data) < width * height:
                break
            image = np.frombuffer(data, np.uint8).reshape(height, width)
            diffs.append(0.0 if last is None else float(np.abs(image.astype(np.int16) - last).mean()))
            if frame % step == 0:
                samples.append(image)
                sample_frames.append(frame)
            last, frame = image, frame + 1
        if process.wait():
            raise RuntimeError(f"ffmpeg failed on {recording}")
        MOTION.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, diff=np.array(diffs, np.float32), samples=np.stack(samples), sample_frames=np.array(sample_frames, int))
    return dict(np.load(path))


def read_pair(capture, frame):
    """Grey frames ``frame`` - 1 and ``frame`` at the pass's size, or None."""
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame) - 1)
    pair = [capture.read() for _ in range(2)]
    if not all(ok for ok, _ in pair):
        return None
    return [cv2.cvtColor(cv2.resize(image, PASS_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY) for _, image in pair]


def classify_jumps(recording, frames, fps, gap, times, limit):
    """Rows for the jump table: where, how far the picture shifted, how much of it changed, and the kind."""
    rows, capture = [], cv2.VideoCapture(str(video_of(recording)))

    def unlike(seconds):
        return bool(gap[int(np.clip(np.searchsorted(times, seconds), 0, len(gap) - 1))] > limit)

    for frame in frames:
        pair = read_pair(capture, frame)
        if pair is None:
            continue
        before, after = (image[SKY_ROW:] for image in pair)
        shift = camera_shift(before, after)
        share = changed_share(before, after, shift)
        seconds = frame / fps
        rows.append({"recording": recording, "frame": int(frame), "time_s": round(seconds, 3), "shift_px": None if shift is None else round(float(np.hypot(shift[0], shift[1])), 2),
                     "changed_share": round(share, 3), "kind": jump_kind(shift, share, unlike(seconds - PERSIST_S) or unlike(seconds + PERSIST_S))})
    capture.release()
    return rows


def analyse(recording, fps):
    """What the pass shows about one video: {frames, start, end, source, jumps, camera, repeats}."""
    motion = read_motion(recording, fps)
    diff, samples, sample_frames = motion["diff"].astype(float), motion["samples"], motion["sample_frames"]
    times = sample_frames / fps
    duration = len(diff) / fps
    gap, limit = typical_gap(samples)
    table = classify_jumps(recording, jumps(diff, fps), fps, gap, times, limit)
    cuts_s = np.array([row["time_s"] for row in table if row["kind"] == "cut"])
    found = similar_stretch(gap <= limit, SAMPLE_S)
    start, end = (0.0, duration) if found is None else (float(times[found[0]]), float(min(times[found[1]] + SAMPLE_S, duration)))
    source = "auto" if found is not None else "auto: no stretch found, whole video"
    if found is not None:
        start = 0.0 if found[0] == 0 else snap(start, cuts_s)
        end = duration if end >= duration - SAMPLE_S else snap(end, cuts_s)
    if recording in BY_EYE:
        (start, end), source = BY_EYE[recording], "by eye"
    lower = samples[:, SKY_ROW:]
    kept, steps = track_camera(lower, times, cuts_s, start, end, max(1, round(CAMERA_STEP_S / SAMPLE_S)))
    wobbles = sum(row["kind"] == "wobble" and start <= row["time_s"] <= end for row in table)
    camera = describe_camera(kept, steps, camera_path(lower, times, start, end), PASS_SIZE[0]) + (f"; {wobbles} brief wobbles" if wobbles else "")
    return {"frames": len(diff), "start": round(start, 2), "end": round(end, 2), "source": source, "jumps": table, "camera": camera, "repeats": repeat_share(diff, fps)}


# ---------------------------------------------------------------- the manifest

def manifest_row(recording, found, info, sha256):
    source = SOURCES[recording]
    slow = f"{found['repeats'] * 100:.1f}% repeated frames during movement"
    notes = [source["note"]]
    if abs(found["frames"] - info["fps"] * info["duration_s"]) > RATE_TOLERANCE * found["frames"]:
        notes.append(f"Frame count differs from fps x duration ({found['frames']} against {info['fps'] * info['duration_s']:.0f}): the frame rate may vary.")
    if abs(info["duration_s"] - source["page_s"]) > 2:
        notes.append(f"The page gives {source['page_s']} s.")
    return {"recording": recording, "file": video_of(recording).name, "title": source["title"], "channel": source["channel"], "url": source["url"], "licence": NO_LICENCE,
            "duration_s": info["duration_s"], "resolution": info["resolution"], "fps": info["fps"], "frames": found["frames"], "sha256": sha256,
            "usable_start_s": found["start"], "usable_end_s": found["end"], "boundary_source": found["source"], "camera": found["camera"], "slow_motion": slow,
            "note": " ".join(note for note in notes if note)}


def excluded_rows():
    """Manifest rows for videos left out: an anonymous ID and the reason, nothing that identifies the video."""
    return [{"recording": recording, "note": EXCLUDED_NOTE.format(reason)} for recording, reason in EXCLUDED.items()]


def write_boundary_page(rows, analysed):
    """One frame just before and just after each boundary, and frames across each video. Local only: they show faces."""
    BOUNDARIES.mkdir(parents=True, exist_ok=True)

    def saved(recording, frame, label):
        image = session.frame_at(video_of(recording), frame)
        if image is None:
            return f"<td>no frame {frame}</td>"
        name = f"{recording}-{label}.jpg"
        image = cv2.resize(image, (480, round(480 * image.shape[0] / image.shape[1])), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(BOUNDARIES / name), image, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return f"<td><img src='boundaries/{name}' alt='{name}'><br>frame {frame}, {session.clock(frame / fps)}</td>"

    parts = []
    for row in rows:
        recording, fps, last = row["recording"], row["fps"], row["frames"] - 1
        first_frame, last_frame = round(row["usable_start_s"] * fps), min(round(row["usable_end_s"] * fps), last)
        cells = ["<tr><th>Start</th>"]
        cells.append(saved(recording, max(first_frame - 1, 0), "start-before") if first_frame else "<td>video starts here</td>")
        cells.append(saved(recording, first_frame, "start-after") + "</tr><tr><th>End</th>")
        cells.append(saved(recording, max(last_frame - 1, 0), "end-before"))
        cells.append(saved(recording, last_frame, "end-after") if last_frame < last else "<td>video ends here</td>")
        across = [saved(recording, int(frame), f"across-{number:02d}") for number, frame in enumerate(np.linspace(first_frame, max(last_frame - 1, first_frame), SHEET_FRAMES).astype(int))]
        rows_across = "".join("<tr>" + "".join(across[i:i + 3]) + "</tr>" for i in range(0, len(across), 3))
        kinds = pd.Series([jump["kind"] for jump in analysed[recording]["jumps"]]).value_counts().to_dict()
        parts.append(f"<h2>{html.escape(recording)}</h2><p>Usable {session.clock(row['usable_start_s'])} to {session.clock(row['usable_end_s'])} of {session.clock(row['duration_s'])} ({html.escape(row['boundary_source'])}). "
                     f"Jumps: {html.escape(str(kinds))}. Camera: {html.escape(row['camera'])}. Slow motion: {html.escape(row['slow_motion'])}.</p>"
                     f"<table>{''.join(cells)}</table><h3>Across the usable stretch</h3><table>{rows_across}</table>")
    (SHEET / "boundaries.html").write_text(session.page("Online videos: boundaries", "".join(parts)).replace("height:240px", "width:480px"), encoding="utf-8")


def videos():
    """The manifest's rows for the videos in use, leaving out excluded ones."""
    table = pd.read_csv(MANIFEST)
    return table[table.file.notna()].reset_index(drop=True)


def register():
    rows, analysed, table = [], {}, []
    for recording in SOURCES:
        started, info = time.perf_counter(), session.probe(video_of(recording))
        found = analyse(recording, info["fps"])
        analysed[recording] = found
        table += found["jumps"]
        rows.append(manifest_row(recording, found, info, digest(video_of(recording))))
        row = rows[-1]
        kinds = pd.Series([jump["kind"] for jump in found["jumps"]]).value_counts().to_dict()
        log(f"{recording}: {row['frames']} frames, usable {row['usable_start_s']} to {row['usable_end_s']} of {row['duration_s']} s, jumps {kinds}, "
            f"{row['camera']}; {row['slow_motion']}, {time.perf_counter() - started:.0f} s")
    session.write_table(pd.DataFrame(rows + excluded_rows(), columns=MANIFEST_COLUMNS), MANIFEST)
    session.write_table(pd.DataFrame(table, columns=JUMP_COLUMNS), JUMPS_CSV)
    write_boundary_page(rows, analysed)
    log(f"{SHEET.relative_to(ROOT) / 'boundaries.html'}")


# ---------------------------------------------------------------- candidates

def stride_for(fps):
    """Frames between samples, for the session's rate: 2 at 25 or 30 fps, 4 at 60 fps."""
    return max(1, round(fps / SCAN_RATE))


def inside_stretch(rows, start, end, fps, cuts=()):
    """Candidates with a release inside the usable stretch, their windows clipped to it, marked if a cut falls in the window."""
    first, last, cuts, kept = math.ceil(start * fps), math.floor(end * fps), np.asarray(cuts, int), []
    for row in rows:
        if first <= row["release_frame"] <= last:
            low, high = max(row["window_start"], first), min(row["window_end"], last)
            kept.append({**row, "window_start": low, "window_end": high, "crosses_cut": "Y" if ((cuts > low) & (cuts <= high)).any() else "N"})
    return kept


def load_review():
    return pd.read_csv(REVIEW_CSV, dtype={column: "string" for column in session.OWNER_COLUMNS})


def candidates():
    """Scan each video, resuming from its cache, and write the review table. Rows and the owner's columns already there stay."""
    jump_table, rows = pd.read_csv(JUMPS_CSV), []
    for video in videos().itertuples():
        started = time.perf_counter()
        frames, _, detections, fps = shot_detect.scan_video(video_of(video.recording), stride=stride_for(video.fps), cache_root=SCAN, log=lambda m: log(m.split(": ", 1)[-1]))
        cuts = jump_table[(jump_table.recording == video.recording) & (jump_table.kind == "cut")].frame
        found = session.shot_rows(session.track_shots(frames, detections, fps), video.recording, fps, video.frames, phone="online")
        kept = inside_stretch(found, video.usable_start_s, video.usable_end_s, fps, cuts)
        rows += kept
        log(f"{video.recording}: {len(kept)} candidates in the usable stretch, of {len(found)}, {time.perf_counter() - started:.0f} s")
    new = pd.DataFrame(rows, columns=session.SHOT_COLUMNS + ["crosses_cut"])
    review = session.merge_review(load_review() if REVIEW_CSV.is_file() else None, new)
    session.write_table(review, REVIEW_CSV)
    log(f"{len(review)} rows in {REVIEW_CSV.relative_to(ROOT)}")


# ---------------------------------------------------------------- poses

def pose_file(shot_id, model="accurate"):
    return POSES / model / f"{shot_id}.npz"


def write_pose_index():
    """One row per saved window: what the later evaluation can check without reading the files."""
    rows = []
    for path in sorted(POSES.glob("*/*.npz")):
        data = np.load(path)
        rows.append({"shot_id": path.stem, "model": path.parent.name, "frames": len(data["frames"]), "frames_with_people": int((data["counts"] > 0).sum()),
                     "people_per_frame": round(float(data["counts"].mean()), 2), "sha256": digest(path)})
    session.write_table(pd.DataFrame(rows, columns=["shot_id", "model", "frames", "frames_with_people", "people_per_frame", "sha256"]), POSES_CSV)
    return rows


def extract_poses(names=tuple(session.POSE_MODELS)):
    """Poses of every candidate window, one video read per model and recording. Saved windows are skipped."""
    review = load_review()
    for name in names:
        model, (_, imgsz), folder = None, session.POSE_MODELS[name], POSES / name
        folder.mkdir(parents=True, exist_ok=True)
        for recording, table in review.groupby("recording", sort=False):
            windows = {s.shot_id: (int(s.window_start), int(s.window_end)) for s in table.itertuples() if not (folder / f"{s.shot_id}.npz").exists()}
            if not windows:
                continue
            model, started, timings = model or session.load_pose_model(name), time.perf_counter(), []
            extract.run_windows(model, video_of(recording), windows, "cuda:0",
                                lambda key, frames, detections, thumbs, scale: session.save_window(folder / f"{key}.npz", frames, detections), timings, imgsz)
            log(f"{name}, {recording}: {len(windows)} windows, {sum(n for _, n in timings)} frames, {time.perf_counter() - started:.0f} s")
    return write_pose_index()


# ---------------------------------------------------------------- the ball, as a labelling aid

def rise_speed(track, release_frame, fps, side):
    """The fastest rise of the shooting wrist near release, in box heights a second."""
    wrist = session.ARMS[side][2]
    near = np.abs(track["frames"] - release_frame) / fps <= RISE_SPAN_S
    seen = near & (track["keypoints"][:, wrist, 2] >= session.MIN_JOINT_CONF)
    if seen.sum() < 2:
        return 0.0
    heights = track["boxes"][seen, 3] - track["boxes"][seen, 1]
    return float(np.max(-np.diff(track["keypoints"][seen, wrist, 1] / np.median(heights)) / np.diff(track["frames"][seen] / fps)))


def slow_hints(speeds):
    """Y for a wrist far slower than the video's own median, which may mean a replay in slow motion. A hint for labelling only."""
    speeds = np.asarray(speeds, float)
    moving = speeds[speeds > 0]
    limit = SLOW_SHARE * np.median(moving) if len(moving) else 0.0
    return ["Y" if 0 < speed < limit else "N" for speed in speeds]


def sort_videos(review):
    """The session's order inside each video, with videos one after the other."""
    parts, offset = [], 0
    for _, table in review.groupby("recording", sort=False):
        part = session.sort_review(table)
        parts.append(part.assign(review_order=part.review_order + offset))
        offset += len(part)
    return pd.concat(parts, ignore_index=True)


def order_review():
    """Run the ball detector where needed, apply the session's rule, and sort the review table."""
    review = load_review().drop(columns=session.BALL_COLUMNS + SPEED_COLUMNS, errors="ignore")
    model, found = None, {}
    for video in videos().itertuples():
        table, started = review[review.recording == video.recording], time.perf_counter()
        if not len(table):
            continue
        if not (BALLS / f"{video.recording}.npz").is_file():
            model = model or extract.load_model(session.BALL_MODEL)
        balls = session.load_balls(session.detect_balls(video.recording, session.ball_frames(table, video.fps, video.frames), model, video=video_of(video.recording), folder=BALLS))
        tracks, speeds = {}, {}
        for shot in table.itertuples():
            frames, detections = load_window(pose_file(shot.shot_id))
            tracks[shot.shot_id] = person_track(frames.astype(float), detections, [shot.x1, shot.y1, shot.x2, shot.y2], shot.release_frame, gap_frames(video.fps))
            track = tracks[shot.shot_id]
            speeds[shot.shot_id] = rise_speed(track, shot.release_frame, video.fps, shot.side) if track is not None else 0.0
        merged, hints = session.merged_into(table.to_dict("records"), tracks), dict(zip(speeds, slow_hints(list(speeds.values()))))
        for shot in table.itertuples():
            track = tracks[shot.shot_id]
            near, rises, score = session.ball_check(track, shot.release_frame, video.fps, balls) if track is not None else (False, False, 0.0)
            likeness = session.shot_likeness(track, shot.release_frame, video.fps, shot.side) if track is not None else 0.0
            found[shot.shot_id] = {"ball_near": "Y" if near else "N", "ball_rises": "Y" if rises else "N", "ball_conf": round(score, 3), "ball_attempt": "Y" if near and rises else "N",
                                   "shot_likeness": round(likeness, 3), "merged_into": merged.get(shot.shot_id), "review_order": 0,
                                   "rise_speed": round(speeds[shot.shot_id], 2), "slow_hint": hints[shot.shot_id]}
        log(f"{video.recording}: {sum(row['ball_attempt'] == 'Y' for row in (found[s] for s in table.shot_id))} of {len(table)} Y, {len(merged)} merged, "
            f"{list(hints.values()).count('Y')} slow hints, {len(balls)} frames with a ball, {time.perf_counter() - started:.0f} s")
    added = pd.DataFrame([found[shot_id] for shot_id in review.shot_id])
    session.write_table(sort_videos(pd.concat([review, added], axis=1)), REVIEW_CSV)


# ---------------------------------------------------------------- the sheet

def summary(review, table):
    """A row per video for the owner."""
    rows = []
    for video in table.itertuples():
        shots = review[review.recording == video.recording]
        attempts, rises = shots.ball_attempt == "Y", (shots.ball_attempt != "Y") & (shots.ball_rises == "Y")
        rows.append({"video": video.recording, "length": session.clock(video.duration_s), "fps": video.fps, "resolution": video.resolution,
                     "usable": f"{session.clock(video.usable_start_s)} to {session.clock(video.usable_end_s)}", "candidates": len(shots),
                     "ball Y": int(attempts.sum()), "rises only": int(rises.sum()), "merged": int(shots.merged_into.notna().sum()),
                     "crosses a cut": int((shots.crosses_cut == "Y").sum()), "slow hints": int((shots.slow_hint == "Y").sum())})
    return pd.DataFrame(rows)


def write_sheet():
    """Strips and one page in the review order, a section per video. A labelling aid: Y and N are not results."""
    review, table, parts = load_review(), videos(), []
    head = summary(review, table)
    parts.append(head.to_html(index=False, border=0))
    for video in table.itertuples():
        shots = review[review.recording == video.recording]
        session.write_strips(shots, video_of(video.recording), video.fps, video.frames, SHEET / "strips")
        attempts, rises = shots.ball_attempt == "Y", (shots.ball_attempt != "Y") & (shots.ball_rises == "Y")
        parts.append(f"<h2>{html.escape(video.recording)}</h2>")
        for title, chosen in (("ball attempts", attempts), ("ball rises only", rises), ("no ball attempt found", ~attempts & ~rises)):
            rows = "".join(session.strip_row(shot) for shot in shots[chosen].itertuples())
            parts.append(f"<h3>{title} ({int(chosen.sum())})</h3><table><tr><th>Order</th><th>Shot</th><th>Load, release, follow-through</th></tr>{rows}</table>")
        log(f"{video.recording}: sheet done")
    (SHEET / "labelling.html").write_text(session.page("Online videos: labelling order", "<p>This order is only an aid. N doesn't mean no shot, and nothing was removed.</p>" + "".join(parts)), encoding="utf-8")
    print(head.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["register", "candidates", "poses", "ball", "sheet"])
    parser.add_argument("--models", nargs="+", default=list(session.POSE_MODELS), choices=list(session.POSE_MODELS))
    args = parser.parse_args()
    if args.command == "register":
        register()
    elif args.command == "candidates":
        candidates()
    elif args.command == "poses":
        extract_poses(tuple(args.models))
    elif args.command == "ball":
        order_review()
    else:
        write_sheet()


if __name__ == "__main__":
    main()
