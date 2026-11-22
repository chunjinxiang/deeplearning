"""Post-M3 task, part B: M3 for pose display only. Scoring stays stock Accurate, then V1 upper, unchanged.

- ``clip``: a side-by-side clip of one old own-footage clip (the replay test's adaptation clip, never the 6 Nov session, an online video or a
  reserved clip): stock Accurate's skeleton on the left and M3's on the right, on the same frames at 1280 px, with a caption bar. Heads are
  blurred. x264 at CRF 20, plus one still frame, both saved outside the repository (``COURTVISION_DATA``, default ~/courtvision_data).
- ``check``: the scores are the same bytes with and without M3 drawing. One old own group's profile (its first 10 usable shots, minus B2's
  outliers); its first 5 later shots where the engine finds a release, fed from their saved stock Accurate detections, once alone and once
  with M3's saved detections of the same shot (task 12c's extraction) as the display. Wall-clock fields aren't compared.
- ``fps``: speed of stock Accurate alone against stock Accurate + M3 display through ``Engine.process``, at the live dashboard's settings
  (yolo11m-pose, conf 0.25, PyTorch on CUDA, 1280 px with form feedback and 640 for its preview) on 1280x720 frames of the same old clip.

Results of ``check`` and ``fps`` go in data/pose/m3_display.json. Usage: python -m app.pose.m3_display clip | check | fps
"""
import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from app.pose import engine, live_demo
from courtvision.pose import datasets, distill, extract, live, score_diagnosis, shot_detect

ROOT = extract.ROOT
RESULTS_JSON = ROOT / "data/pose/m3_display.json"
OUT = Path(os.environ.get("COURTVISION_DATA", Path.home() / "courtvision_data")) / "m3_display"
CLIP = ROOT / "videos/practice_session_02_camera_a_first_180s_cfr30.mp4"        # old own adaptation footage (the replay test's clip)
CAPTION = "M3: outdoor-court PCK 0.94 vs 0.79 stock; COCO AP 0.381 vs 0.384"
SEGMENT_S, LEAD_S = 10.0, 3.0         # the clip: 3 s before a labelled shot's start, 10 s in all
HALF = (960, 540)                     # each side of the clip
CRF = 20
M3_KEYPOINTS = distill.OUT / "own_keypoints" / "m3-1280"
CHECK_GROUP, CHECK_SHOTS = "02 red", 5
FPS_SETTINGS = (1280, 640)            # the dashboard: 1280 px with form or court feedback, 640 for its preview
FPS_FRAME, FPS_WARMUP, FPS_TIMED, FPS_START_S = (1280, 720), 20, 300, 30.0


def log(message):
    print(message, flush=True)


def update(key, value):
    results = json.loads(RESULTS_JSON.read_text(encoding="utf-8")) if RESULTS_JSON.is_file() else {}
    results[key] = value
    RESULTS_JSON.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8", newline="\n")


# ---------------------------------------------------------------- side-by-side clip

def segment():
    """(first frame, frame count, fps) of the clip segment: the first labelled shot at least LEAD_S into the clip."""
    capture = cv2.VideoCapture(str(CLIP))
    fps, total = capture.get(cv2.CAP_PROP_FPS), int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    index = shot_detect.load_shot_index()
    starts = sorted(index[index.video_id == CLIP.name].start_frame)
    first = int(next(start for start in starts if start >= LEAD_S * fps) - LEAD_S * fps)
    return first, min(int(SEGMENT_S * fps), total - first), fps


def side(frame, found, title):
    """One half: the frame scaled to HALF with every person found drawn, and a title."""
    scale = HALF[0] / frame.shape[1]
    image = cv2.resize(frame, HALF, interpolation=cv2.INTER_AREA)
    for keypoints in found[1]:
        live_demo.draw_person(image, keypoints, scale, "shooter")
    live_demo.panel(image, 0, 0, HALF[0], 40)
    live_demo.put(image, title, (14, 28), 0.75, live_demo.TEXT, 2)
    return image


def caption_bar(width):
    bar = np.full((60, width, 3), live_demo.PANEL, np.uint8)
    live_demo.put(bar, CAPTION, (20, 40), 0.9, live_demo.TEXT, 2)
    return bar


def render_clip():
    """Stock Accurate (left) and M3 (right) on the same frames, heads blurred, as an x264 MP4 and one still PNG."""
    from tools import make_gifs
    stock, m3 = engine.make_detectors("m3", device="cuda")
    blurrer = make_gifs.blur_model()
    first, count, fps = segment()
    OUT.mkdir(parents=True, exist_ok=True)
    video, still = OUT / "m3_vs_stock_side_by_side.mp4", OUT / "m3_vs_stock_still.png"
    size = (2 * HALF[0], HALF[1] + 60)
    encoder = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}", "-r", f"{fps}",
                                "-i", "-", "-c:v", "libx264", "-crf", str(CRF), "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)],
                               stdin=subprocess.PIPE)
    capture = cv2.VideoCapture(str(CLIP))
    capture.set(cv2.CAP_PROP_POS_FRAMES, first)
    bar, still_at, people = caption_bar(size[0]), count // 2, []
    for i in range(count):
        ok, frame = capture.read()
        if not ok:
            break
        found_stock, found_m3 = stock(frame), m3(frame)
        shown = make_gifs.hide_faces(frame, blurrer, found_stock, found_m3)
        image = np.vstack([np.hstack([side(shown, found_stock, "Stock Accurate (yolo11m-pose)"), side(shown, found_m3, "M3 (fine-tuned yolo11m-pose)")]), bar])
        encoder.stdin.write(image.tobytes())
        people.append((len(found_stock[0]), len(found_m3[0])))
        if i == still_at:
            cv2.imwrite(str(still), image)
    capture.release()
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError("ffmpeg failed")
    log(f"clip: {CLIP.name} frames {first}-{first + len(people) - 1} at {fps:.0f} fps; people per frame, stock {np.mean([p[0] for p in people]):.2f}, "
        f"M3 {np.mean([p[1] for p in people]):.2f}; saved outside the repository: {video.name}, {still.name}")


# ---------------------------------------------------------------- the scores don't change

class Shown:
    """The display model for ``Engine``: its detections are passed to ``update`` from saved files."""
    choice = "m3"


def shot_frames(path):
    """{frame: (boxes [n, 4], keypoints [n, 17, 3], time)} of a saved shot file: the shooter and, where found, the runner-up."""
    data = np.load(path)
    out = {}
    for i, frame in enumerate(data["frame_indices"]):
        boxes, keypoints = [data["boxes"][i]], [data["keypoints"][i]]
        if np.isfinite(data["runner_up_boxes"][i]).all():
            boxes.append(data["runner_up_boxes"][i])
            keypoints.append(data["runner_up_keypoints"][i])
        found = [k for k, b in zip(keypoints, boxes) if np.isfinite(b).all()]
        out[int(frame)] = (np.array([b for b in boxes if np.isfinite(b).all()]).reshape(-1, 4), np.array(found).reshape(-1, 17, 3), float(data["times"][i]))
    return out


def run_shot(profile, stock, shown=None):
    """Scored events, the card's map, and how far the drawn shooter is from the tracked one (pixels, mean), for one saved shot."""
    with tempfile.TemporaryDirectory() as folder:
        eng = engine.Engine(store=engine.ProfileStore(folder), device="cuda", display_detector=Shown() if shown is not None else None)
        eng.set_profile(profile)
        events, moved = [], []
        for frame, (boxes, keypoints, t) in sorted(stock.items()):
            display = (shown[frame][0], shown[frame][1]) if shown is not None and frame in shown else ((np.zeros((0, 4)), np.zeros((0, 17, 3))) if shown is not None else None)
            result = eng.update(t, boxes, keypoints, display=display)
            events += result.events
            for track in result.overlay["tracks"]:
                if track.get("pose_source") == "m3" and track["id"] == result.overlay["shooter"]:
                    tracked = eng.tracker.tracks[track["id"]].keypoints[-1]
                    seen = (tracked[:, 2] >= 0.3) & (track["keypoints"][:, 2] >= 0.3)
                    moved.append(float(np.linalg.norm(tracked[seen, :2] - track["keypoints"][seen, :2], axis=1).mean()) if seen.any() else np.nan)
        return [e for e in events if e["type"] == "shot_scored"], (None if eng.card is None else eng.card["map"]), moved


def scored_bytes(event):
    kept = {key: value for key, value in event.items() if key not in ("latency_s", "compute_ms")}
    return json.dumps(kept, sort_keys=True, default=lambda value: np.asarray(value).tolist()).encode()


def run_check():
    sequences, table = score_diagnosis.own_shots()
    group = next(rows for key, rows in score_diagnosis.players(table).items() if score_diagnosis.group_name(key) == CHECK_GROUP)
    x = sequences[group.row.to_numpy()]
    kept = np.setdiff1d(np.arange(score_diagnosis.ENROLLED), live.flag_outliers(live.final_b2(), x[:score_diagnosis.ENROLLED])["flagged"])
    hand = datasets.KNOWN_HAND[group.player.iloc[0]]
    profile = engine.Profile(CHECK_GROUP, hand, x[kept])
    rows = []
    for uid in group.shot_uid.tolist()[score_diagnosis.ENROLLED:]:
        stock, shown = shot_frames(datasets.KEYPOINTS / f"{uid}.npz"), shot_frames(M3_KEYPOINTS / f"{uid}.npz")
        alone, alone_map, _ = run_shot(profile, stock)
        if not alone:
            continue
        drawn, drawn_map, moved = run_shot(profile, stock, shown)
        same = [scored_bytes(a) for a in alone] == [scored_bytes(d) for d in drawn] and alone_map.tobytes() == drawn_map.tobytes()
        rows.append({"shot_uid": uid, "scores": [float(e["score"]) for e in alone], "identical_bytes": bool(same),
                     "frames_drawn_by_m3": len(moved), "drawn_minus_tracked_px_mean": float(np.nanmean(moved)) if moved else None})
        log(f"{uid}: score {rows[-1]['scores']}, identical bytes {same}, M3 drew the shooter on {len(moved)} frames")
        if len(rows) == CHECK_SHOTS:
            break
    update("check", {"group": CHECK_GROUP, "enrolment_shots": int(len(kept)), "scorer": "v1-upper (frozen fit and mapping)", "shots": rows,
                     "all_identical": all(row["identical_bytes"] for row in rows),
                     "compared": "every field of each shot_scored event except latency_s and compute_ms (wall clock), and the card's deviation map"})


# ---------------------------------------------------------------- speed

def fps_frames():
    capture = cv2.VideoCapture(str(CLIP))
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(FPS_START_S * capture.get(cv2.CAP_PROP_FPS)))
    frames = []
    while len(frames) < FPS_WARMUP + FPS_TIMED:
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError("the clip ended early")
        frames.append(cv2.resize(frame, FPS_FRAME, interpolation=cv2.INTER_AREA))
    capture.release()
    return frames


def time_engine(frames, detector, display):
    with tempfile.TemporaryDirectory() as folder:
        eng = engine.Engine(detector=detector, store=engine.ProfileStore(folder), display_detector=display)
        times = []
        for i, frame in enumerate(frames):
            tic = time.perf_counter()
            eng.process(frame, i / 30.0)
            if i >= FPS_WARMUP:
                times.append(time.perf_counter() - tic)
    times = np.array(times)
    return {"fps": float(len(times) / times.sum()), "ms_per_frame_mean": float(1000 * times.mean()), "ms_per_frame_p95": float(1000 * np.percentile(times, 95))}


def run_fps():
    import torch
    frames, rows = fps_frames(), []
    for imgsz in FPS_SETTINGS:
        stock, m3 = engine.make_detectors("m3", device="cuda", imgsz=imgsz)
        for label, display in (("stock Accurate", None), ("stock Accurate + M3 display", m3)):
            rows.append({"imgsz": imgsz, "setup": label, **time_engine(frames, stock, display)})
            log(f"{imgsz} px, {label}: {rows[-1]['fps']:.1f} fps, {rows[-1]['ms_per_frame_mean']:.1f} ms per frame")
    update("fps", {"settings": f"yolo11m-pose and M3, conf {extract.DETECTION_CONF}, PyTorch on CUDA, frames {FPS_FRAME[0]}x{FPS_FRAME[1]} "
                               f"from {CLIP.name}; {FPS_WARMUP} warm-up and {FPS_TIMED} timed frames of Engine.process (no profile)",
                   "gpu": torch.cuda.get_device_name(0), "rows": rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["clip", "check", "fps"])
    {"clip": render_clip, "check": run_check, "fps": run_fps}[parser.parse_args().command]()


if __name__ == "__main__":
    main()
