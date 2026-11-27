"""Own-footage 2D pose extraction with shooter tracking.

YOLO11-pose (pretrained, frozen; not trained by us) runs on frames [start_frame - 60,
end_frame + 15] of every shot in data/pose/shot_index.csv. People are linked across frames by box
IoU. The shooter is the track whose wrists rise highest above its own shoulders during the
labelled shot window; the runner-up track is kept too, and the shot is flagged as ambiguous when
the two are close.

Outputs (outputs/pose/ is git-ignored; data/pose/ files are small and committed):
- outputs/pose/own_keypoints/<shot_uid>.npz: frame_indices, times (s), keypoints [T, 17, 3]
  (x, y, confidence in original pixels, NaN where the shooter is not found), boxes [T, 4],
  runner_up_keypoints, runner_up_boxes, model, quality (JSON).
- outputs/pose/own_keypoints/<shot_uid>_peak.jpg: skeleton at the frame of highest wrist.
- data/pose/own_pose_quality.csv: one quality row per shot.

Usage: python -m courtvision.pose.extract compare | extract | sheet
"""
import argparse
import json
import os
import time
import urllib.request
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from courtvision.pose.shot_index import digest, load_shot_index

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/pose/own_keypoints"
QUALITY_CSV = ROOT / "data/pose/own_pose_quality.csv"
COMPARISON_CSV = ROOT / "data/pose/own_pose_model_comparison.csv"
PILOT_SHOTS = ROOT / "data/pose/stage1_shots.json"
MODELS = {
    "yolo11n-pose": "869e83fcdffdc7371fa4e34cd8e51c838cc729571d1635e5141e3075e9319dc0",   # live demo "Lite"
    "yolo11s-pose": "1060bda4a27012060eca246f9b2adeea22eabb045a1e58f8d229be29b7ebc2ba",
    "yolo11m-pose": "29b17eaf3a3117cbea906090dbedf9159f7c6a49db58ec8b99ed2dfde1cf6eb2",
    "yolo11x-pose": "013c43543b0751b8918486ba96e01ee44a59040683a07f96cc22bcc2cb7785f8",   # task 12 teacher
    "yolo11x": "7bc158aa95c0ebfdd87f70f01653c1131b93e92522dbe15c228bcd742e773a24",        # COCO detector, 6 Nov labelling aid
}
DEFAULT_MODEL = "yolo11m-pose"

BEFORE, AFTER = 60, 15        # extra frames around each labelled shot window (2 s pre-roll)
QUALITY_BEFORE = 30           # quality is measured on [start - 30, end + 15]; the longer pre-roll
                             # only adds data and must not count against a shot
IMGSZ, DETECTION_CONF, BATCH = 1280, 0.25, 16
JOINT_CONF = 0.3              # joints below this are not used for geometry
VISIBLE_CONF = 0.5            # "visible" joint for quality numbers
IOU_THRESHOLD, MAX_GAP = 0.3, 5
JUMP_HEIGHTS = 0.5            # box centre moving more than this many box heights is a jump
MIN_FOUND, MIN_ARM_CONF = 0.8, 0.5
MIN_TRACK_LENGTH = 0.5       # candidates must be tracked for half the labelled shot's length;
                             # this rejects short false detections (e.g. a 'person' in the hoop)
AMBIGUITY_MARGIN = json.loads((ROOT / "configs/pipeline.json").read_text())["shooter"]["ambiguity_margin_heights"]
THUMB_SIDE = 1280             # frames kept in memory for colour and review images

SHOULDER, ELBOW, WRIST, HIP = (5, 6), (7, 8), (9, 10), (11, 12)   # (left, right) COCO indices
BODY = list(range(5, 17))
EDGES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
         (11, 13), (13, 15), (12, 14), (14, 16)]


# ---------------------------------------------------------------- geometry and tracking

def nanmax(values, axis=None):
    """np.nanmax without the warning for all-NaN rows (frames where nobody was seen)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmax(values, axis=axis)


def clamp_window(start, end, n_frames, before=BEFORE, after=AFTER):
    """Extraction window around a labelled shot, clamped to the video."""
    return max(0, start - before), min(n_frames - 1, end + after)


def box_iou(a, b):
    """IoU between boxes a [N, 4] and b [M, 4] (x1, y1, x2, y2) -> [N, M]."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def track_people(frames, detections, iou_threshold=IOU_THRESHOLD, max_gap=MAX_GAP):
    """Link per-frame detections into tracks by greedy box IoU.

    frames: frame indices in order. detections: per frame, (boxes [N, 4], keypoints [N, 17, 3]).
    A track can skip up to max_gap frames. Returns a list of dicts with arrays
    frames [K], boxes [K, 4], keypoints [K, 17, 3].
    """
    tracks = []
    for frame, (boxes, keypoints) in zip(frames, detections):
        active = [t for t in tracks if frame - t["frames"][-1] <= max_gap + 1]
        taken_tracks, taken_boxes = set(), set()
        if active and len(boxes):
            iou = box_iou(boxes, [t["boxes"][-1] for t in active])
            for d, t in sorted(np.ndindex(iou.shape), key=lambda p: -iou[p]):
                if iou[d, t] < iou_threshold:
                    break
                if d in taken_boxes or t in taken_tracks:
                    continue
                taken_boxes.add(d)
                taken_tracks.add(t)
                for key, value in (("frames", frame), ("boxes", boxes[d]), ("keypoints", keypoints[d])):
                    active[t][key].append(value)
        for d in range(len(boxes)):
            if d not in taken_boxes:
                tracks.append({"frames": [frame], "boxes": [boxes[d]], "keypoints": [keypoints[d]]})
    return [{key: np.asarray(value, float) for key, value in t.items()} for t in tracks]


def wrist_rise(keypoints, boxes, min_conf=JOINT_CONF):
    """Height of each wrist above its own shoulder, in box heights: [K, 2] (left, right), NaN if unseen."""
    keypoints, boxes = np.asarray(keypoints, float), np.asarray(boxes, float)
    height = (boxes[:, 3] - boxes[:, 1])[:, None]
    shoulder, wrist = keypoints[:, list(SHOULDER)], keypoints[:, list(WRIST)]
    seen = (shoulder[..., 2] >= min_conf) & (wrist[..., 2] >= min_conf)
    rise = (shoulder[..., 1] - wrist[..., 1]) / height     # image y points down
    return np.where(seen, rise, np.nan)


def select_shooter(tracks, shot_start, shot_end, margin=AMBIGUITY_MARGIN, min_length=MIN_TRACK_LENGTH):
    """Pick the shooter and runner-up among tracks, using the labelled shot window only.

    A track competes if it lasts at least min_length x the labelled window (anywhere in the
    extraction window, so a shooter briefly hidden by another player still counts) and has a
    shoulder and wrist in at least 3 labelled frames.
    """
    needed = min_length * (shot_end - shot_start + 1)
    scores = []
    for track in tracks:
        inside = (track["frames"] >= shot_start) & (track["frames"] <= shot_end)
        rise = wrist_rise(track["keypoints"][inside], track["boxes"][inside])
        valid = np.isfinite(rise).any(axis=1)
        long_enough = len(track["frames"]) >= needed and valid.sum() >= 3
        scores.append(float(nanmax(rise)) if long_enough else -np.inf)
    order = [int(i) for i in np.argsort(scores)[::-1] if np.isfinite(scores[i])]
    shooter = order[0] if order else None
    runner_up = order[1] if len(order) > 1 else None
    best = scores[shooter] if shooter is not None else None
    second = scores[runner_up] if runner_up is not None else None
    if shooter is None:
        reason = "no person with visible shoulders and wrists"
    elif best <= 0:
        reason = "no wrist rose above its shoulder"
    elif second is not None and best - second < margin:
        reason = f"runner-up within {margin} box heights"
    else:
        reason = ""
    return {"shooter": shooter, "runner_up": runner_up, "shooter_score": best,
            "runner_up_score": second, "ambiguous": bool(reason), "reason": reason}


def count_jumps(boxes, threshold=JUMP_HEIGHTS):
    """Consecutive track entries whose box centre moves more than threshold box heights."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    if len(boxes) < 2:
        return 0
    centres = (boxes[:, :2] + boxes[:, 2:]) / 2
    heights = boxes[:, 3] - boxes[:, 1]
    moved = np.linalg.norm(np.diff(centres, axis=0), axis=1)
    return int((moved > threshold * (heights[1:] + heights[:-1]) / 2).sum())


def torso_box(keypoints, shrink=0.1, min_conf=JOINT_CONF):
    """Box between the shoulders and hips, shrunk on each side; None if a corner joint is unseen."""
    corners = keypoints[list(SHOULDER) + list(HIP)]
    if (corners[:, 2] < min_conf).any() or not np.isfinite(corners).all():
        return None
    x1, x2 = corners[:, 0].min(), corners[:, 0].max()
    y1, y2 = corners[:2, 1].min(), corners[2:, 1].max()
    dx, dy = (x2 - x1) * shrink, (y2 - y1) * shrink
    box = np.array([x1 + dx, y1 + dy, x2 - dx, y2 - dy]).round().astype(int)
    return box if box[2] > box[0] and box[3] > box[1] else None


def torso_hsv(images, keypoints):
    """Shirt colour over several frames, in OpenCV HSV ranges (H 0-179, S and V 0-255).

    S and V are medians. Hue is circular (red sits at both 0 and 179), so H is the circular
    mean of the hue angles instead of a plain median. Returns (h, s, v) or None.
    """
    pixels = []
    for image, points in zip(images, keypoints):
        box = torso_box(points)
        if box is None:
            continue
        x1, y1, x2, y2 = np.clip(box, 0, [image.shape[1], image.shape[0]] * 2)
        if x2 > x1 and y2 > y1:
            pixels.append(cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2HSV).reshape(-1, 3))
    if not pixels:
        return None
    hsv = np.concatenate(pixels).astype(float)
    angle = hsv[:, 0] * np.pi / 90
    hue = (np.degrees(np.arctan2(np.sin(angle).mean(), np.cos(angle).mean())) / 2) % 180
    return float(hue), float(np.median(hsv[:, 1])), float(np.median(hsv[:, 2]))


def shot_quality(window_frames, shooter, choice, core=None):
    """Quality numbers for one shot; shooter is a track dict or None.

    core: optional (first, last) frame range the numbers are measured on (default: the whole window).
    """
    if core is not None:
        window_frames = [f for f in window_frames if core[0] <= f <= core[1]]
        if shooter is not None:
            keep = (shooter["frames"] >= core[0]) & (shooter["frames"] <= core[1])
            shooter = {key: value[keep] for key, value in shooter.items()} if keep.any() else None
            if shooter is None:
                choice = {**choice, "reason": "shooter not seen in the core window"}
    quality = {"n_frames": len(window_frames), "shooter_found_fraction": 0.0, "shooting_side": None,
               "arm_conf": np.nan, "hip_conf": np.nan, "track_jumps": 0,
               "shooter_score": choice["shooter_score"], "runner_up_score": choice["runner_up_score"],
               "ambiguous": choice["ambiguous"], "ambiguity_reason": choice["reason"]}
    if shooter is not None:
        rise = wrist_rise(shooter["keypoints"], shooter["boxes"])
        side = int(np.nanargmax(nanmax(rise, axis=0))) if np.isfinite(rise).any() else 1
        conf = shooter["keypoints"][..., 2]
        quality.update(
            shooter_found_fraction=len(shooter["frames"]) / len(window_frames),
            shooting_side=("left", "right")[side],
            arm_conf=float(conf[:, [SHOULDER[side], ELBOW[side], WRIST[side]]].mean()),
            hip_conf=float(conf[:, list(HIP)].mean()),
            track_jumps=count_jumps(shooter["boxes"]))
    problems = []
    if shooter is None:
        problems.append(choice["reason"])
    else:
        if quality["shooter_found_fraction"] < MIN_FOUND:
            problems.append(f"shooter found in {quality['shooter_found_fraction']:.0%} of frames")
        if quality["arm_conf"] < MIN_ARM_CONF:
            problems.append(f"shooting-arm confidence {quality['arm_conf']:.2f}")
    quality["status"] = "failed" if problems else "ambiguous" if choice["ambiguous"] else "ok"
    quality["reason"] = "; ".join(problems) or choice["reason"]
    return quality


def dense(track, frames):
    """Track arrays spread over all window frames, NaN where the track is absent."""
    keypoints = np.full((len(frames), 17, 3), np.nan)
    boxes = np.full((len(frames), 4), np.nan)
    if track is not None:
        position = {f: i for i, f in enumerate(frames)}
        rows = [position[int(f)] for f in track["frames"]]
        keypoints[rows], boxes[rows] = track["keypoints"], track["boxes"]
    return keypoints, boxes


# ---------------------------------------------------------------- model and video

def load_model(name):
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
    from ultralytics import YOLO
    weights = ROOT / f".cache/models/{name}.pt"
    if not weights.is_file():
        weights.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://github.com/ultralytics/assets/releases/download/v8.3.0/{name}.pt"
        urllib.request.urlretrieve(url, weights.with_suffix(".part"))
        weights.with_suffix(".part").replace(weights)
    if digest(weights) != MODELS[name]:
        raise ValueError(f"{weights} does not match the recorded sha256.")
    return YOLO(str(weights))


def load_weights(path):
    """A YOLO model from any weights file, such as a fine-tuned student."""
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
    from ultralytics import YOLO
    return YOLO(str(path))


def detect(model, images, device, imgsz=IMGSZ):
    """Run pose on a batch; returns per image (boxes [N, 4], keypoints [N, 17, 3]) in pixels."""
    results = model.predict(images, imgsz=imgsz, conf=DETECTION_CONF, device=device, verbose=False)
    out = []
    for r in results:
        boxes = r.boxes.xyxy.cpu().numpy() if len(r.boxes) else np.zeros((0, 4))
        keypoints = r.keypoints.data.cpu().numpy() if len(r.boxes) else np.zeros((0, 17, 3))
        out.append((boxes.astype(float), keypoints.astype(float)))
    return out


def run_windows(model, video, windows, device, on_window, timings=None, imgsz=IMGSZ, batch_size=BATCH):
    """Decode a video once, run pose on every frame inside any window, and call
    on_window(key, frames, detections, thumbs, scale) as soon as each window is complete.

    windows: {key: (first_frame, last_frame)}. Frames are read sequentially (no seeking), so
    frame indices match the zero-based frames used by the labels.
    """
    capture = cv2.VideoCapture(str(video))
    width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
    scale = min(1.0, THUMB_SIDE / max(width, capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    pending = dict(sorted(windows.items(), key=lambda item: item[1]))
    last_needed = max(end for _, end in pending.values())
    store, batch = {}, []

    def flush():
        if not batch:
            return
        started = time.perf_counter()
        results = detect(model, [image for _, image in batch], device, imgsz)
        if timings is not None:
            timings.append((time.perf_counter() - started, len(batch)))
        for (frame, image), result in zip(batch, results):
            thumb = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
            store[frame] = (result, thumb)
        done = batch[-1][0]
        batch.clear()
        for key, (first, last) in list(pending.items()):
            if last <= done:
                frames = list(range(first, last + 1))
                on_window(key, frames, [store[f][0] for f in frames], [store[f][1] for f in frames], scale)
                del pending[key]
        keep = min((first for first, _ in pending.values()), default=done + 1)
        for frame in [f for f in store if f < keep]:
            del store[frame]

    frame = 0
    while frame <= last_needed:
        if not any(first <= frame <= last for first, last in pending.values()):
            if not capture.grab():
                break
        else:
            ok, image = capture.read()
            if not ok:
                break
            batch.append((frame, image))
            if len(batch) == batch_size:
                flush()
        frame += 1
    flush()
    capture.release()
    if pending:
        raise RuntimeError(f"{video}: video ended before windows {list(pending)} were complete.")


def draw_peak(thumb, keypoints, box, scale, runner_box=None, label=""):
    """Skeleton on the shooter, cropped around them, as a 400x400 review tile."""
    image = thumb.copy()
    points = keypoints.copy()
    points[:, :2] *= scale
    if runner_box is not None and np.isfinite(runner_box).all():
        x1, y1, x2, y2 = (runner_box * scale).astype(int)
        cv2.rectangle(image, (x1, y1), (x2, y2), (160, 160, 160), 2)
    for a, b in EDGES:
        if points[a, 2] >= JOINT_CONF and points[b, 2] >= JOINT_CONF:
            colour = (235, 200, 40) if a % 2 else (40, 140, 255)
            cv2.line(image, tuple(points[a, :2].astype(int)), tuple(points[b, :2].astype(int)), colour, 2, cv2.LINE_AA)
    for j in BODY:
        if points[j, 2] >= JOINT_CONF:
            cv2.circle(image, tuple(points[j, :2].astype(int)), 3, (255, 255, 255), -1, cv2.LINE_AA)
    x1, y1, x2, y2 = box * scale
    side = max(x2 - x1, y2 - y1) * 1.5
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    left, top = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    crop = image[top:int(top + side), left:int(left + side)]
    tile = cv2.resize(crop, (400, 400), interpolation=cv2.INTER_AREA)
    cv2.rectangle(tile, (0, 0), (400, 22), (24, 24, 24), -1)
    cv2.putText(tile, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
    return tile


def analyse_window(frames, detections, shot_start, shot_end):
    """Tracking and shooter choice for one window; returns (tracks, choice, shooter, runner_up)."""
    tracks = track_people(frames, detections)
    choice = select_shooter(tracks, shot_start, shot_end)
    pick = lambda i: tracks[i] if i is not None else None
    return tracks, choice, pick(choice["shooter"]), pick(choice["runner_up"])


# ---------------------------------------------------------------- shot extraction

def log(message, out_dir=OUT):
    out_dir.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    print(line, flush=True)
    with (out_dir / "run_log.txt").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def extract_all(model_name=DEFAULT_MODEL, device="cuda:0"):
    """Extract every shot in the shot index; shots with an existing npz are skipped."""
    extract_shots(load_shot_index(), OUT, QUALITY_CSV, model_name, device)


def extract_shots(index, out_dir=OUT, quality_csv=QUALITY_CSV, model_name=DEFAULT_MODEL, device="cuda:0", model=None, imgsz=IMGSZ, batch_size=BATCH):
    """Extract the shots in ``index`` (shot_uid, video_id, video_path, fps, start_frame, end_frame) into
    ``out_dir`` and write their quality table; shots with an existing npz are skipped. ``model`` overrides the
    named weights, with ``model_name`` as its label."""
    import torch
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; pass --device cpu to run slowly on CPU.")
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = index[[not (out_dir / f"{uid}.npz").exists() for uid in index.shot_uid]]
    log(f"start: model {model_name}, device {torch.cuda.get_device_name(0) if device.startswith('cuda') else device}, "
        f"{len(todo)} of {len(index)} shots to extract", out_dir)
    model = model or load_model(model_name)
    started, done = time.perf_counter(), 0
    for video_path, shots in todo.groupby("video_path", sort=False):
        capture = cv2.VideoCapture(str(ROOT / video_path))
        n_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        capture.release()
        rows = {row.shot_uid: row for row in shots.itertuples()}
        windows = {uid: clamp_window(r.start_frame, r.end_frame, n_frames) for uid, r in rows.items()}
        video_started = time.perf_counter()

        def save(uid, frames, detections, thumbs, scale):
            nonlocal done
            shot_started = time.perf_counter()
            row = rows[uid]
            _, choice, shooter, runner = analyse_window(frames, detections, row.start_frame, row.end_frame)
            keypoints, boxes = dense(shooter, frames)
            runner_keypoints, runner_boxes = dense(runner, frames)
            quality = {"shot_uid": uid, "video_id": row.video_id, "window_start": frames[0],
                       "window_end": frames[-1],
                       **shot_quality(frames, shooter, choice,
                                      core=(row.start_frame - QUALITY_BEFORE, row.end_frame + AFTER))}
            peak = None
            if shooter is not None:
                rise = nanmax(wrist_rise(keypoints, boxes), axis=1)
                peak = int(np.nanargmax(rise)) if np.isfinite(rise).any() else int(np.flatnonzero(np.isfinite(boxes[:, 0]))[0])
                labelled = [i for i, f in enumerate(frames) if row.start_frame <= f <= row.end_frame
                            and np.isfinite(boxes[i, 0])][::5]
                colour = torso_hsv([thumbs[i] for i in labelled],
                                   [keypoints[i] * [scale, scale, 1] for i in labelled])
                quality.update(dict(zip(("torso_h", "torso_s", "torso_v"), colour or (np.nan,) * 3)))
                tile = draw_peak(thumbs[peak], keypoints[peak], boxes[peak], scale, runner_boxes[peak],
                                 f"{uid} {getattr(row, 'outcome', '')} {quality['status']}")
                cv2.imwrite(str(out_dir / f"{uid}_peak.jpg"), tile, [cv2.IMWRITE_JPEG_QUALITY, 85])
            quality.update(peak_frame=frames[peak] if peak is not None else None, model=model_name)
            temporary = out_dir / f"{uid}.tmp.npz"
            np.savez_compressed(temporary, frame_indices=np.asarray(frames), times=np.asarray(frames) / row.fps,
                                keypoints=keypoints, boxes=boxes, runner_up_keypoints=runner_keypoints,
                                runner_up_boxes=runner_boxes, model=np.array(model_name),
                                quality=np.array(json.dumps(quality, default=float)))
            temporary.replace(out_dir / f"{uid}.npz")
            done += 1
            log(f"{done}/{len(todo)} {uid}: {quality['status']} {quality['reason']} "
                f"(found {quality['shooter_found_fraction']:.2f}, {time.perf_counter() - shot_started:.1f}s analysis)",
                out_dir)

        run_windows(model, ROOT / video_path, windows, device, save, imgsz=imgsz, batch_size=batch_size)
        log(f"video {video_path}: {len(rows)} shots in {time.perf_counter() - video_started:.0f}s", out_dir)
    log(f"finished: {done} shots in {time.perf_counter() - started:.0f}s", out_dir)
    return write_quality_table(out_dir, quality_csv)


def write_quality_table(out_dir=OUT, quality_csv=QUALITY_CSV):
    rows = [json.loads(str(np.load(path)["quality"])) for path in sorted(out_dir.glob("*.npz"))
            if not path.name.endswith(".tmp.npz")]
    table = pd.DataFrame(rows).sort_values("shot_uid")
    for column in ("arm_conf", "hip_conf", "shooter_found_fraction", "shooter_score", "runner_up_score"):
        table[column] = table[column].astype(float).round(3)
    for column in ("torso_h", "torso_s", "torso_v"):
        table[column] = table[column].astype(float).round(1)
    table.to_csv(quality_csv, index=False, lineterminator="\n")
    print(table.status.value_counts().to_string())
    return table


def render_review_sheet(n=12, seed=0, columns=4):
    """Contact sheet of random extracted shots at their highest-wrist frame."""
    tiles = sorted(OUT.glob("*_peak.jpg"))
    chosen = sorted(np.random.default_rng(seed).choice(len(tiles), size=min(n, len(tiles)), replace=False))
    images = [cv2.imread(str(tiles[i])) for i in chosen]
    images += [np.full_like(images[0], 24)] * (-len(images) % columns)
    sheet = np.vstack([np.hstack(images[r:r + columns]) for r in range(0, len(images), columns)])
    cv2.imwrite(str(OUT / "review_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return OUT / "review_sheet.jpg"


# ---------------------------------------------------------------- model comparison

def compare_models(models=tuple(MODELS), device="cuda:0"):
    """Run each model on the 10 pilot shots and compare joint visibility and speed.

    The pilot's manual shooter crop (roi_xyxy) is used only to check that the automatic
    shooter choice found the right person.
    """
    pilot = json.loads(PILOT_SHOTS.read_text(encoding="utf-8"))
    rows = []
    for name in models:
        model = load_model(name)
        detect(model, [np.zeros((720, 1280, 3), np.uint8)], device)   # warm-up
        for source, info in pilot["sources"].items():
            video = ROOT / "videos" / source
            if video.stat().st_size != info["bytes"]:
                raise ValueError(f"{video} is not the pilot source.")
            fps = cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FPS)
            shots = {s["shot_id"]: s for s in pilot["shots"] if s["source"] == source}
            labelled = {k: (round(s["start_seconds"] * fps), round(s["end_seconds"] * fps)) for k, s in shots.items()}
            windows = {k: (start - QUALITY_BEFORE, end + AFTER) for k, (start, end) in labelled.items()}
            timings = []

            def measure(shot_id, frames, detections, thumbs, scale):
                _, choice, shooter, _ = analyse_window(frames, detections, *labelled[shot_id])
                quality = shot_quality(frames, shooter, choice)
                in_roi = visible = np.nan
                if shooter is not None:
                    x1, y1, x2, y2 = shots[shot_id]["roi_xyxy"]
                    centres = (shooter["boxes"][:, :2] + shooter["boxes"][:, 2:]) / 2
                    in_roi = float(((centres[:, 0] >= x1) & (centres[:, 0] <= x2)
                                    & (centres[:, 1] >= y1) & (centres[:, 1] <= y2)).mean())
                    visible = float((shooter["keypoints"][:, BODY, 2] >= VISIBLE_CONF).mean())
                rows.append({"model": name, "shot_id": shot_id, "player": shots[shot_id]["player_id"],
                             "frames": len(frames), "shooter_found_fraction": quality["shooter_found_fraction"],
                             "shooter_in_pilot_crop": in_roi, "body_joints_visible": visible,
                             "arm_conf": quality["arm_conf"], "hip_conf": quality["hip_conf"],
                             "ambiguous": quality["ambiguous"], "status": quality["status"]})

            run_windows(model, video, windows, device, measure, timings)
            seconds, count = map(sum, zip(*timings))
            for row in rows:
                if row["model"] == name and row["shot_id"] in shots:
                    row["ms_per_frame"] = 1000 * seconds / count
    table = pd.DataFrame(rows).round(3)
    table.to_csv(COMPARISON_CSV, index=False, lineterminator="\n")
    summary = table.groupby("model")[["shooter_found_fraction", "shooter_in_pilot_crop", "body_joints_visible",
                                      "arm_conf", "hip_conf", "ms_per_frame"]].mean().round(3)
    print(summary.to_string())
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["compare", "extract", "sheet"])
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=list(MODELS))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.command == "compare":
        compare_models(device=args.device)
    elif args.command == "extract":
        extract_all(args.model, args.device)
        render_review_sheet()
    else:
        render_review_sheet()


if __name__ == "__main__":
    main()
