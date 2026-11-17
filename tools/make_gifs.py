"""Short GIFs for the pose notebooks, so a reader on GitHub (which plays no embedded video) can see how the system works.

Seven GIFs, each at most 854x480, 10-15 fps, 6 s and about 3 MB, saved in docs/figures/gifs/:

- flare:   one SPL shot as a skeleton, next to the same shot with a 20 degree elbow flare (pose_01 section 5.1).
- cameras: the same SPL shot through four fixed virtual cameras (pose_01 section 4.3).
- distill: stock Lite against the distilled Lite on the same frames of old own footage with a distant player (pose_02 section 7).
           Only the distillation's validation blocks are read, so no student trained on these frames. The span is the one with
           the most small people in the teacher's labels, chosen before either Lite model is run.
- legs:    one old own adaptation shot as the scorers see it, full body against legs masked: the input to v1-upper (pose_02 6.5).
- app:     the live app replaying the old own replay clip (adaptation set, not test) with its default settings: the first shot
           scored after a scripted enrolment, with the score card (pose_03 section 8).
- phones:  one 6 Nov shot from phone A and phone B, synced, with the saved Accurate skeletons. No score is computed (pose_03 2).
- references: one old own player's 10 enrolment shots as faint skeletons, with their next shot on top; no score (pose_03 section 8).

Faces: on every video frame, each person's head is blurred (``pose_eval.blur_heads``), from the drawn model's people plus
yolo11x-pose at 1920 px, so people the drawn model misses are blurred too. A contact sheet of every 3rd frame goes to
outputs/pose/gifs_check/ (git-ignored) for checking by eye. The online test videos are never read.

Usage, from the project root: python tools/make_gifs.py [flare cameras distill legs app phones references]
"""
import argparse
import copy
import io
import json
import sys
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from courtvision.pose import datasets, extract, faults, preprocess, project  # noqa: E402

OUT = ROOT / "docs/figures/gifs"
CHECK = ROOT / "outputs/pose/gifs_check"
INFO_JSON = OUT / "gifs.json"
MAX_BYTES = 3_000_000
MAX_SIZE = (854, 480)
MAX_SECONDS = 6.0
FPS_RANGE = (10, 15)
BLUR_MODEL, BLUR_IMGSZ = "yolo11x-pose", 1920

WHITE, INK, MUTED, GHOST = (255, 255, 255), (40, 40, 40), (110, 110, 110), (200, 200, 200)
LEFT_SIDE, RIGHT_SIDE, ALERT = (180, 119, 31), (14, 127, 255), (40, 40, 220)       # BGR: tab:blue, tab:orange, red
GREEN, GREY = (60, 220, 60), (170, 170, 170)
RELEASE_ROW = int(np.argmin(np.abs(preprocess.GRID48)))
SPL_PARTICIPANT = "P0002"                       # the trial of pose_01 Figs 11, 12 and 14
FLARE_DEGREES = 20                              # the largest elbow flare in faults.MAGNITUDES, so it shows at GIF size
CAMERA_YAWS, CAMERA = (-60, -20, 20, 60), dict(pitch=10.0, distance=8.0, height=1.5)
REPLAY_CLIP, REPLAY_PLAYER = "practice_session_02_camera_a_first_180s_cfr30.mp4", "red"


# ---------------------------------------------------------------- writing and checking

def put(image, text, origin, scale=0.5, colour=INK, thickness=1):
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thickness, cv2.LINE_AA)


TRANSPARENT = 255               # palette index for "unchanged since the last frame"
TOLERANCE = 10                  # a pixel within this of what is already shown (per channel) is left unchanged


def encode(frames, fps, scale):
    """GIF bytes: one palette for all frames (255 colours from a sample of them), and each frame after the first stores only
    the pixels that changed by more than ``TOLERANCE``; the rest is transparent, which compresses far better for a fixed camera."""
    rgb = []
    for frame in frames:
        if scale != 1.0:
            frame = cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        rgb.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    sample = np.vstack(rgb[:: max(1, len(rgb) // 8)])
    palette_image = Image.fromarray(sample).quantize(TRANSPARENT, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    palette = np.zeros((256, 3), np.int16)
    entries = np.array(palette_image.getpalette()[: 3 * TRANSPARENT], np.int16).reshape(-1, 3)
    palette[: len(entries)] = entries
    images, shown = [], None
    for image in rgb:
        index = np.array(Image.fromarray(image).quantize(palette=palette_image, dither=Image.Dither.NONE))
        if shown is None:
            out, shown = index, index
        else:
            same = np.abs(palette[index] - palette[shown]).max(-1) <= TOLERANCE
            out, shown = np.where(same, TRANSPARENT, index), np.where(same, shown, index)
        frame = Image.fromarray(out.astype(np.uint8), "P")
        frame.putpalette(palette.astype(np.uint8).ravel().tolist())
        images.append(frame)
    buffer = io.BytesIO()
    images[0].save(buffer, format="GIF", save_all=True, append_images=images[1:], duration=round(1000 / fps), loop=0,
                   transparency=TRANSPARENT, disposal=1, optimize=False)
    return buffer.getvalue(), images[0].size, rgb


def decode_error(data, rgb, fps):
    """Mean absolute difference (0-255) between the decoded GIF frames and the frames given, as a check of the encoder.
    Pillow merges identical frames into one longer frame, so each decoded frame stands for duration / frame time of them."""
    gif, errors, k = Image.open(io.BytesIO(data)), [], 0
    for number in range(gif.n_frames):
        gif.seek(number)
        decoded = np.asarray(gif.convert("RGB"), np.int16)
        for _ in range(max(1, round(gif.info["duration"] / round(1000 / fps)))):
            errors.append(np.abs(decoded - rgb[k].astype(np.int16)).mean())
            k += 1
    assert k == len(rgb), f"decoded {k} frames, expected {len(rgb)}"
    return float(np.mean(errors)), float(np.max(errors))


def write_gif(name, frames, fps, details):
    """Save frames (BGR) as docs/figures/gifs/<name>.gif within the limits, shrinking until it is small enough, and a contact
    sheet of every 3rd frame for checking."""
    seconds = len(frames) / fps
    assert FPS_RANGE[0] <= fps <= FPS_RANGE[1] and seconds <= MAX_SECONDS, (name, fps, seconds)
    scale = min(1.0, MAX_SIZE[0] / frames[0].shape[1], MAX_SIZE[1] / frames[0].shape[0])
    while True:
        data, size, rgb = encode(frames, fps, scale)
        if len(data) <= MAX_BYTES:
            break
        scale *= 0.9
        assert scale > 0.4, f"{name}: still over {MAX_BYTES} bytes"
    error = decode_error(data, rgb, fps)
    assert error[1] < 20, f"{name}: decoded frames differ by {error}"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.gif").write_bytes(data)
    CHECK.mkdir(parents=True, exist_ok=True)
    tiles = [cv2.resize(f, (320, round(320 * f.shape[0] / f.shape[1]))) for f in frames[::3]]
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 6)
    cv2.imwrite(str(CHECK / f"{name}.jpg"), np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]))
    info = {"file": f"docs/figures/gifs/{name}.gif", "frames": len(frames), "fps": round(1000 / (10 * round(100 / fps)), 1),
            "seconds": round(len(frames) * 10 * round(100 / fps) / 1000, 2), "width": size[0], "height": size[1],
            "bytes": len(data), **details}
    print(f"{name}: {info['width']}x{info['height']}, {info['frames']} frames at {info['fps']} fps = {info['seconds']} s, "
          f"{info['bytes'] / 1e6:.2f} MB, decoded error mean {error[0]:.1f} max {error[1]:.1f} (0-255)", flush=True)
    return info


def blur_model():
    return extract.load_model(BLUR_MODEL)


def people(model, frame, imgsz):
    result = model.predict(frame, imgsz=imgsz, conf=extract.DETECTION_CONF, device="cuda:0", verbose=False)[0]
    if not len(result.boxes):
        return np.zeros((0, 4)), np.zeros((0, 17, 3))
    return result.boxes.xyxy.cpu().numpy().astype(float), result.keypoints.data.cpu().numpy().astype(float)


def hide_faces(frame, blurrer, *found):
    """The frame with every head blurred: people found by yolo11x-pose at 1920 px, plus any (boxes, keypoints) given."""
    from courtvision.pose import pose_eval
    boxes, keypoints = people(blurrer, frame, BLUR_IMGSZ)
    for more_boxes, more_keypoints in found:
        if len(more_boxes):
            boxes = np.concatenate([boxes, np.asarray(more_boxes, float).reshape(-1, 4)])
            keypoints = np.concatenate([keypoints, np.asarray(more_keypoints, float).reshape(-1, 17, 3)])
    return pose_eval.blur_heads(frame, keypoints, boxes)


def read_frames(video, wanted):
    """{frame number: image} for the wanted frame numbers, read in order from the start (exact on any codec)."""
    wanted, out = set(int(w) for w in wanted), {}
    capture, index, last = cv2.VideoCapture(str(video)), -1, max(wanted)
    while index < last:
        index += 1
        if index in wanted:
            ok, image = capture.read()
            if not ok:
                break
            out[index] = image
        elif not capture.grab():
            break
    capture.release()
    return out


def bone_lines(image, points, seen, colour=None, thickness=2, side_colours=True):
    for a, b in extract.EDGES:
        if seen[a] and seen[b]:
            c = colour or ((LEFT_SIDE if a % 2 else RIGHT_SIDE) if side_colours else INK)
            cv2.line(image, tuple(np.round(points[a]).astype(int)), tuple(np.round(points[b]).astype(int)), c, thickness, cv2.LINE_AA)


def draw_people(image, keypoints, colour, thickness=2, min_conf=0.3, offset=(0, 0)):
    for person in keypoints:
        seen = person[:, 2] >= min_conf
        points = person[:, :2] - np.asarray(offset, float)
        bone_lines(image, points, seen, colour, thickness)
        for j in np.flatnonzero(seen[5:]) + 5:
            cv2.circle(image, tuple(np.round(points[j]).astype(int)), thickness + 1, colour, -1, cv2.LINE_AA)


def labelled_panel(image, title, bar=30):
    out = np.full((image.shape[0] + bar, image.shape[1], 3), 30, np.uint8)
    out[bar:] = image
    put(out, title, (8, bar - 10), 0.55, (240, 240, 240))
    return out


def square_crop(image, centre, side):
    h, w = image.shape[:2]
    side = int(min(side, h, w))
    x1 = int(np.clip(centre[0] - side / 2, 0, w - side))
    y1 = int(np.clip(centre[1] - side / 2, 0, h - side))
    return image[y1:y1 + side, x1:x1 + side], (x1, y1)


# ---------------------------------------------------------------- skeleton-only GIFs

class Canvas:
    """Maps normalised coordinates (y up) of several sequences into a panel with a shared scale."""

    def __init__(self, sequences, size=(300, 300), margin=24):
        points = np.concatenate([s[..., :2].reshape(-1, 2) for s in sequences])
        points = points[np.isfinite(points).all(1)]
        low, high = points.min(0), points.max(0)
        self.size, self.margin = size, margin
        self.scale = min((size[0] - 2 * margin) / max(high[0] - low[0], 1e-6), (size[1] - 2 * margin - 30) / max(high[1] - low[1], 1e-6))
        self.centre = (low + high) / 2

    def __call__(self, xy):
        x = self.size[0] / 2 + (xy[..., 0] - self.centre[0]) * self.scale
        y = self.size[1] / 2 + 15 - (xy[..., 1] - self.centre[1]) * self.scale
        return np.stack([x, y], -1)

    def blank(self):
        return np.full((self.size[1], self.size[0], 3), WHITE, np.uint8)


def draw_pose(image, canvas, pose, colour=None, thickness=2, seen=None):
    seen = np.isfinite(pose[:, :2]).all(1) if seen is None else seen
    points = canvas(pose[:, :2])
    bone_lines(image, points, seen, colour, thickness)


def timeline(image, row, rows=48, grid=preprocess.GRID48):
    """A thin time bar at the bottom: the current moment and a tick at release."""
    h, w = image.shape[:2]
    x1, x2, y = 20, w - 20, h - 14
    cv2.line(image, (x1, y), (x2, y), GHOST, 2)
    release_x = int(x1 + (x2 - x1) * RELEASE_ROW / (rows - 1))
    cv2.line(image, (release_x, y - 6), (release_x, y + 6), MUTED, 1)
    now_x = int(x1 + (x2 - x1) * row / (rows - 1))
    cv2.circle(image, (now_x, y), 5, INK, -1, cv2.LINE_AA)
    put(image, f"t = {grid[row]:+.2f} s", (x1, y - 12), 0.45, MUTED)
    if abs(row - RELEASE_ROW) <= 1:
        put(image, "release", (release_x - 28, y - 12), 0.5, ALERT, 1)


def spl_example():
    sequences, meta = datasets.load("spl_3d")
    example = int(np.flatnonzero((meta.participant == SPL_PARTICIPANT).to_numpy())[0])
    return sequences[example].astype(float), meta.iloc[example]


def make_flare():
    sequence, meta = spl_example()
    flared, label = faults.inject(sequence, "elbow_flare", FLARE_DEGREES)
    front = [0, 2]                                                    # lateral and up: pose_01's front view
    canvas = Canvas([sequence[..., front], flared[..., front]], (340, 360))
    frames = []
    moved = faults.AFFECTED_JOINTS["elbow_flare"]
    for row in list(range(48)) + [47] * 6:
        left, right = canvas.blank(), canvas.blank()
        draw_pose(left, canvas, sequence[row][:, front])
        draw_pose(right, canvas, sequence[row][:, front], colour=GHOST, thickness=4)
        draw_pose(right, canvas, flared[row][:, front])
        change = np.linalg.norm(flared[row, moved] - sequence[row, moved], axis=-1)
        for joint, amount in zip(moved, change):
            if amount > 0.02:
                cv2.circle(right, tuple(np.round(canvas(flared[row, joint, front])).astype(int)), 9, ALERT, 2, cv2.LINE_AA)
        put(left, "original", (12, 24), 0.6)
        put(right, f"elbow flare {FLARE_DEGREES} deg (grey: original)", (12, 24), 0.55)
        both = np.hstack([left, np.full((left.shape[0], 4, 3), GHOST, np.uint8), right])
        timeline(both, row)
        frames.append(both)
    return write_gif("elbow_flare", frames, 12, {"source": f"SPL {meta.participant} trial {meta.trial_id}, front view",
                                                 "fault": f"elbow_flare {FLARE_DEGREES} {label['unit']}",
                                                 "speed": "the 48 grid frames (1.3 s) at 12 fps: about 3x slow motion"})


def make_cameras():
    sequence, meta = spl_example()
    body_ft = datasets.to_feet(sequence, meta.torso_ft, meta.hip_height_ft)
    views = [project.virtual_view(body_ft, project.Camera(yaw, **CAMERA)) for yaw in CAMERA_YAWS]
    canvases = [Canvas([view], (300, 220)) for view in views]
    frames = []
    for row in list(range(48)) + [47] * 6:
        tiles = []
        for yaw, view, canvas in zip(CAMERA_YAWS, views, canvases):
            tile = canvas.blank()
            seen = view[row, :, 2] > 0 if view.shape[-1] > 2 else None
            draw_pose(tile, canvas, view[row], seen=seen)
            put(tile, f"yaw {yaw:+d} deg", (10, 22), 0.55)
            cv2.rectangle(tile, (0, 0), (tile.shape[1] - 1, tile.shape[0] - 1), GHOST, 1)
            tiles.append(tile)
        grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
        footer = np.full((40, grid.shape[1], 3), WHITE, np.uint8)
        grid = np.vstack([grid, footer])
        timeline(grid, row)
        frames.append(grid)
    return write_gif("virtual_cameras", frames, 12, {"source": f"SPL {meta.participant} trial {meta.trial_id}",
                                                     "cameras": {"yaw_deg": list(CAMERA_YAWS), **CAMERA},
                                                     "note": "yaw 0 is behind the shooter; fixed cameras inside project.RANGES",
                                                     "speed": "48 grid frames at 12 fps: about 3x slow motion"})


def make_legs():
    from courtvision.pose import deep_last
    sequences, meta = datasets.load("own_2d")
    adaptation = set(json.loads((ROOT / "data/pose/splits_own.json").read_text(encoding="utf-8"))["adaptation"]["labelled"])
    rows = meta[(meta.video_id == REPLAY_CLIP) & (meta.player_id == REPLAY_PLAYER) & meta.shot_uid.isin(adaptation)]
    example = int(rows.index[0])
    window = sequences[example].astype(float)
    masked = deep_last.legs_masked(window[None])[0]
    shown = np.where(masked[..., 2:] > 0, masked, np.nan)               # hidden joints sit at 0 and must not set the scale
    full_canvas = masked_canvas = Canvas([window, shown], (340, 360))     # one scale, so the two bodies compare
    frames = []
    for row in list(range(48)) + [47] * 6:
        left, right = full_canvas.blank(), masked_canvas.blank()
        draw_pose(left, full_canvas, window[row], seen=window[row, :, 2] > 0)
        draw_pose(right, masked_canvas, masked[row], seen=masked[row, :, 2] > 0)
        origin = tuple(np.round(masked_canvas(np.zeros(2))).astype(int))
        cv2.drawMarker(right, origin, ALERT, cv2.MARKER_CROSS, 14, 2)
        put(left, "full body (the scorers before 6.5)", (10, 24), 0.5)
        put(right, "v1-upper input: no legs,", (10, 24), 0.5)
        put(right, "shoulders (+) fixed in every frame", (10, 44), 0.5)
        both = np.hstack([left, np.full((left.shape[0], 4, 3), GHOST, np.uint8), right])
        timeline(both, row)
        frames.append(both)
    return write_gif("legs_masked", frames, 12, {"source": f"old own footage, adaptation shot {meta.shot_uid[example]} (skeleton only)",
                                                 "speed": "48 grid frames at 12 fps: about 3x slow motion"})


def make_references(group_name="02 red"):
    """One player's 10 enrolment shots as faint skeletons, with their next shot on top: what a profile compares against. Old own
    adaptation shots, stored Accurate keypoints, normalised windows; skeletons only, and no score."""
    from app.pose import distill_eval
    from courtvision.pose import live, score_diagnosis
    _, table = score_diagnosis.own_shots()
    index = distill_eval.adaptation_index().set_index("shot_uid", drop=False)
    groups = {score_diagnosis.group_name(key): index.loc[group.shot_uid] for key, group in score_diagnosis.players(table).items()}
    windows = distill_eval.usable_windows(groups[group_name], datasets.KEYPOINTS)
    uids = list(windows)
    references = np.array([windows[u] for u in uids[:live.ENROLMENT_SHOTS]], float)
    new = np.asarray(windows[uids[live.ENROLMENT_SHOTS]], float)
    canvas = Canvas([references, new[None]], (420, 420))
    frames = []
    for row in list(range(48)) + [47] * 6:
        image = canvas.blank()
        for reference in references:
            draw_pose(image, canvas, reference[row], colour=GHOST, thickness=2, seen=reference[row, :, 2] > 0)
        draw_pose(image, canvas, new[row], thickness=3, seen=new[row, :, 2] > 0)
        put(image, f"{group_name}: 10 references (grey), next shot (colour)", (10, 24), 0.5)
        timeline(image, row)
        frames.append(image)
    return write_gif("reference_shots", frames, 12, {"source": f"old own footage, group {group_name}: its first 10 usable adaptation shots "
                                                     f"and shot {uids[live.ENROLMENT_SHOTS]} (skeletons only, no score)",
                                                     "speed": "48 grid frames at 12 fps: about 3x slow motion"})


# ---------------------------------------------------------------- video GIFs

def make_distill(seconds=5.0, gif_fps=10, crop_share=0.45):
    from app.pose import engine
    from courtvision.pose import distill
    reserved, best = distill.reserved_ranges(), None
    for video in distill.RECORDINGS:
        data = np.load(distill.scan_path(video))
        fps, height = float(data["fps"]), int(data["height"])
        edges = np.concatenate([[0], np.cumsum(data["counts"])])
        small = [(data["scores"][a:b] >= distill.PERSON_CONF) & ((data["boxes"][a:b, 3] - data["boxes"][a:b, 1]) / height < distill.SMALL_HEIGHT)
                 for a, b in zip(edges, edges[1:])]
        frames = data["frames"]
        for i, start in enumerate(frames):
            end = start + seconds * fps
            if any(distill.block_of(video, s / fps, reserved) != "validation" for s in (start, end)):
                continue
            inside = np.flatnonzero((frames >= start) & (frames <= end))
            count = int(sum(small[k].sum() for k in inside))
            if best is None or count > best[0]:
                centres = np.concatenate([((data["boxes"][edges[k]:edges[k + 1]][small[k], :2] + data["boxes"][edges[k]:edges[k + 1]][small[k], 2:]) / 2)
                                          for k in inside])
                best = (count, video, int(start), fps, height, centres)
    count, video, start, fps, height, centres = best
    side = crop_share * height
    near = [np.all(np.abs(centres - c) <= side / 2 * 0.8, axis=1) for c in centres]
    centre = centres[near[int(np.argmax([n.sum() for n in near]))]].mean(0)
    step = max(1, round(fps / gif_fps))
    wanted = list(range(start, start + int(seconds * fps), step))
    images = read_frames(distill.VIDEOS / video, wanted)
    stock, student = engine.PoseDetector("lite-general"), engine.PoseDetector("lite-court")
    assert student.name == engine.LITE_STUDENT, "the distilled Lite weights are missing"
    blurrer, frames, found = blur_model(), [], {"stock": 0, "distilled": 0}
    for number in wanted:
        image = images[number]
        a, b = stock(image), student(image)
        hidden = hide_faces(image, blurrer, a, b)
        panels = []
        for (boxes, keypoints), title, key in ((a, "stock Lite (yolo11n-pose, 960)", "stock"), (b, "distilled Lite (ours, 960)", "distilled")):
            drawn = hidden.copy()
            draw_people(drawn, keypoints, GREEN, thickness=max(2, round(height / 700)))
            crop, _ = square_crop(drawn, centre, side)
            panels.append(labelled_panel(cv2.resize(crop, (400, 400), interpolation=cv2.INTER_AREA), title))
            found[key] += len(boxes)
        frames.append(np.hstack([panels[0], np.full((430, 6, 3), 255, np.uint8), panels[1]]))
    return write_gif("distill_distant_player", frames, gif_fps, {
        "source": f"old own footage {video}, {start / fps:.1f}-{start / fps + seconds:.1f} s, a distillation validation block",
        "chosen_by": "the most teacher-labelled small people (height < 0.15 of the frame) in a 5 s validation span",
        "crop": f"square, {crop_share} of the frame height, the same for both panels",
        "people_drawn_total": found, "speed": "real speed"})


def make_app(before_s=1.5, after_card_s=3.0, gif_fps=10):
    from app.pose import engine, live_demo, replay
    labelled = replay.labelled_shots(REPLAY_CLIP)
    video = ROOT / labelled.video_path.iloc[0]
    detector = engine.PoseDetector()                          # the default for a video file: lite-court at 960
    import tempfile
    history, kept, scored = deque(), [], None
    with tempfile.TemporaryDirectory() as folder:
        eng = engine.Engine(detector=detector, store=engine.ProfileStore(folder))     # default scorer: v1-upper
        eng.start_enrolment(REPLAY_PLAYER, "right")
        source = engine.FrameSource(str(video), realtime=False)
        click = replay.click_target(labelled, REPLAY_PLAYER, source.fps)
        clicked = False
        for frame, t in source:
            result = eng.process(frame, t)
            if not clicked and t >= click[0] and eng.visible:
                clicked = eng.select_player(click[1], click[2]) is not None
            events = list(result.events)
            replay.answer_reviews(eng, labelled, REPLAY_PLAYER, source.fps, events)
            entry = (source.frames - 1, t, copy.deepcopy(eng.overlay()))
            if scored is None:
                history.append(entry)
                while history and history[0][1] < t - (before_s + 1.5):
                    history.popleft()
                hit = next((e for e in events if e["type"] == "shot_scored"), None)
                if hit is not None:
                    scored = {**hit, "card_time": t}
                    kept = [h for h in history if h[1] >= hit["release_time"] - before_s]
            else:
                kept.append(entry)
                if t >= scored["card_time"] + after_card_s:
                    break
        source.close()
        model_name = f"{detector.name} {detector.imgsz}"
    assert scored is not None, "no shot was scored"
    step = max(1, round(source.fps / gif_fps))
    kept = kept[::step][: int(MAX_SECONDS * gif_fps) - 2]
    images = read_frames(video, [number for number, _, _ in kept])
    blurrer, frames = blur_model(), []
    for number, t, overlay in kept:
        tracks = overlay["tracks"]
        hidden = hide_faces(images[number], blurrer, (np.array([tr["box"] for tr in tracks]).reshape(-1, 4),
                                                       np.array([tr["keypoints"] for tr in tracks]).reshape(-1, 17, 3)))
        drawn, _ = live_demo.draw(hidden, overlay, model_name)
        if 0 <= t - scored["release_time"] <= 0.4:
            put(drawn, "release", (drawn.shape[1] // 2 - 60, 170), 1.2, (0, 200, 255), 3)
        frames.append(drawn)
    return write_gif("live_app_replay", frames, gif_fps, {
        "source": f"old own replay clip {REPLAY_CLIP} (adaptation set, not test)",
        "settings": f"app defaults for a video file: {model_name}, scorer v1-upper; enrolled '{REPLAY_PLAYER}' by the scripted reviewer of app/pose/replay.py",
        "shot": "the first shot scored after enrolment", "release_s": round(scored["release_time"], 2),
        "score_shown": round(float(scored["score"]), 1), "speed": "real speed, every 3rd frame"})


def make_phones(half_window_s=1.0, gif_fps=15):
    """One 6 Nov shot from both phones. It reads saved poses and the videos only: nothing here scores a shot."""
    import pandas as pd
    from courtvision.pose import session
    review, manifest = session.load_review(), pd.read_csv(session.MANIFEST)
    rows = review[(review["real shot (Y/N)"] == "Y") & review.recording.str.startswith("individual") & (review.phone_b_match == "confident")
                  & review.merged_into.isna()].copy()
    size = {(r.phone, r.recording): (float(r.fps), int(r.resolution.split("x")[1])) for r in manifest.itertuples()}
    rows["visible"] = [min((r.y2 - r.y1) / size[("A", r.recording)][1], (r.phone_b_y2 - r.phone_b_y1) / size[("B", r.recording)][1])
                       for r in rows.itertuples()]
    usable = [r for r in rows.sort_values("visible", ascending=False).itertuples()
              if all((session.POSES / "accurate" / p / f"{r.shot_id}.npz").is_file() and session.video_of(r.recording, p) is not None for p in "AB")]
    shot = usable[0]
    phones = {"A": (shot.release_frame, (shot.x1, shot.y1, shot.x2, shot.y2)),
              "B": (shot.phone_b_release_frame, (shot.phone_b_x1, shot.phone_b_y1, shot.phone_b_x2, shot.phone_b_y2))}
    offsets = np.arange(-half_window_s, half_window_s, 1 / 30)
    blurrer, panels = blur_model(), {}
    for phone, (release, box) in phones.items():
        fps = size[(phone, shot.recording)][0]
        saved, detections = session.load_window(session.POSES / "accurate" / phone / f"{shot.shot_id}.npz")
        picks = [int(np.argmin(np.abs(saved - (release + o * fps)))) for o in offsets]
        images = read_frames(session.video_of(shot.recording, phone), [saved[p] for p in picks])
        box = np.array(box, float)
        centre, h = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2 - 0.15 * (box[3] - box[1])]), box[3] - box[1]
        panels[phone] = []
        for p in picks:
            boxes, keypoints = detections[p]
            hidden = hide_faces(images[saved[p]], blurrer, (boxes, keypoints))
            shooter = int(np.argmin(np.linalg.norm((boxes[:, :2] + boxes[:, 2:]) / 2 - centre, axis=1))) if len(boxes) else -1
            for k, person in enumerate(keypoints):
                draw_people(hidden, person[None], GREEN if k == shooter else GREY, 3 if k == shooter else 1)
            crop, _ = square_crop(hidden, centre, 1.9 * h)
            panels[phone].append(labelled_panel(cv2.resize(crop, (400, 400), interpolation=cv2.INTER_AREA),
                                                f"phone {phone}   shooter {shot.shooter}   no score"))
    frames = [np.hstack([a, np.full((430, 6, 3), 255, np.uint8), b]) for a, b in zip(panels["A"], panels["B"])]
    return write_gif("session_two_phones", frames, gif_fps, {
        "source": f"6 Nov session, recording {shot.recording}, shot {shot.shot_id}, phones A and B synced by audio", "shooter": shot.shooter,
        "chosen_by": "real shot, confident phone B match, the largest shooter on both phones",
        "poses": "saved Accurate (yolo11m-pose 1280) poses; no score computed", "speed": "half speed (30 fps source at 15 fps)"})


GIFS = {"flare": make_flare, "cameras": make_cameras, "distill": make_distill, "legs": make_legs, "app": make_app, "phones": make_phones,
        "references": make_references}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("gifs", nargs="*", default=list(GIFS), choices=list(GIFS))
    args = parser.parse_args()
    info = json.loads(INFO_JSON.read_text(encoding="utf-8")) if INFO_JSON.is_file() else {}
    for name in args.gifs:
        info[name] = GIFS[name]()
        INFO_JSON.write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
