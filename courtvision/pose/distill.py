"""Fine-tune yolo11n-pose by distillation (task 12, pose_02 section 7).

A large pose model labels our own court, and a small one learns from those labels, optionally with TrackID3x3's human
keypoints as well. The aim is a Lite model that keeps distant players and a clicked player.

Data rules:
- Only ``RECORDINGS`` are read: the two full own recordings, named explicitly, so no session footage can enter.
- The reserved own test ranges (data/pose/splits_own.json, +/- 2 s) are never kept or labelled.
- Validation is a time block of each recording, not random frames. IMG_3110 0-180 s is the 21-shot replay clip, so
  no student ever trains on the replay test; IMG_3111 360-540 s is the two-player clip. Frames within ``GAP_S`` of a
  validation block are dropped, as they look almost the same.
- TrackID3x3: training clips only (data/pose/trackid3x3_split.json). Its test videos are never read here.

Labels:
- Teacher: yolo11x-pose at 1920 px. Ultralytics has no ``augment=True`` for pose, so the horizontal-flip test-time
  augmentation is done here: run the mirrored frame, swap left and right, match by box, average.
- A joint below ``JOINT_CONF`` gets visibility 0; a person below ``PERSON_CONF`` is dropped.
- TrackID training frames: the human keypoints on the shared joints, visibility 0 on the others. People TrackID does
  not label (referees, coaches, bystanders) come from the teacher; otherwise YOLO would learn them as background.

Usage: python -m courtvision.pose.distill scan | select | write | indoor | manifest
       python -m courtvision.pose.distill train --recipe own|own+trackid [--imgsz 960] [--resume]
"""
import argparse
import json
import shutil
import time

import cv2
import numpy as np

from courtvision.pose import extract, trackid
from courtvision.pose.shot_index import ROOT, digest

VIDEOS = ROOT / "videos"
RECORDINGS = ("IMG_3110.MOV", "IMG_3111.MOV")
VALIDATION_BLOCKS = {"IMG_3110.MOV": ((0.0, 180.0),), "IMG_3111.MOV": ((360.0, 540.0),)}
SPLITS_OWN = ROOT / "data/pose/splits_own.json"
OUT = ROOT / "outputs/pose/distill"
RUNS = ROOT / "outputs/pose/runs"
MANIFEST_JSON = ROOT / "data/pose/distill_manifest.json"
RESULTS_JSON = ROOT / "data/pose/distill_results.json"

GAP_S = 2.0                     # frames this close to a validation block are dropped
SCAN_STRIDE = 5                 # the teacher sees every 5th frame ...
KEEP_STRIDE = 10                # ... every 10th is kept ...
SHOT_STRIDE = 3                 # ... and every 3rd inside shot windows
SHOT_BEFORE_S, SHOT_AFTER_S = 1.0, 1.5
SMALL_HEIGHT = 0.15             # a person shorter than this fraction of the frame is "small"; those frames are all kept
TEACHER = "yolo11x-pose"
TEACHER_IMGSZ = 1920
TEACHER_CONF = 0.25
TEACHER_BATCH = 8
PERSON_CONF, JOINT_CONF = 0.4, 0.5
OVERLAP_IOU = 0.2               # a teacher person overlapping a TrackID player this much is that player
STORED_WIDTH = 1920             # training frames are stored at this width; labels are relative
STUDENT = "yolo11n-pose"
SEED, EPOCHS, PATIENCE = 0, 100, 20
RECIPES = {"own": ("images/own_train",), "own+trackid": ("images/own_train", "images/indoor_train")}


def log(message):
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


# ---------------------------------------------------------------- which frames may be used

def reserved_ranges(path=SPLITS_OWN):
    """{recording: [(start, end) in seconds]} of the reserved own test clips, with the split's margin."""
    split = json.loads(path.read_text(encoding="utf-8"))
    margin = split["margin_s"]
    ranges = {}
    for row in split["test"]["source_ranges_s"]:
        ranges.setdefault(row["video"], []).append((row["start_s"] - margin, row["end_s"] + margin))
    return ranges


def block_of(video, seconds, reserved, validation=VALIDATION_BLOCKS, gap=GAP_S):
    """Which block a moment of a recording falls in: reserved, validation, gap or train."""
    if any(start <= seconds <= end for start, end in reserved.get(video, ())):
        return "reserved"
    if any(start <= seconds <= end for start, end in validation.get(video, ())):
        return "validation"
    if any(start - gap <= seconds <= end + gap for start, end in validation.get(video, ())):
        return "gap"
    return "train"


def shot_times(path=SPLITS_OWN):
    """{recording: sorted source seconds of the own adaptation shots}."""
    split = json.loads(path.read_text(encoding="utf-8"))
    times = {}
    for shot in split["adaptation"]["source_time"].values():
        times.setdefault(shot["video"], []).append(shot["seconds"])
    return {video: np.sort(values) for video, values in times.items()}


def in_shot(seconds, shots):
    """True for each time inside a shot window."""
    seconds, shots = np.asarray(seconds, float), np.asarray(shots, float)
    if not len(shots):
        return np.zeros(seconds.shape, bool)
    index = np.clip(np.searchsorted(shots, seconds + SHOT_BEFORE_S, side="right") - 1, 0, len(shots) - 1)
    return (seconds >= shots[index] - SHOT_BEFORE_S) & (seconds <= shots[index] + SHOT_AFTER_S)


def scan_frames(video, n_frames, fps, reserved, shots):
    """Frame numbers the teacher sees, with their block."""
    frames = np.arange(n_frames)
    seconds = frames / fps
    wanted = (frames % SCAN_STRIDE == 0) | (in_shot(seconds, shots) & (frames % SHOT_STRIDE == 0))
    blocks = np.array([block_of(video, s, reserved) for s in seconds[wanted]])
    usable = np.isin(blocks, ("train", "validation"))
    return frames[wanted][usable], blocks[usable]


# ---------------------------------------------------------------- the teacher

def predict(model, images, imgsz=TEACHER_IMGSZ, conf=TEACHER_CONF, device="cuda:0"):
    """Per image (boxes [n, 4], scores [n], keypoints [n, 17, 3]) in pixels of that image."""
    out = []
    for result in model.predict(images, imgsz=imgsz, conf=conf, device=device, half=True, verbose=False, batch=len(images)):
        if len(result.boxes):
            out.append((result.boxes.xyxy.cpu().numpy().astype(float), result.boxes.conf.cpu().numpy().astype(float),
                        result.keypoints.data.cpu().numpy().astype(float)))
        else:
            out.append((np.zeros((0, 4)), np.zeros(0), np.zeros((0, 17, 3))))
    return out


def flip_back(boxes, keypoints, width):
    """Detections on a mirrored image -> the original image: mirror x, and swap left and right joints."""
    boxes, keypoints = np.array(boxes, float), np.array(keypoints, float)
    boxes[:, [0, 2]] = width - 1 - boxes[:, [2, 0]]
    keypoints = keypoints[:, trackid.COCO_FLIP]
    keypoints[..., 0] = width - 1 - keypoints[..., 0]
    return boxes, keypoints


def merge_flip(plain, mirrored, width, iou=0.5):
    """Average each detection with its match from the mirrored image; a detection with no match stays as it is."""
    boxes, scores, keypoints = (np.array(part, float) for part in plain)
    other_boxes, other_keypoints = flip_back(mirrored[0], mirrored[2], width)
    if not len(boxes) or not len(other_boxes):
        return boxes, scores, keypoints
    overlap = extract.box_iou(boxes, other_boxes)
    taken_a, taken_b = set(), set()
    for a, b in sorted(np.ndindex(overlap.shape), key=lambda pair: -overlap[pair]):
        if overlap[a, b] < iou:
            break
        if a in taken_a or b in taken_b:
            continue
        taken_a.add(a)
        taken_b.add(b)
        boxes[a] = (boxes[a] + other_boxes[b]) / 2
        scores[a] = (scores[a] + mirrored[1][b]) / 2
        keypoints[a] = (keypoints[a] + other_keypoints[b]) / 2
    return boxes, scores, keypoints


def teacher_labels(model, images):
    """Flip-averaged teacher detections for a batch of images of one size."""
    width = images[0].shape[1]
    plain = predict(model, images)
    mirrored = predict(model, [cv2.flip(image, 1) for image in images])
    return [merge_flip(a, b, width) for a, b in zip(plain, mirrored)]


def label_lines(boxes, keypoints, visibility, width, height):
    """YOLO pose lines: class, box centre and size, then x, y, v per joint, relative to the image. x and y are 0
    wherever v is 0."""
    lines = []
    for box, points, seen in zip(boxes, keypoints, visibility):
        x1, y1, x2, y2 = np.clip(box, 0, [width, height, width, height])
        values = [(x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height]
        for (x, y), v in zip(points[:, :2], seen):
            values += [0.0, 0.0, 0] if v == 0 else [float(np.clip(x / width, 0, 1)), float(np.clip(y / height, 0, 1)), int(v)]
        lines.append("0 " + " ".join(f"{value:.6f}" if isinstance(value, float) else str(value) for value in values))
    return lines


def teacher_lines(boxes, scores, keypoints, width, height):
    """Lines from teacher detections, after the person and joint thresholds."""
    keep = scores >= PERSON_CONF
    visibility = np.where(keypoints[keep, :, 2] >= JOINT_CONF, 2, 0)
    return label_lines(boxes[keep], keypoints[keep], visibility, width, height)


def scan_path(video):
    return OUT / "teacher" / f"{video.split('.')[0]}.npz"


def scan_recording(video, model):
    """The teacher on every scanned frame of one recording; the results are saved, the frames are not."""
    path = scan_path(video)
    if path.is_file():
        log(f"{video}: already scanned")
        return
    capture = cv2.VideoCapture(str(VIDEOS / video))
    fps, n_frames = capture.get(cv2.CAP_PROP_FPS), int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    height, width = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frames, blocks = scan_frames(video, n_frames, fps, reserved_ranges(), shot_times().get(video, []))
    wanted, batch, done = set(frames.tolist()), [], []
    results = []
    started, frame = time.perf_counter(), 0

    def flush():
        results.extend(teacher_labels(model, batch))
        batch.clear()

    while frame <= frames[-1]:
        if frame in wanted:
            ok, image = capture.read()
            if not ok:
                break
            batch.append(image)
            done.append(frame)
            if len(batch) == TEACHER_BATCH:
                flush()
                if len(results) % (TEACHER_BATCH * 50) == 0:
                    rate = len(results) / (time.perf_counter() - started)
                    log(f"{video}: {len(results)} of {len(frames)} frames, {rate:.1f} per s, "
                        f"{(len(frames) - len(results)) / rate / 60:.0f} min left")
        elif not capture.grab():
            break
        frame += 1
    if batch:
        flush()
    capture.release()
    assert done == frames[:len(done)].tolist() and len(done) == len(frames), "decoding stopped early"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, frames=frames, blocks=blocks, fps=fps, width=width, height=height,
                        counts=np.array([len(r[0]) for r in results]),
                        boxes=np.concatenate([r[0] for r in results]), scores=np.concatenate([r[1] for r in results]),
                        keypoints=np.concatenate([r[2] for r in results]))
    log(f"{video}: {len(frames)} frames in {(time.perf_counter() - started) / 60:.1f} min")


def scan():
    model = extract.load_model(TEACHER)
    for video in RECORDINGS:
        scan_recording(video, model)


def load_scan(video):
    data = np.load(scan_path(video))
    edges = np.concatenate([[0], np.cumsum(data["counts"])])
    return {"frames": data["frames"], "blocks": data["blocks"], "fps": float(data["fps"]), "width": int(data["width"]),
            "height": int(data["height"]), "edges": edges, "boxes": data["boxes"], "scores": data["scores"],
            "keypoints": data["keypoints"]}


def select_frames(frames, seconds, smallest_height, shots):
    """Keep every ``KEEP_STRIDE``-th frame, the shot windows, and frames with a small confident person."""
    frames = np.asarray(frames)
    return (frames % KEEP_STRIDE == 0) | in_shot(seconds, shots) | (np.asarray(smallest_height) < SMALL_HEIGHT)


def selection(video):
    """(scan, boolean mask of the kept scanned frames)."""
    data = load_scan(video)
    edges = data["edges"]
    heights = (data["boxes"][:, 3] - data["boxes"][:, 1]) / data["height"]
    smallest = np.ones(len(data["frames"]))
    for i in range(len(smallest)):
        mine = heights[edges[i]:edges[i + 1]][data["scores"][edges[i]:edges[i + 1]] >= PERSON_CONF]
        if len(mine):
            smallest[i] = mine.min()
    data["smallest"] = smallest
    return data, select_frames(data["frames"], data["frames"] / data["fps"], smallest, shot_times().get(video, []))


def write_recording(video):
    """Frames at ``STORED_WIDTH`` and their labels, in own_train or own_val."""
    data, keep = selection(video)
    stem = video.split(".")[0]
    rows = dict(enumerate(data["frames"].tolist()))
    wanted = {rows[i]: i for i in np.flatnonzero(keep)}
    for name in ("own_train", "own_val"):
        (OUT / "images" / name).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / name).mkdir(parents=True, exist_ok=True)
    capture, frame, last = cv2.VideoCapture(str(VIDEOS / video)), 0, max(wanted)
    scale = STORED_WIDTH / data["width"]
    while frame <= last:
        if frame in wanted:
            ok, image = capture.read()
            assert ok, f"{video}: no frame {frame}"
            i = wanted[frame]
            name = "own_val" if data["blocks"][i] == "validation" else "own_train"
            a, b = data["edges"][i], data["edges"][i + 1]
            lines = teacher_lines(data["boxes"][a:b], data["scores"][a:b], data["keypoints"][a:b], data["width"], data["height"])
            small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(OUT / "images" / name / f"{stem}_{frame:06d}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (OUT / "labels" / name / f"{stem}_{frame:06d}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        elif not capture.grab():
            break
        frame += 1
    capture.release()
    log(f"{video}: wrote {len(wanted)} frames")


# ---------------------------------------------------------------- TrackID3x3 training frames

def person_lines(people, boxes, width, height):
    """(lines, boxes) for the labelled players of one frame; a player with no MOT box gets one from their keypoints."""
    lines, used = [], []
    for points in people.values():
        box = trackid.person_box(points, boxes)
        if box is None:
            box = trackid.extent(points)
            margin = 0.1 * (box[3] - box[1])
            box = box + [-margin, -margin, margin, margin]
        coco = trackid.to_coco(points)
        lines += label_lines(box[None], coco[None], coco[None, :, 2], width, height)
        used.append(box)
    return lines, np.array(used).reshape(-1, 4)


def unlabelled_people(detections, labelled_boxes):
    """Teacher detections that are not one of the labelled players: indices of those overlapping none of them,
    with no centre inside a labelled box."""
    boxes = detections[0]
    if not len(boxes):
        return np.zeros(0, int)
    if not len(labelled_boxes):
        return np.arange(len(boxes))
    far = (extract.box_iou(boxes, labelled_boxes) < OVERLAP_IOU).all(1)
    centres = (boxes[:, :2] + boxes[:, 2:]) / 2
    outside = ~((centres[:, 0, None] >= labelled_boxes[:, 0]) & (centres[:, 0, None] <= labelled_boxes[:, 2])
                & (centres[:, 1, None] >= labelled_boxes[:, 1]) & (centres[:, 1, None] <= labelled_boxes[:, 3])).any(1)
    return np.flatnonzero(far & outside)


def write_indoor():
    """Every labelled frame of the TrackID training clips, with human keypoints plus teacher labels for other people."""
    split = json.loads(trackid.SPLIT_JSON.read_text(encoding="utf-8"))
    assert not set(split["train"]["indoor"]) & set(split["test"]["indoor"]), "a clip on both sides of the split"
    model = extract.load_model(TEACHER)
    (OUT / "images/indoor_train").mkdir(parents=True, exist_ok=True)
    (OUT / "labels/indoor_train").mkdir(parents=True, exist_ok=True)
    counts = {}
    for clip in split["train"]["indoor"]:
        labels, boxes = trackid.load_pose(trackid.pose_path("indoor", clip)), trackid.load_mot(trackid.mot_path("indoor", clip))
        images, _ = trackid.frames_at(trackid.video_path("indoor", clip), sorted(labels))
        order = sorted(images)
        extra = 0
        for start in range(0, len(order), TEACHER_BATCH):
            chunk = order[start:start + TEACHER_BATCH]
            for frame, found in zip(chunk, teacher_labels(model, [images[f] for f in chunk])):
                image = images[frame]
                height, width = image.shape[:2]
                lines, labelled = person_lines(labels[frame], boxes.get(frame, np.zeros((0, 4))), width, height)
                others = unlabelled_people(found, labelled)
                lines += teacher_lines(found[0][others], found[1][others], found[2][others], width, height)
                extra += len(lines) - len(labels[frame])
                cv2.imwrite(str(OUT / "images/indoor_train" / f"{clip}_{frame:04d}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
                (OUT / "labels/indoor_train" / f"{clip}_{frame:04d}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        counts[clip] = {"frames": len(order), "people_from_teacher": extra}
        log(f"{clip}: {counts[clip]}")
    (OUT / "indoor_counts.json").write_text(json.dumps(counts, indent=1) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- manifest

def label_counts(folder):
    """Frames, people, frames with nobody, and the visible share of all joints, from a label folder."""
    frames = people = visible = empty = 0
    for path in folder.glob("*.txt"):
        rows = [row.split() for row in path.read_text(encoding="utf-8").splitlines()]
        frames += 1
        people += len(rows)
        empty += not rows
        visible += sum(int(float(v)) > 0 for row in rows for v in row[7::3])
    return {"frames": frames, "people": people, "frames_with_nobody": empty,
            "visible_joint_share": round(visible / max(people * 17, 1), 4)}


def write_manifest():
    """Counts and the exact frames used, so the sampling can be checked without the images."""
    recordings = {}
    for video in RECORDINGS:
        data, keep = selection(video)
        blocks = data["blocks"]
        recordings[video] = {
            "fps": data["fps"], "frames_scanned": int(len(keep)),
            "kept": {block: int((keep & (blocks == block)).sum()) for block in ("train", "validation")},
            "kept_with_small_person": int((keep & (data["smallest"] < SMALL_HEIGHT)).sum()),
            "train_frames": data["frames"][keep & (blocks == "train")].tolist(),
            "validation_frames": data["frames"][keep & (blocks == "validation")].tolist()}
    indoor = json.loads((OUT / "indoor_counts.json").read_text(encoding="utf-8")) if (OUT / "indoor_counts.json").is_file() else {}
    manifest = {
        "teacher": {"model": TEACHER, "sha256": extract.MODELS[TEACHER], "imgsz": TEACHER_IMGSZ, "conf": TEACHER_CONF,
                    "test_time_augmentation": "horizontal flip, by hand: Ultralytics has no augment=True for pose",
                    "person_conf": PERSON_CONF, "joint_conf": JOINT_CONF},
        "sampling": {"scan_stride": SCAN_STRIDE, "keep_stride": KEEP_STRIDE, "shot_stride": SHOT_STRIDE,
                     "shot_window_s": [-SHOT_BEFORE_S, SHOT_AFTER_S], "small_height": SMALL_HEIGHT, "stored_width": STORED_WIDTH},
        "blocks": {"validation_s": {k: list(map(list, v)) for k, v in VALIDATION_BLOCKS.items()},
                   "reserved_s": reserved_ranges(), "gap_s": GAP_S},
        "counts": {name: label_counts(OUT / "labels" / name) for name in ("own_train", "own_val", "indoor_train")
                   if (OUT / "labels" / name).is_dir()},
        "recordings": recordings, "trackid_training_clips": indoor}
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")
    log(json.dumps(manifest["counts"]))
    return manifest


# ---------------------------------------------------------------- training

def run_name(recipe, imgsz):
    return f"distill-{recipe.replace('+', '-')}-{imgsz}"


def write_data_yaml(recipe):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{recipe.replace('+', '-')}.yaml"
    train = ", ".join(RECIPES[recipe])
    path.write_text(f"path: {OUT.as_posix()}\ntrain: [{train}]\nval: images/own_val\nkpt_shape: [17, 3]\n"
                    f"flip_idx: {trackid.COCO_FLIP}\nnames:\n  0: person\n", encoding="utf-8")
    return path


def train(recipe, imgsz, resume=False, epochs=EPOCHS):
    """Fine-tune the stock COCO weights. Ultralytics defaults, except early stopping that can actually stop."""
    name = run_name(recipe, imgsz)
    last = RUNS / name / "weights/last.pt"
    if resume:
        from ultralytics import YOLO
        YOLO(str(last)).train(resume=True)
    else:
        model = extract.load_model(STUDENT)
        model.train(data=str(write_data_yaml(recipe)), imgsz=imgsz, epochs=epochs, patience=PATIENCE, seed=SEED, device=0,
                    project=str(RUNS), name=name, exist_ok=True)
    best = RUNS / name / "weights/best.pt"
    target = ROOT / ".cache/models" / f"{name}.pt"
    shutil.copyfile(best, target)
    log(f"{name}: sha256 {digest(target)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["scan", "select", "write", "indoor", "manifest", "train"])
    parser.add_argument("--recipe", choices=list(RECIPES), default="own")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.command == "scan":
        scan()
    elif args.command == "select":
        for video in RECORDINGS:
            data, keep = selection(video)
            blocks = data["blocks"]
            log(f"{video}: scanned {len(keep)}, kept train {(keep & (blocks == 'train')).sum()}, validation "
                f"{(keep & (blocks == 'validation')).sum()}, small-person frames {(data['smallest'] < SMALL_HEIGHT).sum()}")
    elif args.command == "write":
        for video in RECORDINGS:
            write_recording(video)
    elif args.command == "indoor":
        write_indoor()
    elif args.command == "manifest":
        write_manifest()
    else:
        train(args.recipe, args.imgsz, args.resume, args.epochs)


if __name__ == "__main__":
    main()
