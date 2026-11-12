"""Task 12b, the data: COCO person keypoints as replay, and teacher labels on more scenes. Pre-registered in docs/pose_plan.md.

Task 12's Lite improved on our court and lost general person detection. The cause is fine-tuning on narrow data without replay.

Sources, none of them locked:
- COCO train2017 person keypoints, about 40% of every epoch, with a fresh draw each epoch (``generality_train``). 1,000 images are held out to
  watch general detection during training. val2017 is the test.
- Own footage: task 12's frames and teacher labels, reused as they are, with their time blocks. The own videos are two long recordings, and the
  blocks already keep the replay clip and the two-player clip out of training.
- TrackID3x3 Indoor training clips: task 12's human + teacher labels. One clip is validation.
- TrackID3x3 Outdoor except IMG_0104: teacher labels on sampled frames, split by video.
- Basketball-51: teacher labels on sampled frames, split by game. The test group of games is never read.

Never read: the 6 Nov session, the online test videos, the reserved own clips and the TrackID3x3 test videos. ``check_lists`` refuses them.

COCO is about 20 GB and 120,000 files, so it can live outside a synced folder: set COURTVISION_COCO to that folder.

Usage: python -m courtvision.pose.generality coco | keypoint-val | outdoor | basketball51 | lists | manifest | all
"""
import argparse
import json
import os
import re
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

from courtvision.pose import distill, extract, trackid
from courtvision.pose.shot_index import ROOT

COCO_ROOT = Path(os.environ.get("COURTVISION_COCO", ROOT / "data/raw/coco2017"))
OUT = distill.OUT / "generality"
BASKETBALL51 = ROOT / "data/raw/basketball51/Basketball_51 dataset"
MANIFEST_JSON = ROOT / "data/pose/generality_manifest.json"
COCO_ZIPS = ("annotations_trainval2017.zip", "val2017.zip", "train2017.zip")
COCO_LICENCE = "Annotations: CC BY 4.0. Images: Flickr terms of use, per cocodataset.org/#termsofuse. Not redistributed here."
COCO_URLS = {name: f"http://images.cocodataset.org/{'annotations' if name.startswith('annotations') else 'zips'}/{name}" for name in COCO_ZIPS}

SEED = 0
REPLAY_SHARE = 0.4
MONITOR_IMAGES = 1000             # of train2017, held out to watch general detection
OUTDOOR_TRAIN_STRIDE, OUTDOOR_VAL_STRIDE = 15, 60     # frames, at 30 fps
OUTDOOR_VAL = ("IMG_0114", "IMG_0115")
INDOOR_VAL = "basket_S6T7_post"
OWN_VAL_STRIDE = 3                # every 3rd own validation frame while training; all of them in the final evaluation
GAME_SHARES = (0.7, 0.15, 0.15)   # train, validation, test games
BASKETBALL_FRAMES = {"train": 3000, "val": 400}
FORBIDDEN = ("session_20261106", "online", trackid.OUTDOOR_VIDEO, f"{trackid.DRONE_VIDEO}.", *trackid.INDOOR_TEST)


def log(message):
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


# ---------------------------------------------------------------- COCO

def coco_line(annotation, width, height):
    """A YOLO pose line of one COCO person, or None for a crowd or an empty box. A person with no keypoints keeps the box, so it isn't
    learned as background. COCO's visibility 0, 1, 2 stays as it is."""
    x, y, w, h = annotation["bbox"]
    x2, y2 = min(x + w, width), min(y + h, height)
    x, y = max(x, 0.0), max(y, 0.0)
    if annotation.get("iscrowd") or x2 <= x or y2 <= y:
        return None
    points = np.array(annotation.get("keypoints", [0] * 51), float).reshape(17, 3)
    return distill.label_lines(np.array([[x, y, x2, y2]]), points[None], points[None, :, 2].astype(int), width, height)[0]


def coco_labels(annotations):
    """{file name: lines} of the images with at least one person with keypoints, as in the standard pose split."""
    images = {image["id"]: image for image in annotations["images"]}
    people, keep = {}, set()
    for annotation in annotations["annotations"]:
        image = images[annotation["image_id"]]
        line = coco_line(annotation, image["width"], image["height"])
        if line is not None:
            people.setdefault(image["id"], []).append(line)
            keep.update([image["id"]] if annotation.get("num_keypoints", 0) > 0 else [])
    return {images[key]["file_name"]: people[key] for key in sorted(keep)}


def write_coco():
    """Unpack COCO, and write labels beside the images."""
    for name in COCO_ZIPS:
        folder = COCO_ROOT / ("images" if name != COCO_ZIPS[0] else "")
        done = COCO_ROOT / f"{name}.unpacked"
        if done.is_file():
            continue
        with zipfile.ZipFile(COCO_ROOT / name) as archive:
            archive.extractall(folder)
        done.write_text("done\n", encoding="utf-8")
        log(f"unpacked {name}")
    for split in ("train2017", "val2017"):
        table = coco_labels(json.loads((COCO_ROOT / f"annotations/person_keypoints_{split}.json").read_text(encoding="utf-8")))
        folder = COCO_ROOT / "labels" / split
        folder.mkdir(parents=True, exist_ok=True)
        for name, lines in table.items():
            (folder / f"{Path(name).stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        log(f"{split}: {len(table)} images with labelled people")


def has_keypoints(line):
    """True for a label line with at least one visible joint."""
    return any(int(float(value)) > 0 for value in line.split()[7::3])


def write_keypoint_val():
    """val2017 with only the people who have keypoints, for a sensitivity row. COCO's own evaluation ignores people with no keypoints, while
    Ultralytics' pose metric counts them as missed, as an OKS with no joints can't match. Images are hard links, so nothing is copied."""
    root = COCO_ROOT / "keypoints_only"
    (root / "images/val2017").mkdir(parents=True, exist_ok=True)
    (root / "labels/val2017").mkdir(parents=True, exist_ok=True)
    people = kept = 0
    for path in sorted((COCO_ROOT / "labels/val2017").glob("*.txt")):
        lines = path.read_text(encoding="utf-8").splitlines()
        mine = [line for line in lines if has_keypoints(line)]
        people, kept = people + len(lines), kept + len(mine)
        (root / "labels/val2017" / path.name).write_text("\n".join(mine) + "\n", encoding="utf-8")
        target = root / "images/val2017" / f"{path.stem}.jpg"
        if not target.is_file():
            os.link(COCO_ROOT / "images/val2017" / f"{path.stem}.jpg", target)
    write_yaml("val_coco_keypoints", OUT / "train.txt", write_list("val_coco_keypoints", image_files(root / "images/val2017")))
    log(f"val2017: {kept} of {people} labelled people have keypoints")


# ---------------------------------------------------------------- teacher labels on sampled frames

def write_frames(model, images, names, folder):
    """Teacher labels for frames of one size. The image is stored no wider than ``STORED_WIDTH``; labels are relative."""
    (OUT / "images" / folder).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / folder).mkdir(parents=True, exist_ok=True)
    height, width = images[0].shape[:2]
    for image, name, found in zip(images, names, distill.teacher_labels(model, images)):
        lines = distill.teacher_lines(found[0], found[1], found[2], width, height)
        scale = min(1.0, distill.STORED_WIDTH / width)
        small = image if scale == 1.0 else cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(OUT / "images" / folder / f"{name}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (OUT / "labels" / folder / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def outdoor_videos():
    """{video stem: "train" or "val"} of the Outdoor videos, without the test video."""
    stems = sorted(path.stem for path in trackid.OUTDOOR_VIDEOS.glob("*.MOV"))
    return {stem: "val" if stem in OUTDOOR_VAL else "train" for stem in stems if stem != trackid.OUTDOOR_VIDEO}


def write_outdoor(model=None):
    model = model or extract.load_model(distill.TEACHER)
    for stem, side in outdoor_videos().items():
        folder, stride = f"outdoor_{side}", OUTDOOR_VAL_STRIDE if side == "val" else OUTDOOR_TRAIN_STRIDE
        done = OUT / f"{stem}.done"
        if done.is_file():
            continue
        capture, batch, names, frame, started = cv2.VideoCapture(str(trackid.OUTDOOR_VIDEOS / f"{stem}.MOV")), [], [], 0, time.perf_counter()
        while True:
            if frame % stride:
                if not capture.grab():
                    break
            else:
                ok, image = capture.read()
                if not ok:
                    break
                batch.append(image)
                names.append(f"{stem}_{frame:06d}")
                if len(batch) == distill.TEACHER_BATCH:
                    write_frames(model, batch, names, folder)
                    batch, names = [], []
            frame += 1
        if batch:
            write_frames(model, batch, names, folder)
        capture.release()
        done.write_text(f"{frame}\n", encoding="utf-8")
        log(f"{stem}: {frame // stride} frames, {side}, {(time.perf_counter() - started) / 60:.1f} min")


def game_of(name):
    """The game of a Basketball-51 clip: 3p1_v108_001141_x264 -> v108."""
    return re.search(r"_(v\d+)_", name).group(1)


def split_games(games, seed=SEED):
    """{game: "train", "val" or "test"}, by a seeded shuffle of the sorted games."""
    games = sorted(set(games))
    order = np.random.default_rng(seed).permutation(len(games))
    train = round(GAME_SHARES[0] * len(games))
    val = round(GAME_SHARES[1] * len(games))
    return {games[i]: "train" if rank < train else "val" if rank < train + val else "test" for rank, i in enumerate(order)}


def basketball_clips():
    """{"train": clip paths, "val": clip paths, "test": clip paths}, sorted."""
    clips = sorted(BASKETBALL51.glob("*/*.mp4"))
    sides = split_games(game_of(clip.name) for clip in clips)
    return {side: [clip for clip in clips if sides[game_of(clip.name)] == side] for side in ("train", "val", "test")}


def write_basketball(model=None):
    """One frame from each sampled clip, at a seeded place in the middle of the clip. The test games are never opened."""
    if not BASKETBALL51.is_dir():
        log("no Basketball-51 here")
        return
    model = model or extract.load_model(distill.TEACHER)
    clips = basketball_clips()
    for side, count in BASKETBALL_FRAMES.items():
        done = OUT / f"basketball51_{side}.done"
        if done.is_file():
            continue
        rng = np.random.default_rng([SEED, len(side)])
        chosen = rng.permutation(len(clips[side]))[:count]
        batches, written = {}, 0
        for index in chosen:
            clip = clips[side][index]
            capture = cv2.VideoCapture(str(clip))
            total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            place = rng.uniform(0.2, 0.8)
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(place * total))
            ok, image = capture.read()
            capture.release()
            if not ok:
                continue
            batch = batches.setdefault(image.shape, ([], []))
            batch[0].append(image)
            batch[1].append(f"{clip.stem}_{int(place * total):04d}")
            if len(batch[0]) == distill.TEACHER_BATCH:
                write_frames(model, *batch, f"basketball51_{side}")
                written += len(batch[0])
                batches.pop(image.shape)
        for batch in batches.values():
            write_frames(model, *batch, f"basketball51_{side}")
            written += len(batch[0])
        done.write_text(f"{written}\n", encoding="utf-8")
        log(f"Basketball-51 {side}: {written} frames")


# ---------------------------------------------------------------- image lists

def image_files(folder):
    return sorted(str(path) for path in Path(folder).glob("*.jpg"))


def coco_images(split):
    """Images of a COCO split with labels, as paths."""
    return [str(COCO_ROOT / "images" / split / f"{path.stem}.jpg") for path in sorted((COCO_ROOT / "labels" / split).glob("*.txt"))]


def monitor_images(images, seed=SEED):
    return sorted(np.random.default_rng([seed, 12]).choice(images, MONITOR_IMAGES, replace=False).tolist())


def is_coco(path):
    return Path(path).parent.name == "train2017"


def check_lists(*lists):
    """Refuse a list holding anything locked."""
    for paths in lists:
        for path in paths:
            name = str(path).replace("\\", "/").rsplit("/", 1)[-1]
            parts = str(path).replace("\\", "/")
            if any(token in name for token in FORBIDDEN) or "session_20261106" in parts or "/online/" in parts:
                raise ValueError(f"a locked file is in a list: {name}")


def scene_lists():
    """{"train": [...], "val": {source: [...]}} of the scene images, without COCO."""
    distilled = distill.OUT / "images"
    indoor = image_files(distilled / "indoor_train")
    train = [*image_files(distilled / "own_train"), *[path for path in indoor if INDOOR_VAL not in path], *image_files(OUT / "images/outdoor_train"),
             *image_files(OUT / "images/basketball51_train")]
    val = {"own": image_files(distilled / "own_val"), "indoor": [path for path in indoor if INDOOR_VAL in path], "outdoor": image_files(OUT / "images/outdoor_val"),
           "basketball51": image_files(OUT / "images/basketball51_val")}
    return {"train": train, "val": val}


def write_list(name, paths):
    path = OUT / f"{name}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(paths) + "\n", encoding="utf-8")
    return path


def write_yaml(name, train, val):
    path = OUT / f"{name}.yaml"
    path.write_text(f"path: {OUT.as_posix()}\ntrain: {Path(train).as_posix()}\nval: {Path(val).as_posix()}\nkpt_shape: [17, 3]\nflip_idx: {trackid.COCO_FLIP}\nnames:\n  0: person\n", encoding="utf-8")
    return path


def write_lists():
    """The training list, the validation list used while training, and one list per validation source for the evaluation."""
    scenes = scene_lists()
    coco = coco_images("train2017")
    monitor = monitor_images(coco)
    replay = sorted(set(coco) - set(monitor))
    during = [*scenes["val"]["own"][::OWN_VAL_STRIDE], *scenes["val"]["indoor"], *scenes["val"]["outdoor"], *scenes["val"]["basketball51"], *monitor]
    check_lists(scenes["train"], replay, during, *scenes["val"].values())
    train_file, val_file = write_list("train", [*scenes["train"], *replay]), write_list("val", during)
    write_yaml("generality", train_file, val_file)
    for source, paths in scenes["val"].items():
        write_yaml(f"val_{source}", train_file, write_list(f"val_{source}", paths))
    write_yaml("val_coco", train_file, write_list("val_coco", coco_images("val2017")))
    log(f"train: {len(scenes['train'])} scene images + {len(replay)} COCO; validation {len(during)}")


# ---------------------------------------------------------------- manifest

def checksums(path=None):
    """The sha256 of each COCO zip, from the file the download left, or None."""
    source = path or COCO_ROOT / "sha256.txt"
    if not source.is_file():
        return None
    rows = [line.split() for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {row[1].lstrip("*"): row[0] for row in rows}


def write_manifest():
    """Provenance, counts, and which video or game went where. No image and no local path."""
    scenes, coco = scene_lists(), coco_images("train2017")
    sides = split_games(game_of(clip.name) for clip in sorted(BASKETBALL51.glob("*/*.mp4")))
    counts = {folder: distill.label_counts(root / "labels" / folder) for root, folders in ((distill.OUT, ("own_train", "own_val", "indoor_train")), (OUT, ("outdoor_train", "outdoor_val", "basketball51_train", "basketball51_val")))
              for folder in folders}
    counts["coco_train2017"] = distill.label_counts(COCO_ROOT / "labels/train2017")
    counts["coco_val2017"] = distill.label_counts(COCO_ROOT / "labels/val2017")
    manifest = {
        "coco": {"source": "cocodataset.org, person keypoints 2017", "urls": COCO_URLS, "sha256": checksums(), "licence": COCO_LICENCE,
                 "fetched": time.strftime("%Y-%m-%d"), "replay_share_of_each_epoch": REPLAY_SHARE, "held_out_of_train2017": MONITOR_IMAGES,
                 "use": "train2017: replay, drawn afresh each epoch. val2017: test only."},
        "teacher": {"model": distill.TEACHER, "sha256": extract.MODELS[distill.TEACHER], "imgsz": distill.TEACHER_IMGSZ, "conf": distill.TEACHER_CONF,
                    "person_conf": distill.PERSON_CONF, "joint_conf": distill.JOINT_CONF, "test_time_augmentation": "horizontal flip, as in task 12"},
        "splits": {"own": "task 12's time blocks, in data/pose/distill_manifest.json", "indoor_validation_clip": INDOOR_VAL, "outdoor": outdoor_videos(),
                   "outdoor_stride_frames": {"train": OUTDOOR_TRAIN_STRIDE, "val": OUTDOOR_VAL_STRIDE},
                   "basketball51": {"seed": SEED, "shares": GAME_SHARES, "games": sides, "frames_per_clip": 1, "frames_wanted": BASKETBALL_FRAMES},
                   "own_validation_stride_while_training": OWN_VAL_STRIDE},
        "never_read": ["6 Nov session", "online test videos", "reserved own clips", "TrackID3x3 test videos: Indoor S4 and S5, Outdoor IMG_0104, Drone"],
        "counts": counts, "epoch": {"scene_images": len(scenes["train"]), "coco_images_available": len(coco) - MONITOR_IMAGES,
                                    "coco_images_each_epoch": round(len(scenes["train"]) * REPLAY_SHARE / (1 - REPLAY_SHARE))}}
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")
    log(json.dumps(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["coco", "keypoint-val", "outdoor", "basketball51", "lists", "manifest", "all"])
    args = parser.parse_args()
    if args.command in ("coco", "all"):
        write_coco()
    if args.command == "keypoint-val":
        write_keypoint_val()
    if args.command in ("outdoor", "all"):
        write_outdoor()
    if args.command in ("basketball51", "all"):
        write_basketball()
    if args.command in ("lists", "all"):
        write_lists()
    if args.command in ("manifest", "all"):
        write_manifest()


if __name__ == "__main__":
    main()
