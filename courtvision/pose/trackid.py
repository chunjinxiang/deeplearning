"""TrackID3x3 as a human-labelled test of pose estimators (task 12, pose_02 section 7).

TrackID3x3 (Yamada et al., 2025, https://github.com/open-starlab/TrackID3x3): 3x3 basketball, Indoor (720p),
Outdoor (4K) and Drone (4K), CC BY 4.0. Six on-court players have boxes in every frame, and 10 keypoints in some
frames. Videos are on the authors' Google Drive and the labels are in the GitHub repo, so the two are fetched
separately; the folder a teammate supplied (``OUTDOOR_VIDEOS``) has the 12 Outdoor videos only.

What is labelled decides the split. Outdoor keypoints exist for one video, the first 3,600 frames of IMG_0104, so
that video is all test. The 13 labelled Indoor clips are split by video, keeping sessions apart: S6 trains, S4 and
S5 test. There is no official split. Test videos are reserved for testing pose estimators: no task may train on them.

The 10 keypoints are head, left and right shoulder, elbow, wrist, hip midpoint, and left and right ankle. They have
no visibility flag. Head and hip midpoint have no COCO joint, so they get visibility 0, as do all unlabelled joints.

Usage: python -m courtvision.pose.trackid fetch | provenance | split | check
"""
import argparse
import hashlib
import json
import re
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from courtvision.pose.shot_index import ROOT, digest

OUTDOOR_VIDEOS = ROOT / "data/raw/trackid3v3"         # the supplied folder, spelled "3v3" on disk
LABELS = ROOT / "data/raw/trackid3x3_labels"          # ground_truth/ from the repo at REPO_COMMIT
INDOOR_VIDEOS = ROOT / "data/raw/trackid3x3_indoor"
DRONE_VIDEOS = ROOT / "data/raw/trackid3x3_drone"
PROVENANCE_JSON = ROOT / "data/pose/trackid3x3_provenance.json"
MANIFEST_CSV = ROOT / "data/pose/trackid3x3_manifest.csv"
SPLIT_JSON = ROOT / "data/pose/trackid3x3_split.json"

REPO = "open-starlab/TrackID3x3"
REPO_COMMIT = "9822a3dde59fc80fbb5eaacd443e79e8b059d94e"
RAW_URL = f"https://raw.githubusercontent.com/{REPO}/{REPO_COMMIT}/"
DRIVE_FOLDER = "1aWqMwQKr5xKMjqms7-raYluSlxPsGvwX"
DRIVE_INDOOR_FOLDER = "1q0L_Mmf5cwb-Yv51NTjgQcF12Is0fYCB"
DRIVE_DRONE_1_1 = "1Xd5dcy3N5SyvdQ887lownjvL38fLl5JD"
USER_AGENT = "courtvision-pose"
DRONE_VIDEO = "1-1"
DRONE_OFFSET = 0                 # label frame_N is frame N + DRONE_OFFSET of 1-1.mov

OUTDOOR_VIDEO = "IMG_0104"
INDOOR_TRAIN = tuple(f"basket_S6T{trial}_post" for trial in range(1, 8))
INDOOR_TEST = ("basket_S4T4_post", "basket_S4T6_post", "basket_S4T7_post",
               "basket_S5T4_post", "basket_S5T5_post", "basket_S5T7_post")

# TrackID index -> COCO-17 index, for the joints both skeletons have.
TO_COCO = {1: 5, 2: 6, 3: 7, 4: 8, 5: 9, 6: 10, 8: 15, 9: 16}
SHARED_COCO = sorted(TO_COCO.values())                # the 8 joints every comparison uses
HEAD, HIP = 0, 7
COCO_FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def to_coco(points):
    """TrackID keypoints [10, 2] -> COCO [17, 3] (x, y, visibility): 2 on the shared joints, 0 elsewhere."""
    points = np.asarray(points, float)
    coco = np.zeros((17, 3))
    for source, target in TO_COCO.items():
        coco[target] = [points[source, 0], points[source, 1], 2.0]
    return coco


def indoor_clips():
    return (*INDOOR_TRAIN, *INDOOR_TEST)


def pose_path(source, video=None):
    """Label file of one Outdoor or Indoor video."""
    return LABELS / {"outdoor": "Outdoor/pose/IMG_0104_.json", "indoor": f"Indoor/pose/{video}.json"}[source]


def mot_path(source, video=None):
    return LABELS / {"outdoor": "Outdoor/MOT/IMG_0104.txt", "indoor": f"Indoor/MOT/{video}.txt"}[source]


def video_path(source, video=None):
    return {"outdoor": OUTDOOR_VIDEOS / f"{OUTDOOR_VIDEO}.MOV", "indoor": INDOOR_VIDEOS / f"{video}.mp4",
            "drone": DRONE_VIDEOS / f"{video}.mov"}[source]


def load_pose(path):
    """{zero-based frame: {player name: keypoints [10, 2]}} from one label file."""
    annotations = json.loads(Path(path).read_text(encoding="utf-8"))["annotations"]
    return {int(frame.split("_")[1]): {name: np.asarray(points, float) for name, points in people.items()}
            for frame, people in annotations.items()}


def load_drone():
    """{frame of 1-1.mov: {player name: keypoints [10, 2]}}. The files name no video; ``DRONE_OFFSET`` and the video were
    found by the alignment check."""
    labels = {}
    for path in (LABELS / "Drone/pose").glob("frame_*.json"):
        annotations = json.loads(path.read_text(encoding="utf-8"))["annotations"]
        labels[int(path.stem.split("_")[1]) + DRONE_OFFSET] = {name: np.asarray(points, float) for name, points in annotations.items()}
    return labels


def labels_of(source, video=None):
    return load_drone() if source == "drone" else load_pose(pose_path(source, video))


def boxes_of(source, video=None):
    """MOT boxes per frame. Drone MOT files are per segment and not numbered like the keypoints, so there are none here;
    scoring then takes the box from the keypoints."""
    return {} if source == "drone" else load_mot(mot_path(source, video))


def load_mot(path):
    """Boxes per zero-based frame, from a MOT file (one-based frames): {frame: array [n, 4] of x1, y1, x2, y2}."""
    rows = np.loadtxt(path, delimiter=",", ndmin=2)
    frames = rows[:, 0].astype(int) - 1
    boxes = rows[:, 2:6].copy()
    boxes[:, 2:] += boxes[:, :2]
    return {int(frame): boxes[frames == frame] for frame in np.unique(frames)}


def extent(points):
    """Box around keypoints [n, 2]."""
    points = np.asarray(points, float)
    return np.array([points[:, 0].min(), points[:, 1].min(), points[:, 0].max(), points[:, 1].max()])


def person_box(points, boxes):
    """The MOT box of one person: the box holding most of the keypoints, the smallest if tied; None if no box holds
    more than half of them."""
    points = np.asarray(points, float)
    if not len(boxes):
        return None
    inside = ((points[:, 0, None] >= boxes[:, 0]) & (points[:, 0, None] <= boxes[:, 2])
              & (points[:, 1, None] >= boxes[:, 1]) & (points[:, 1, None] <= boxes[:, 3])).sum(0)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    best = max(range(len(boxes)), key=lambda i: (inside[i], -area[i]))
    return boxes[best] if inside[best] > len(points) / 2 else None


def split_table():
    """The fixed split. Outdoor: only IMG_0104 has keypoints, so it is all test. Indoor: by video and session."""
    return {
        "note": "Test videos are reserved for testing pose estimators: no task may train on them. No official split "
                "exists. Only videos with human keypoints appear here.",
        "train": {"indoor": list(INDOOR_TRAIN), "outdoor": []},
        "test": {"indoor": list(INDOOR_TEST), "outdoor": [OUTDOOR_VIDEO]},
        "extra": {"drone": "evaluated only if its video can be fetched and aligned; never in the decision rule"},
        "unused": "the other 11 Outdoor videos have no keypoints",
    }


# ---------------------------------------------------------------- fetching

def download(url, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=300) as response, open(partial, "wb") as f:
        while chunk := response.read(1 << 20):
            f.write(chunk)
    partial.replace(target)


def drive_files(folder):
    """{file name: Drive id} of a public folder."""
    request = urllib.request.Request(f"https://drive.google.com/embeddedfolderview?id={folder}",
                                     headers={"User-Agent": "Mozilla/5.0"})
    page = urllib.request.urlopen(request, timeout=60).read().decode("utf-8")
    found = re.findall(r'<a href="https://drive\.google\.com/file/d/([^/]+)/[^"]*"[^>]*>.*?flip-entry-title">([^<]+)<', page, flags=re.S)
    return {name: identifier for identifier, name in found}


def drive_url(identifier):
    return f"https://drive.usercontent.google.com/download?id={identifier}&export=download"


def is_video(path):
    capture = cv2.VideoCapture(str(path))
    ok = capture.isOpened() and capture.read()[0]
    capture.release()
    return ok


def fetch(log=print):
    """Labels from the repo at the pinned commit, and the 13 labelled Indoor clips from the authors' Drive."""
    for source, name in [("outdoor", None)] + [("indoor", clip) for clip in indoor_clips()]:
        for path in (pose_path(source, name), mot_path(source, name)):
            if not path.is_file():
                download(RAW_URL + "ground_truth/" + path.relative_to(LABELS).as_posix(), path)
    log(f"labels: {sum(1 for p in LABELS.rglob('*') if p.is_file())} files")
    identifiers = drive_files(DRIVE_INDOOR_FOLDER)
    fetched = {}
    for clip in indoor_clips():
        target = video_path("indoor", clip)
        fetched[clip] = identifiers[f"{clip}.mp4"]
        if not target.is_file():
            download(drive_url(fetched[clip]), target)
            if not is_video(target):
                target.unlink()
                raise RuntimeError(f"{clip}: Drive did not return a video (quota page?)")
            time.sleep(0.5)
    log(f"indoor: {len(fetched)} clips")
    (INDOOR_VIDEOS / "drive_ids.json").write_text(json.dumps(fetched, indent=1) + "\n", encoding="utf-8")


def manifest_rows():
    rows = []
    for path in sorted(OUTDOOR_VIDEOS.glob("*.MOV")):
        rows.append(("outdoor_video", path.name, f"{REPO} Drive videos/Outdoor", path))
    for clip in indoor_clips():
        rows.append(("indoor_video", f"{clip}.mp4", f"{REPO} Drive videos/Indoor/raw", video_path("indoor", clip)))
    for path in sorted(p for p in LABELS.rglob("*") if p.is_file() and "Drone/pose" not in p.as_posix()):
        rows.append(("labels", path.relative_to(LABELS).as_posix(), f"{REPO} ground_truth at {REPO_COMMIT[:12]}", path))
    drone = video_path("drone", DRONE_VIDEO)
    if drone.is_file():
        rows.append(("drone_video", drone.name, f"{REPO} Drive videos/Drone", drone))
    return rows


def drone_label_summary():
    """One manifest row for the 500 small Drone label files: total size and a hash over their hashes."""
    paths = sorted((LABELS / "Drone/pose").glob("frame_*.json"))
    combined = hashlib.sha256("".join(digest(path) for path in paths).encode()).hexdigest()
    return len(paths), sum(path.stat().st_size for path in paths), combined


def write_provenance(inventory=None, log=print):
    """The manifest (every file, size, sha256) and the provenance record. ``inventory``: {name: sha256} of a
    teammate's listing of the Outdoor files, to compare with."""
    rows = [(kind, name, source, path.stat().st_size, digest(path), path) for kind, name, source, path in manifest_rows()]
    lines = ["kind,file,source,bytes,sha256"] + [f"{k},{n},{s},{b},{h}" for k, n, s, b, h, _ in rows]
    drone_files, drone_bytes, drone_hash = drone_label_summary()
    if drone_files:
        lines.append(f"drone_labels,Drone/pose ({drone_files} frame_*.json; sha256 of their sha256s in name order),"
                     f"{REPO} ground_truth at {REPO_COMMIT[:12]},{drone_bytes},{drone_hash}")
    MANIFEST_CSV.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    outdoor = {n: h for k, n, _, _, h, _ in rows if k == "outdoor_video"}
    matches = sum(outdoor[n] == h for n, h in (inventory or {}).items() if n in outdoor)
    identifiers = json.loads((INDOOR_VIDEOS / "drive_ids.json").read_text(encoding="utf-8"))
    earlier = json.loads(PROVENANCE_JSON.read_text(encoding="utf-8")) if PROVENANCE_JSON.is_file() else {}
    record = {
        "dataset": "TrackID3x3", "paper": "Yamada et al., TrackID3x3: A Dataset for 3x3 Basketball Player Tracking and "
                                          "Identification, MMSports 2025, arXiv:2503.18282v2",
        "repository": f"https://github.com/{REPO}", "version": f"no release tag; ground_truth at commit {REPO_COMMIT}",
        "drive_folder": f"https://drive.google.com/drive/folders/{DRIVE_FOLDER}",
        "licence": "Dataset: CC BY 4.0, per the repository README. Repository code has its own licences; none is used here.",
        "fetched": time.strftime("%Y-%m-%d"),
        "outdoor_videos": {"how": "supplied from a teammate's copy, folder data/raw/trackid3v3 (spelled 3v3 on disk)",
                           "files": len(outdoor), "bytes": sum(b for k, _, _, b, _, _ in rows if k == "outdoor_video"),
                           "sha256_matching_teammate_inventory": f"{matches} of {len(inventory or {})}"},
        "indoor_videos": {"how": "downloaded from the authors' Drive: only the 13 clips with keypoints",
                          "files": len(identifiers), "bytes": sum(b for k, _, _, b, _, _ in rows if k == "indoor_video"),
                          "drive_ids": identifiers},
        "drone": {"how": "one video downloaded from the authors' Drive, an extra outside the decision rule. The 500 label "
                         "files name no video; 1-1.mov was found to fit by the alignment check",
                  "video": f"{DRONE_VIDEO}.mov", "drive_id": DRIVE_DRONE_1_1, "label_files": drone_files,
                  "frame_offset": DRONE_OFFSET,
                  "boxes": "none usable: Drone MOT files are per segment, so box height comes from the keypoints"},
        "labels": {"how": "downloaded from the repository at the pinned commit, pose and MOT files of the videos used",
                   "files": sum(k == "labels" for k, *_ in rows), "bytes": sum(b for k, _, _, b, _, _ in rows if k == "labels")},
        "not_available": ["Outdoor keypoints exist for IMG_0104 only (frames 0-3599); the other 11 Outdoor videos have none",
                          "the supplied folder had no labels, no Indoor and no Drone videos",
                          "Indoor has keypoints on 13 of 42 clips",
                          "no official train/test split for pose",
                          "keypoints have no visibility flag, so occluded joints are labelled too"],
        "raw_data": "not committed: data/raw/ is git-ignored; data/pose/trackid3x3_manifest.csv lists every file",
    }
    for key in ("alignment_check",):
        if key in earlier:
            record[key] = earlier[key]
    PROVENANCE_JSON.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    log(f"provenance: {len(rows)} files, Outdoor sha256 matches teammate inventory {matches} of {len(inventory or {})}")
    return record


def frames_at(path, wanted):
    """{frame: image} for the wanted frame numbers, decoded in order rather than by seeking."""
    capture, wanted, images, frame = cv2.VideoCapture(str(path)), set(wanted), {}, 0
    last = max(wanted)
    while frame <= last:
        if frame in wanted:
            ok, image = capture.read()
            if ok:
                images[frame] = image
        else:
            ok = capture.grab()
        if not ok:
            break
        frame += 1
    capture.release()
    return images, frame


def nearest_error(points, detections, order=SHARED_COCO):
    """Mean distance on the shared joints from labelled points [8, 2] to the nearest detection [n, 17, 3]."""
    if not len(detections):
        return np.inf
    return float(np.linalg.norm(detections[:, order, :2] - points, axis=2).mean(1).min())


def check_alignment(source, video, frames, model, offsets=(-1, 0, 1), imgsz=1280):
    """Label against the model's keypoints in frames at each offset. Returns per offset the median error in box
    heights, and at offset 0 how often the left-right swapped reading fits better, plus how many people have a box."""
    labels, boxes = load_pose(pose_path(source, video)), load_mot(mot_path(source, video))
    wanted = sorted({f + o for f in frames for o in offsets if f + o >= 0})
    images, decoded = frames_at(video_path(source, video), wanted)
    results = {o: [] for o in offsets}
    swapped_better, people, boxed = 0, 0, 0
    swapped = [COCO_FLIP[j] for j in SHARED_COCO]
    for frame in frames:
        for name, points in labels[frame].items():
            people += 1
            shared = points[list(TO_COCO)]
            box = person_box(points, boxes.get(frame, np.zeros((0, 4))))
            boxed += box is not None
            height = (box[3] - box[1]) if box is not None else np.ptp(points[:, 1]) * 1.1
            for offset in offsets:
                if frame + offset not in images:
                    continue
                result = model.predict(images[frame + offset], imgsz=imgsz, conf=0.25, device="cuda:0", verbose=False)[0]
                detections = result.keypoints.data.cpu().numpy() if len(result.boxes) else np.zeros((0, 17, 3))
                results[offset].append(nearest_error(shared, detections) / height)
                if offset == 0:
                    swapped_better += nearest_error(shared, detections, swapped) < nearest_error(shared, detections)
    return {"median_error_box_heights": {o: round(float(np.median(v)), 4) for o, v in results.items()},
            "swapped_better": round(swapped_better / people, 4), "people": people, "with_mot_box": round(boxed / people, 4),
            "decoded_to_frame": decoded}


def check_drone(model, count=40, offsets=(-1, 0, 1)):
    """Label against detections on 1-1.mov at each frame offset, with height from the keypoints."""
    labels = {int(p.stem.split("_")[1]): p for p in (LABELS / "Drone/pose").glob("frame_*.json")}
    chosen = [sorted(labels)[int(i)] for i in np.linspace(3, len(labels) - 1, count)]
    images, _ = frames_at(video_path("drone", DRONE_VIDEO), sorted({f + o for f in chosen for o in offsets}))
    errors = {o: [] for o in offsets}
    for frame in chosen:
        people = json.loads(labels[frame].read_text(encoding="utf-8"))["annotations"]
        for offset in offsets:
            result = model.predict(images[frame + offset], imgsz=1920, conf=0.25, device="cuda:0", verbose=False)[0]
            found = result.keypoints.data.cpu().numpy() if len(result.boxes) else np.zeros((0, 17, 3))
            for points in people.values():
                points = np.asarray(points, float)
                errors[offset].append(nearest_error(points[list(TO_COCO)], found) / (np.ptp(points[:, 1]) * 1.1))
    return {"median_error_box_heights": {o: round(float(np.median(v)), 4) for o, v in errors.items()},
            "frames": count, "imgsz": 1920}


def alignment(log=print):
    from courtvision.pose import extract
    model = extract.load_model("yolo11m-pose")
    report = {"drone_1_1": check_drone(model)}
    log(f"drone: {report['drone_1_1']}")
    report["outdoor"] = check_alignment("outdoor", None, [int(f) for f in np.linspace(5, 3590, 200)], model)
    log(f"outdoor: {report['outdoor']}")
    for clip in indoor_clips():
        count = len(load_pose(pose_path("indoor", clip)))
        report[clip] = {**check_alignment("indoor", clip, [int(f) for f in np.linspace(2, count - 3, 15)], model),
                        "labelled_frames": count}
        log(f"{clip}: {report[clip]}")
    record = json.loads(PROVENANCE_JSON.read_text(encoding="utf-8"))
    record["alignment_check"] = {"method": "yolo11m-pose at 1280 px; nearest detection to each labelled person; frames "
                                           "decoded in order; error in MOT box heights", **report}
    PROVENANCE_JSON.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")


def write_split():
    SPLIT_JSON.write_text(json.dumps(split_table(), indent=1) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["fetch", "provenance", "split", "check"])
    parser.add_argument("--inventory", default=None, help="CSV of a teammate's listing, with video_id and sha256 columns")
    args = parser.parse_args()
    if args.command == "fetch":
        fetch()
    elif args.command == "provenance":
        inventory = None
        if args.inventory:
            import pandas as pd
            table = pd.read_csv(args.inventory)
            inventory = dict(zip(table.video_id, table.sha256))
        write_provenance(inventory)
    elif args.command == "check":
        alignment()
    else:
        write_split()


if __name__ == "__main__":
    main()
