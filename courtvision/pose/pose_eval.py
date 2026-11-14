"""Pose estimators against human keypoints (TrackID3x3) and on still players (task 12, pose_02 section 7).

Only the 8 joints TrackID3x3 shares with COCO are scored. Detections are assigned to the labelled people of a frame by
highest OKS. **A person with no detection counts as all joints wrong**, because missing distant players is what task 12
is meant to fix. Extra detections are not penalised, so detections per frame are reported beside the scores.

- PCK at alpha: share of joints within alpha x the person's box height.
- OKS-style mean: COCO's formula with COCO's sigmas on the 8 joints, with the box area as the scale.

Confidence intervals are paired bootstraps over images, as agreed, and also over 2-second blocks: consecutive frames
are nearly duplicates, so the image intervals are too narrow.

Jitter: keypoint wobble on still-standing players, on the two validation clips, as the root mean square second difference
of each joint in box heights. Still windows are found from Accurate, so every model is measured on the same frames.

Usage: python -m courtvision.pose.pose_eval trackid [--models ...] | report [--models ...] | jitter | review [--student own-960]
"""
import argparse
import json
import time

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from courtvision.pose import distill, extract, trackid
from courtvision.pose.shot_index import ROOT

EVAL = distill.OUT / "eval"
SIGMAS = {5: 0.079, 6: 0.079, 7: 0.072, 8: 0.072, 9: 0.062, 10: 0.062, 15: 0.089, 16: 0.089}    # COCO keypoint sigmas
ALPHAS = (0.05, 0.1)
BLOCK_S = 2.0
RESAMPLES = 2000
DETECTION_CONF = 0.25           # as in the app
BATCH = 16
REVIEW_CSV = ROOT / "data/pose/distill_review.csv"
JITTER_CLIPS = ("practice_session_02_camera_a_first_180s_cfr30.mp4", "practice_session_01_camera_a_training_360_540_cfr30.mp4")
JITTER_WINDOW = 30              # frames
STILL_LIMIT = 0.08              # box heights a joint may move in a window for the player to count as still
MATCH_OKS = 0.1                 # a detection counts as finding a person only above this; assignment alone pairs anything
# name: (weights, input size); "teacher" runs with the flip, as it does for the labels.
MODELS = {"stock-n-960": ("yolo11n-pose", 960), "stock-n-640": ("yolo11n-pose", 640),
          "own-960": ("distill-own-960", 960), "own-at-640": ("distill-own-960", 640),
          "own+trackid-960": ("distill-own-trackid-960", 960), "own+trackid-at-640": ("distill-own-trackid-960", 640),
          "own+trackid-640": ("distill-own-trackid-640", 640),
          "stock-m-1280": ("yolo11m-pose", 1280), "teacher-1920": ("yolo11x-pose", 1920)}
JITTER_MODELS = ("stock-m-1280", "stock-n-960", "own-960", "own+trackid-960")


def load_detector(weights):
    if weights in extract.MODELS:
        return extract.load_model(weights)
    return extract.load_weights(ROOT / ".cache/models" / f"{weights}.pt")


def add_model(name, weights, imgsz):
    """Register a model for evaluation, such as the extra student trained at 640."""
    MODELS[name] = (weights, imgsz)


# ---------------------------------------------------------------- metrics

def oks(distances, area):
    """OKS-style score from distances per joint [8] in pixels, with the person's box area as the scale."""
    sigmas = np.array([SIGMAS[j] for j in trackid.SHARED_COCO])
    return float(np.exp(-np.square(distances) / (2 * max(area, 1.0) * np.square(2 * sigmas))).mean())


def assign(truth, areas, detections):
    """Match labelled people [p, 8, 2] with detections [d, 17, 3] by highest OKS. Returns distances per joint [p, 8]
    (infinite for a missed person), OKS per person [p], and the detection index per person, -1 if missed."""
    people = len(truth)
    distances = np.full((people, 8), np.inf)
    scores, chosen = np.zeros(people), np.full(people, -1)
    if not people or not len(detections):
        return distances, scores, chosen
    joints = detections[:, trackid.SHARED_COCO, :2]
    all_distances = np.linalg.norm(truth[:, None] - joints[None], axis=3)
    table = np.array([[oks(all_distances[p, d], areas[p]) for d in range(len(joints))] for p in range(people)])
    for p, d in zip(*linear_sum_assignment(-table)):
        distances[p], scores[p], chosen[p] = all_distances[p, d], table[p, d], d
    return distances, scores, chosen


def pck(distances, heights, alpha):
    """Share of joints within alpha box heights, per person [p]; missed people score 0."""
    return (distances <= alpha * np.asarray(heights)[:, None]).mean(1)


def score_frame(people, boxes, detections):
    """All scores of one frame: {"pck_0.05": [p], "pck_0.1": [p], "oks": [p], "found": [p], "heights": [p]} and
    the mean confidence per joint [p, 17] of the matched detections (NaN if missed)."""
    truth, heights, areas = [], [], []
    for points in people.values():
        box = trackid.person_box(points, boxes)
        if box is None:
            box = trackid.extent(points)
            box = box + np.array([-1, -1, 1, 1]) * 0.1 * (box[3] - box[1])
        truth.append(points[list(trackid.TO_COCO)])
        heights.append(box[3] - box[1])
        areas.append((box[2] - box[0]) * (box[3] - box[1]))
    truth = np.array(truth).reshape(-1, 8, 2)
    distances, scores, chosen = assign(truth, areas, detections)
    found = scores > MATCH_OKS
    confidence = np.full((len(truth), 17), np.nan)
    confidence[found] = detections[chosen[found], :, 2]
    result = {f"pck_{alpha}": pck(distances, heights, alpha) for alpha in ALPHAS}
    return {**result, "oks": scores, "found": found, "heights": np.array(heights), "confidence": confidence,
            "distances": distances}


def bootstrap_mean(values, groups=None, resamples=RESAMPLES, seed=0):
    """95% interval of the mean over images, resampling images, or whole groups when ``groups`` is given.
    ``values`` is [n] or, for a paired difference, the per-image differences."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, float)
    if groups is None:
        draws = values[rng.integers(0, len(values), (resamples, len(values)))].mean(1)
    else:
        labels, inverse = np.unique(groups, return_inverse=True)
        totals, sizes = np.bincount(inverse, values), np.bincount(inverse)
        picks = rng.integers(0, len(labels), (resamples, len(labels)))
        draws = totals[picks].sum(1) / sizes[picks].sum(1)
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def bootstrap_subsets(parts, grouped=False, resamples=RESAMPLES, seed=0):
    """95% interval of the mean over subsets of each subset's mean. ``parts``: list of (values, groups)."""
    rng = np.random.default_rng(seed)
    draws = np.zeros(resamples)
    for values, groups in parts:
        values = np.asarray(values, float)
        if grouped:
            labels, inverse = np.unique(groups, return_inverse=True)
            totals, sizes = np.bincount(inverse, values), np.bincount(inverse)
            picks = rng.integers(0, len(labels), (resamples, len(labels)))
            draws += totals[picks].sum(1) / sizes[picks].sum(1)
        else:
            draws += values[rng.integers(0, len(values), (resamples, len(values)))].mean(1)
    draws /= len(parts)
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


# ---------------------------------------------------------------- running a model on the test videos

def test_videos(split=None):
    """(source, video) pairs of the TrackID3x3 test set."""
    split = split or json.loads(trackid.SPLIT_JSON.read_text(encoding="utf-8"))
    return [("indoor", clip) for clip in split["test"]["indoor"]] + [("outdoor", video) for video in split["test"]["outdoor"]]


def extra_videos():
    """Outside the decision rule: Drone, if its video was fetched."""
    drone = trackid.video_path("drone", trackid.DRONE_VIDEO)
    return [("drone", trackid.DRONE_VIDEO)] if drone.is_file() else []


def detections_of(detector, weights, imgsz, images):
    if weights == distill.TEACHER:
        return [found[2] for found in distill.teacher_labels(detector, images)]
    results = detector.predict(images, imgsz=imgsz, conf=DETECTION_CONF, device="cuda:0", verbose=False, batch=len(images))
    return [r.keypoints.data.cpu().numpy().astype(float) if len(r.boxes) else np.zeros((0, 17, 3)) for r in results]


def evaluate_video(detector, weights, imgsz, source, video):
    """Per-person scores on one test video. Frames are decoded in order."""
    labels, boxes = trackid.labels_of(source, video), trackid.boxes_of(source, video)
    frames = sorted(labels)
    fps = 20.0 if source == "indoor" else 30.0
    rows, people_per_frame, detected = [], [], []
    capture = cv2.VideoCapture(str(trackid.video_path(source, video)))
    batch, numbers = [], []

    def flush():
        for number, found in zip(numbers, detections_of(detector, weights, imgsz, batch)):
            scores = score_frame(labels[number], boxes.get(number, np.zeros((0, 4))), found)
            rows.append(scores)
            people_per_frame.append(len(scores["oks"]))
            detected.append(len(found))
        batch.clear()
        numbers.clear()

    for frame in range(frames[-1] + 1):
        ok, image = capture.read()
        if not ok:
            raise RuntimeError(f"{video}: no frame {frame}")
        if frame in labels:
            batch.append(image)
            numbers.append(frame)
            if len(batch) == BATCH:
                flush()
    if batch:
        flush()
    capture.release()
    gather = lambda key: np.concatenate([row[key] for row in rows])
    return {"frame_of_person": np.repeat(frames, people_per_frame), "seconds": np.array(frames, float) / fps,
            "frames": np.array(frames), "detections": np.array(detected), **{key: gather(key) for key in rows[0]}}


def run_model(name, log=distill.log):
    weights, imgsz = MODELS[name]
    EVAL.mkdir(parents=True, exist_ok=True)
    detector = None
    for source, video in test_videos() + extra_videos():
        path = EVAL / f"{name.replace('+', '_')}_{video}.npz"
        if path.is_file():
            continue
        detector = detector or load_detector(weights)
        started = time.perf_counter()
        np.savez_compressed(path, **evaluate_video(detector, weights, imgsz, source, video))
        log(f"{name}, {video}: {time.perf_counter() - started:.0f} s")


# ---------------------------------------------------------------- summarising

def per_image(saved, key):
    """Mean of a per-person value in each image, in frame order."""
    index = np.searchsorted(saved["frames"], saved["frame_of_person"])
    values = saved[key].astype(float)
    return np.bincount(index, values, len(saved["frames"])) / np.bincount(index, minlength=len(saved["frames"]))


def load_subsets(name, videos=None):
    """{"indoor": {...}, "outdoor": {...}} of per-image arrays, with 2-second block labels."""
    subsets = {}
    for source, video in videos or test_videos():
        saved = dict(np.load(EVAL / f"{name.replace('+', '_')}_{video}.npz"))
        part = subsets.setdefault(source, {key: [] for key in ("pck_0.05", "pck_0.1", "oks", "found", "blocks", "detections", "confidence")})
        for key in ("pck_0.05", "pck_0.1", "oks", "found"):
            part[key].append(per_image(saved, key))
        part["blocks"].append(np.array([f"{video}_{int(s // BLOCK_S)}" for s in saved["seconds"]]))
        part["detections"].append(saved["detections"])
        part["confidence"].append(saved["confidence"])
    return {source: {key: np.concatenate(values) for key, values in part.items()} for source, part in subsets.items()}


def summarise(name, baseline):
    """Scores of a model and its paired difference from the baseline, per subset and on the mean of the subsets."""
    mine = load_subsets(name)
    other = load_subsets(baseline)
    out = {}
    for source, part in mine.items():
        row = {"images": len(part["oks"]), "detections_per_frame": float(part["detections"].mean())}
        for key in ("pck_0.05", "pck_0.1", "oks", "found"):
            row[key] = float(part[key].mean())
            row[f"{key}_ci"] = bootstrap_mean(part[key])
            row[f"{key}_ci_blocks"] = bootstrap_mean(part[key], part["blocks"])
        row["mean_confidence"] = [round(float(v), 3) for v in np.nanmean(part["confidence"], axis=0)]
        out[source] = row
    both = {}
    for key in ("pck_0.05", "pck_0.1", "oks"):
        both[key] = float(np.mean([mine[s][key].mean() for s in mine]))
        difference = [(mine[s][key] - other[s][key], mine[s]["blocks"]) for s in mine]
        both[f"{key}_difference"] = float(np.mean([v.mean() for v, _ in difference]))
        both[f"{key}_difference_ci"] = bootstrap_subsets(difference)
        both[f"{key}_difference_ci_blocks"] = bootstrap_subsets(difference, grouped=True)
    out["mean_of_subsets"] = both
    for source, part in load_subsets(name, extra_videos()).items() if extra_videos() else ():
        out[source] = {"images": len(part["oks"]), "detections_per_frame": float(part["detections"].mean()),
                       **{key: float(part[key].mean()) for key in ("pck_0.05", "pck_0.1", "oks", "found")},
                       "pck_0.1_ci": bootstrap_mean(part["pck_0.1"]), "pck_0.1_ci_blocks": bootstrap_mean(part["pck_0.1"], part["blocks"])}
    return out


def detail(name):
    """Per person, not per image: PCK at 0.1 of the people actually found, and on Outdoor by player size (the same three
    equal bands for every model). Stock finds only the easy people, so its first figure flatters it; the bands show why."""
    out = {}
    for source, video in test_videos() + extra_videos():
        out.setdefault(source, []).append(dict(np.load(EVAL / f"{name.replace('+', '_')}_{video}.npz")))
    table = {}
    for source, parts in out.items():
        pcks, found, heights = (np.concatenate([p[key] for p in parts]) for key in ("pck_0.1", "found", "heights"))
        table[source] = {"pck_0.1_of_found": float(pcks[found].mean()) if found.any() else None}
        if source == "outdoor":
            bands = np.digitize(heights, np.percentile(heights, [100 / 3, 200 / 3]))
            table[source]["pck_0.1_by_size"] = {label: float(pcks[bands == band].mean()) for band, label in enumerate(("small", "middle", "large"))}
            table[source]["found_by_size"] = {label: float(found[bands == band].mean()) for band, label in enumerate(("small", "middle", "large"))}
    return table


def update_results(key, value):
    results = json.loads(distill.RESULTS_JSON.read_text(encoding="utf-8")) if distill.RESULTS_JSON.is_file() else {}
    results[key] = value
    distill.RESULTS_JSON.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8", newline="\n")


def report(names=None):
    names = names or [n for n in MODELS if (EVAL / f"{n.replace('+', '_')}_IMG_0104.npz").is_file()]
    table = {}
    for name in names:
        baseline = "stock-n-640" if name.endswith("640") else "stock-n-960"
        table[name] = {"baseline": baseline, **summarise(name, baseline), "detail": detail(name)}
        row = table[name]
        distill.log(f"{name}: PCK 0.1 indoor {row['indoor']['pck_0.1']:.3f}, outdoor {row['outdoor']['pck_0.1']:.3f}, mean "
                    f"{row['mean_of_subsets']['pck_0.1']:.3f}, difference {row['mean_of_subsets']['pck_0.1_difference']:+.3f} "
                    f"{row['mean_of_subsets']['pck_0.1_difference_ci']}")
    update_results("trackid", {"settings": {"detection_conf": DETECTION_CONF, "resamples": RESAMPLES, "block_s": BLOCK_S,
                                            "match_oks": MATCH_OKS},
                               "models": {name: MODELS[name] for name in names}, "results": table})


# ---------------------------------------------------------------- jitter on still players

def clip_detections(detector, weights, imgsz, video, cache):
    """Boxes and keypoints of every frame of a clip, cached: (frames, per frame (boxes, keypoints))."""
    if cache.is_file():
        data = np.load(cache)
        boxes, keypoints = data["boxes"], data["keypoints"]          # once: each data[...] reads the whole array again
        edges = np.concatenate([[0], np.cumsum(data["counts"])])
        return data["frames"], [(boxes[a:b].copy(), keypoints[a:b].copy()) for a, b in zip(edges, edges[1:])]
    capture = cv2.VideoCapture(str(video))
    frames, found, batch = [], [], []

    def flush():
        results = detector.predict(batch, imgsz=imgsz, conf=DETECTION_CONF, device="cuda:0", verbose=False, batch=len(batch))
        for r in results:
            empty = not len(r.boxes)
            found.append((np.zeros((0, 4)) if empty else r.boxes.xyxy.cpu().numpy().astype(float),
                          np.zeros((0, 17, 3)) if empty else r.keypoints.data.cpu().numpy().astype(float)))
        batch.clear()

    while True:
        ok, image = capture.read()
        if not ok:
            break
        batch.append(image)
        frames.append(len(frames))
        if len(batch) == BATCH:
            flush()
    if batch:
        flush()
    capture.release()
    np.savez_compressed(cache, frames=np.array(frames), counts=np.array([len(b) for b, _ in found]),
                        boxes=np.concatenate([b for b, _ in found]), keypoints=np.concatenate([k for _, k in found]))
    return np.array(frames), found


def still_windows(track, length=JITTER_WINDOW, limit=STILL_LIMIT, min_conf=extract.VISIBLE_CONF):
    """Start positions of non-overlapping windows where every body joint of this track is seen and moves less than
    ``limit`` box heights in x and in y. ``track``: frames [k], boxes [k, 4], keypoints [k, 17, 3]."""
    starts, position = [], 0
    while position + length <= len(track["frames"]):
        end = position + length
        points = track["keypoints"][position:end][:, extract.BODY]
        height = np.median(track["boxes"][position:end, 3] - track["boxes"][position:end, 1])
        unbroken = track["frames"][end - 1] - track["frames"][position] == length - 1
        moved = np.ptp(points[..., :2], axis=0).max() / height
        if unbroken and (points[..., 2] >= min_conf).all() and moved <= limit:
            starts.append(position)
            position = end
        else:
            position += 1
    return starts


def matched_points(found, frames, box):
    """For the given frames, the keypoints of the detection overlapping ``box`` [k, 4] most: [k, 17, 3], NaN if none."""
    points = np.full((len(frames), 17, 3), np.nan)
    for i, frame in enumerate(frames):
        boxes, keypoints = found[int(frame)]
        if len(boxes):
            overlap = extract.box_iou(box[i:i + 1], boxes)[0]
            if overlap.max() >= 0.5:
                points[i] = keypoints[int(overlap.argmax())]
    return points


def wobble(points, height):
    """Root mean square second difference per joint [17] in box heights: movement that is not smooth."""
    second = points[2:, :, :2] - 2 * points[1:-1, :, :2] + points[:-2, :, :2]
    return np.sqrt(np.nanmean(np.square(second).sum(2), axis=0)) / height


def jitter(names=JITTER_MODELS, clips=None, log=distill.log):
    """Keypoint wobble on windows of still-standing players, found from Accurate so every model sees the same ones."""
    clips = clips or [ROOT / "videos" / name for name in JITTER_CLIPS]
    results = {}
    windows = []
    detected = {name: {} for name in names}
    (EVAL / "jitter").mkdir(parents=True, exist_ok=True)
    for name in names:
        weights, imgsz = MODELS[name]
        detector = None
        for clip in clips:
            cache = EVAL / "jitter" / f"{name.replace('+', '_')}_{clip.stem}.npz"
            detector = detector or (None if cache.is_file() else load_detector(weights))
            detected[name][clip.stem] = clip_detections(detector, weights, imgsz, clip, cache)
            log(f"jitter: {name}, {clip.stem}")
    for clip in clips:
        frames, found = detected[names[0]][clip.stem]
        for track in extract.track_people(frames.tolist(), found):
            for start in still_windows(track):
                windows.append((clip.stem, track["frames"][start:start + JITTER_WINDOW], track["boxes"][start:start + JITTER_WINDOW]))
    log(f"jitter: {len(windows)} still windows of {JITTER_WINDOW} frames")
    arms, legs, torso = [5, 6, 7, 8, 9, 10], [13, 14, 15, 16], [11, 12]
    for name in names:
        values, seen = [], []
        for stem, frames, boxes in windows:
            points = matched_points(detected[name][stem][1], frames, boxes)
            seen.append(float(np.isfinite(points[:, 0, 0]).mean()))
            values.append(wobble(points, np.median(boxes[:, 3] - boxes[:, 1])))
        values = np.array(values)
        results[name] = {"found_share": float(np.mean(seen)), "body": float(np.nanmedian(np.nanmean(values[:, extract.BODY], axis=1))),
                         "arms": float(np.nanmedian(np.nanmean(values[:, arms], axis=1))),
                         "hips": float(np.nanmedian(np.nanmean(values[:, torso], axis=1))),
                         "legs": float(np.nanmedian(np.nanmean(values[:, legs], axis=1)))}
        log(f"jitter: {name} {results[name]}")
    update_results("jitter", {"windows": len(windows), "window_frames": JITTER_WINDOW, "still_limit_box_heights": STILL_LIMIT,
                              "reference": names[0], "unit": "box heights, per-joint root mean square second difference",
                              "clips": [clip.name for clip in clips], "models": results})


# ---------------------------------------------------------------- review sheet

def blur_heads(image, keypoints, boxes):
    """Blur each person's head region, so the sheet shows no faces."""
    out = image.copy()
    for points, box in zip(keypoints, boxes):
        seen = points[:5][points[:5, 2] >= 0.1, :2]
        centre = seen.mean(0) if len(seen) else np.array([(box[0] + box[2]) / 2, box[1] + 0.08 * (box[3] - box[1])])
        radius = int(max(0.11 * (box[3] - box[1]), 12))
        x, y = int(centre[0]), int(centre[1])
        x1, y1, x2, y2 = max(x - radius, 0), max(y - radius, 0), min(x + radius, image.shape[1]), min(y + radius, image.shape[0])
        if x2 > x1 and y2 > y1:
            out[y1:y2, x1:x2] = cv2.GaussianBlur(out[y1:y2, x1:x2], (0, 0), max(radius / 2, 3))
    return out


def skeleton(image, points, colour):
    for a, b in extract.EDGES:
        if points[a, 2] >= extract.JOINT_CONF and points[b, 2] >= extract.JOINT_CONF:
            cv2.line(image, tuple(points[a, :2].astype(int)), tuple(points[b, :2].astype(int)), colour, 2, cv2.LINE_AA)
    for j in extract.BODY:
        if points[j, 2] >= extract.JOINT_CONF:
            cv2.circle(image, tuple(points[j, :2].astype(int)), 3, (255, 255, 255), -1, cv2.LINE_AA)


def tile(image, box, side=340):
    """Square crop around a person at a fixed size, or a blank tile when there is nobody to crop."""
    x1, y1, x2, y2 = box
    length = max(x2 - x1, y2 - y1) * 1.3
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    left, top = int(max(cx - length / 2, 0)), int(max(cy - length / 2, 0))
    crop = image[top:int(top + length), left:int(left + length)]
    return cv2.resize(crop, (side, side), interpolation=cv2.INTER_AREA) if crop.size else np.full((side, side, 3), 40, np.uint8)


def review_sheet(student="own-960", count=40, seed=0):
    """40 validation frames, student against teacher, for the owner to mark: one person per frame, chosen at random,
    half of them small. Heads are blurred, and the sheet stays in outputs/ (git-ignored)."""
    names = sorted((distill.OUT / "images/own_val").glob("*.jpg"))
    rng = np.random.default_rng(seed)
    weights, imgsz = MODELS[student]
    detector, teacher = load_detector(weights), load_detector(distill.TEACHER)
    rows, tiles, skeletons = [], [], []
    for path in [names[i] for i in rng.permutation(len(names))]:
        if len(rows) == count:
            break
        image = cv2.imread(str(path))
        boxes, scores, keypoints = distill.teacher_labels(teacher, [image])[0]
        keep = scores >= distill.PERSON_CONF
        if not keep.any():
            continue
        boxes, keypoints = boxes[keep], keypoints[keep]
        heights = (boxes[:, 3] - boxes[:, 1]) / image.shape[0]
        want_small = len(rows) < count // 2
        pool = np.flatnonzero(heights < distill.SMALL_HEIGHT) if want_small else np.arange(len(boxes))
        if not len(pool):
            continue
        person = int(rng.choice(pool))
        result = detector.predict(image, imgsz=imgsz, conf=DETECTION_CONF, device="cuda:0", verbose=False)[0]
        their_boxes = result.boxes.xyxy.cpu().numpy() if len(result.boxes) else np.zeros((0, 4))
        their_points = result.keypoints.data.cpu().numpy() if len(result.boxes) else np.zeros((0, 17, 3))
        overlap = extract.box_iou(boxes[person:person + 1], their_boxes)[0] if len(their_boxes) else np.zeros(0)
        match = int(overlap.argmax()) if len(overlap) and overlap.max() >= 0.3 else None
        hidden = blur_heads(image, np.concatenate([keypoints, their_points]), np.concatenate([boxes, their_boxes]))
        left, right = hidden.copy(), hidden.copy()
        skeleton(left, keypoints[person], (40, 140, 255))
        if match is not None:
            skeleton(right, their_points[match], (235, 200, 40))
        number = len(rows) + 1
        pair = np.hstack([tile(left, boxes[person]), tile(right, boxes[person])])
        cv2.putText(pair, f"{number}: teacher | student", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)
        tiles.append(pair)
        rows.append({"number": number, "frame": path.stem, "person_height_share": round(float(heights[person]), 3),
                     "small": bool(want_small), "student_found": match is not None, "correct (owner)": ""})
        skeletons.append({"number": number, "teacher": keypoints[person], "student": their_points[match] if match is not None else None,
                          "box": boxes[person]})
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
    cv2.imwrite(str(distill.OUT / "review_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    pd.DataFrame(rows).to_csv(REVIEW_CSV, index=False, lineterminator="\n")
    np.savez(distill.OUT / "review_skeletons.npz", teacher=np.array([s["teacher"] for s in skeletons]),
             student=np.array([s["student"] if s["student"] is not None else np.full((17, 3), np.nan) for s in skeletons]),
             boxes=np.array([s["box"] for s in skeletons]))
    distill.log(f"review sheet: {len(rows)} pairs, student found {sum(r['student_found'] for r in rows)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["trackid", "report", "jitter", "review"])
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--student", default="own-960")
    args = parser.parse_args()
    if args.command == "trackid":
        for name in args.models or MODELS:
            run_model(name)
    elif args.command == "jitter":
        jitter(tuple(args.models) if args.models else JITTER_MODELS)
    elif args.command == "review":
        review_sheet(args.student)
    else:
        report(args.models)


if __name__ == "__main__":
    main()
