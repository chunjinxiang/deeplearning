"""Hoop-relative shot sequences and session-level dataset integrity checks."""
from pathlib import Path
import csv
import hashlib
import json

import numpy as np

from .pipeline import save_csv, save_json

FEATURE_NAMES = ["dx", "dy", "vx", "vy", "confidence"]
FEATURE_VERSION = "hoop_relative_v1"
LABELS = {"made": 0, "miss": 1}
SHOT_FIELDS = ["shot_id", "session_id", "video_id", "player_id", "start_frame", "end_frame",
               "outcome", "zone", "split", "label_source", "feature_path", "geometric_outcome"]


def read_manifest(path, required=()):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not set(required).issubset(reader.fieldnames or []):
            raise ValueError(f"{path} needs columns {list(required)}")
        return list(reader)


def validate_splits(rows, allowed=("train", "val", "test", "development")):
    """Reject split leakage by session AND video, duplicate IDs, overlapping shots."""
    assignments = {"session_id": {}, "video_id": {}, "video_sha256": {}}
    identities, windows = set(), {}
    for row in rows:
        split = row.get("split")
        if split not in allowed:
            raise ValueError(f"Invalid split: {split}")
        for key in ("session_id", "video_id"):
            if not str(row.get(key, "")).strip():
                raise ValueError(f"Missing {key}; frame-level random splitting is forbidden.")
        for key, group in assignments.items():
            value = row.get(key)
            if not value:
                continue
            if value in group and group[value] != split:
                raise ValueError(f"Split leakage: {key}={value} appears in multiple splits.")
            group[value] = split
        if row.get("shot_id"):
            if row["shot_id"] in identities:
                raise ValueError("Duplicate shot ID.")
            identities.add(row["shot_id"])
            start, end = int(row["start_frame"]), int(row["end_frame"])
            if start < 0 or end <= start:
                raise ValueError("Shot boundaries must satisfy 0 <= start_frame < end_frame.")
            for a,b in windows.setdefault(row["video_id"], []):
                if max(a,start) <= min(b,end):
                    raise ValueError("Overlapping shot annotations in the same video.")
            windows[row["video_id"]].append((start,end))
    return assignments


def validate_against_sessions(rows, sessions):
    validate_splits(sessions)
    by_video = {s["video_id"]: s for s in sessions}
    if len(by_video) != len(sessions):
        raise ValueError("Each video must have exactly one session-manifest entry.")
    validate_splits(rows)
    for row in rows:
        source = by_video.get(row["video_id"])
        if source is None or any(row[k] != source[k] for k in ("session_id", "split")):
            raise ValueError("Shot/frame split or session differs from the source-video manifest.")
        if source.get("used_for_tuning", "").lower() in {"true", "1", "yes"} and row["split"] == "test":
            raise ValueError("A video used for tuning cannot become held-out test data.")


def trajectory_features(observations, start_frame, end_frame, sequence_length=32,
                        max_gap_frames=6, minimum_observed_points=6, minimum_coverage=.6):
    """Return [5,T]. Velocity is displacement per resampled (normalized-time) step.

    Freeze hoop geometry at the median valid box in the window to reduce detector
    jitter. Only short, bracketed gaps are interpolated. Long occlusions and
    unobserved window edges are rejected, not hallucinated into smooth flights.
    Confidence is zero at tracker-interpolated points. Train-only standardization
    is a separate later operation.
    """
    if sequence_length < 4 or end_frame <= start_frame or max_gap_frames < 0:
        raise ValueError("Invalid temporal feature settings.")
    window = [r for r in observations if start_frame <= int(r["frame"]) <= end_frame]
    valid = [r for r in window if r.get("ball_x") is not None and r.get("ball_y") is not None and r.get("hoop")]
    observed = [r for r in valid if not r.get("interpolated", False)]
    if len(observed) < minimum_observed_points:
        raise ValueError("too_few_observed_points")
    frames = np.array([r["frame"] for r in observed], dtype=float)
    if np.any(np.diff(frames) <= 0):
        raise ValueError("Frames must be unique and chronological.")
    if np.max(np.diff(frames)) > max_gap_frames+1:
        raise ValueError("long_unobserved_gap")
    if frames[0]-start_frame > max_gap_frames or end_frame-frames[-1] > max_gap_frames:
        raise ValueError("unobserved_window_edge")
    coverage = len(observed)/(end_frame-start_frame+1)
    if coverage < minimum_coverage:
        raise ValueError("insufficient_observation_coverage")
    hoop = np.median(np.array([r["hoop"] for r in valid],dtype=float),axis=0)
    x1,y1,x2,y2 = hoop
    if not np.isfinite(hoop).all() or x2 <= x1 or y2 <= y1:
        raise ValueError("Invalid hoop box.")
    valid_frames = np.array([r["frame"] for r in valid],dtype=float)
    if np.any(np.diff(valid_frames) <= 0):
        raise ValueError("Frames must be unique and chronological.")
    # Restrict resampling to the observed extent; no extrapolated endpoints.
    target = np.linspace(frames[0],frames[-1],sequence_length)
    dx = np.interp(target,valid_frames,[(r["ball_x"]-(x1+x2)/2)/(x2-x1) for r in valid])
    dy = np.interp(target,valid_frames,[(r["ball_y"]-(y1+y2)/2)/(y2-y1) for r in valid])
    conf = np.interp(target,valid_frames,[0. if r.get("interpolated") else r["confidence"] for r in valid])
    result = np.stack([dx,dy,np.diff(dx,prepend=dx[0]),np.diff(dy,prepend=dy[0]),conf]).astype(np.float32)
    if not np.isfinite(result).all() or np.any(conf < 0) or np.any(conf > 1):
        raise ValueError("Nonfinite features or invalid confidence.")
    return result, dict(feature_version=FEATURE_VERSION, sequence_length=sequence_length,
                        observed_points=len(observed), coverage=coverage, hoop_box=hoop.tolist(),
                        resampled_start_frame=int(frames[0]),resampled_end_frame=int(frames[-1]))


def extract_features(shots, observations, output_dir, options, root=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    root = Path(root or Path.cwd()).resolve()
    index, rejected = [], []
    for shot in shots:
        try:
            x,quality = trajectory_features(observations,int(shot["start_frame"]),int(shot["end_frame"]),**options)
        except ValueError as exc:
            rejected.append(dict(shot_id=shot["shot_id"],reason=str(exc)))
            continue
        # Never use the geometric prediction as a learning target.
        safe_name = hashlib.sha256(shot["shot_id"].encode()).hexdigest()[:20]+".npz"
        path = output_dir/safe_name
        metadata = {k:shot[k] for k in ("shot_id","session_id","video_id","start_frame","end_frame","split")}
        metadata.update(quality)
        np.savez_compressed(path,features=x,metadata=json.dumps(metadata))
        index.append(dict(shot_id=shot["shot_id"],session_id=shot["session_id"],video_id=shot["video_id"],
                          player_id="",start_frame=shot["start_frame"],end_frame=shot["end_frame"],
                          outcome="",zone="",split=shot["split"],label_source="",
                          feature_path=path.resolve().relative_to(root).as_posix(),geometric_outcome=shot["outcome"]))
    save_csv(output_dir/"annotation_template.csv",index,SHOT_FIELDS)
    save_json(output_dir/"rejected_windows.json",rejected)
    return index,rejected


def load_labelled_data(manifest, sessions_path, root, sequence_length=32):
    rows = read_manifest(manifest,SHOT_FIELDS)
    if not rows:
        raise ValueError("Pending: manually labelled MADE/MISS shots are not available.")
    sessions = read_manifest(sessions_path,["session_id","video_id","split"])
    validate_against_sessions(rows,sessions)
    arrays, labels = [], []
    for row in rows:
        if row["split"] not in {"train","val","test"}:
            raise ValueError("Development shots cannot silently enter the training experiment.")
        if row["outcome"] not in LABELS or row["label_source"] != "human":
            raise ValueError("Only independently human-labelled MADE/MISS ground truth is permitted.")
        with np.load(Path(root)/row["feature_path"],allow_pickle=False) as saved:
            x = saved["features"].copy()
            metadata = json.loads(str(saved["metadata"]))
        if x.shape != (5,sequence_length) or not np.isfinite(x).all():
            raise ValueError("Feature shape/values disagree with the configured representation.")
        for key in ("shot_id","session_id","video_id","split"):
            if str(metadata[key]) != row[key]:
                raise ValueError(f"Feature provenance disagrees with annotations: {key}")
        for key in ("start_frame","end_frame"):
            if int(metadata[key]) != int(row[key]):
                raise ValueError("Regenerate features after changing a shot's frame boundaries.")
        if metadata.get("feature_version") != FEATURE_VERSION:
            raise ValueError("Feature version mismatch.")
        arrays.append(x);labels.append(LABELS[row["outcome"]])
    validate_splits(rows,allowed=("train","val","test"))
    return np.stack(arrays),np.array(labels,dtype=np.int64),rows


def fit_standardizer(x_train):
    if len(x_train) == 0:
        raise ValueError("Training data is empty.")
    mean = x_train.mean(axis=(0,2),keepdims=True)
    std = x_train.std(axis=(0,2),keepdims=True)
    return mean.astype(np.float32),np.maximum(std,1e-6).astype(np.float32)
