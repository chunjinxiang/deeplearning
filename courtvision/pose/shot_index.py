"""Build the shared own-footage shot index, data/pose/shot_index.csv.

One row per labelled shot. Frames are zero-based frames of the exact video file named by each
label CSV (exported clips, not the original recordings), so every video is checked against the
sha256 recorded when it was exported. Pose code reads own-footage shot windows only from this file.

Columns follow docs/pose_plan.md (video, start/end frame, release frame, outcome, outcome
source, shooter box) plus identifiers and provenance. ``source`` says where the footage comes
from: "own" (our practice recordings) or "external_unconfirmed" (origin not yet confirmed;
keep it out of training and per-player tests). player_id (red / navy / unsure) is copied from the
manually confirmed data/pose/player_labels.csv; release_frame and shooter_box are left blank
until later steps fill them.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data/pose/shot_index.csv"
QUALITY = ROOT / "data/pose/own_pose_quality.csv"
PLAYER_LABELS = "data/pose/player_labels.csv"   # relative to the root
COLUMNS = ["shot_uid", "recording_id", "source", "video_id", "video_path", "fps", "start_frame",
           "end_frame", "release_frame", "outcome", "outcome_source", "human_verified", "player_id",
           "shooter_box", "source_csv"]
VERIFIED_LABEL_SOURCES = {"manual_video_review", "live_observation"}

# Label versions are listed oldest first; for each shot the newest file that contains it wins.
# review: (csv, column, values that mean a person checked the shot, outcome column in that csv).
# sha256: where the export's recorded hash lives, as (file, key); a CSV is matched on video_path.
SOURCES = [
    dict(name="fixed_camera", recording_id="uploaded_development", footage="external_unconfirmed",
         versions=["data/fixed_camera/shot_ground_truth.csv"],
         sha256=("data/fixed_camera/sessions.csv", "video_sha256"),
         excluded={"3pthrows_indoors_ground_1.mp4": "public clip, not own footage"}),
    dict(name="independent_test", recording_id="practice_recording_01", footage="own",
         versions=["data/independent_test/shot_ground_truth.csv",
                   "data/independent_test/shot_ground_truth_v2.csv"],
         review=("data/independent_test/shot_label_review_v2.csv", "review_method",
                 {"user_review_of_complete_shot_ending"}, "reviewed_outcome"),
         sha256=("data/detection_audit_v1/selection.json", "video_sha256")),
    dict(name="same_session_holdout_v1", recording_id="practice_recording_01", footage="own",
         versions=["data/same_session_holdout_v1/shot_annotations_assistant_draft.csv",
                   "data/same_session_holdout_v1/shot_labels_v1.csv"],
         review=("data/same_session_holdout_v1/shot_annotation_review.csv", "review_status",
                 {"outcome_confirmed_by_user"}, "outcome"),
         sha256=("data/same_session_holdout_v1/selection.json", "clip_sha256")),
    dict(name="trajectory_training_batch_v1", recording_id="practice_recording_01", footage="own",
         versions=["data/trajectory_training_batch_v1/shot_ground_truth_assistant_v1.csv"],
         review=("data/trajectory_training_batch_v1/shot_annotation_review_v1.csv", "human_verified",
                 {"True"}, "outcome"),
         sha256=("data/trajectory_training_batch_v1/selection.json", "clip_sha256")),
    dict(name="trajectory_training_batch_v2", recording_id="practice_recording_02", footage="own",
         versions=["data/trajectory_training_batch_v2/shot_ground_truth_assistant_v1.csv"],
         review=("data/trajectory_training_batch_v2/shot_annotation_review_v1.csv", "human_verified",
                 {"True"}, "outcome"),
         sha256=("data/trajectory_training_batch_v2/selection.json", "clip_sha256")),
    dict(name="practice_training_extension_v1", recording_id="practice_recording_02", footage="own",
         versions=["data/practice_training_extension_v1/shot_ground_truth_assistant_v1.csv"],
         sha256=("data/practice_training_extension_v1/selection.json", "clip_sha256")),
    dict(name="practice_mlp_test_v1", recording_id="practice_recording_02", footage="own",
         versions=["data/practice_mlp_test_v1/shot_ground_truth_assistant_v1.csv"],
         sha256=("data/practice_mlp_test_v1/selection.json", "clip_sha256")),
]


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def is_verified_label(label_source):
    return label_source in VERIFIED_LABEL_SOURCES or "user_confirmed" in label_source


def recorded_sha256(root, spec, video_id):
    path, key = spec
    path = Path(root) / path
    if path.suffix == ".csv":
        row = next((r for r in read_csv(path) if r["video_path"] == video_id), None)
        return row and row[key]
    return json.loads(path.read_text(encoding="utf-8"))[key]


def newest_rows(root, versions):
    """Rows keyed by (video_id, shot_id); a later file replaces the same shot from an earlier one."""
    rows = {}
    for version in versions:
        for row in read_csv(Path(root) / version):
            rows[(row["video_id"], int(row["shot_id"]))] = {**row, "source_csv": version}
    return list(rows.values())


def reviewed_shots(root, review, rows):
    """Shot ids a person checked, after confirming the review agrees with the labels."""
    path, column, accepted, outcome_column = review
    labels = {int(r["shot_id"]): r["outcome"] for r in rows}
    checked = set()
    for row in read_csv(Path(root) / path):
        shot_id = int(row["shot_id"])
        if row[outcome_column] != labels.get(shot_id):
            raise ValueError(f"{path}: shot {shot_id} review outcome {row[outcome_column]!r} "
                             f"disagrees with the labels ({labels.get(shot_id)!r}).")
        if row[column] in accepted:
            checked.add(shot_id)
    return checked


def video_fps(path):
    capture = cv2.VideoCapture(str(path))
    fps, frames = capture.get(cv2.CAP_PROP_FPS), int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    return fps, frames


def confirmed_players(root):
    """shot_uid -> player_id from the manual labels file (empty if the file does not exist)."""
    path = Path(root) / PLAYER_LABELS
    if not path.is_file():
        return {}
    labels = pd.read_csv(path, dtype=str, keep_default_na=False)
    labels = labels[labels.player_id.str.strip() != ""]
    unknown = set(labels.player_id.str.strip()) - {"red", "navy", "unsure"}
    if unknown:
        raise ValueError(f"{PLAYER_LABELS}: unexpected player_id values {sorted(unknown)}.")
    return dict(zip(labels.shot_uid, labels.player_id.str.strip()))


def build_shot_index(root=ROOT, sources=SOURCES, videos_dir="videos", verify_hashes=True):
    """Return (index, report). Shots whose video is missing are reported, not indexed."""
    root = Path(root)
    players = confirmed_players(root)
    index, report = [], []
    for source in sources:
        rows = newest_rows(root, source["versions"])
        checked = reviewed_shots(root, source["review"], rows) if "review" in source else set()
        for video_id in sorted({r["video_id"] for r in rows}):
            shots = [r for r in rows if r["video_id"] == video_id]
            entry = {"source": source["name"], "video_id": video_id, "shots": len(shots)}
            path = root / videos_dir / video_id
            if video_id in source.get("excluded", {}):
                report.append({**entry, "status": "excluded", "note": source["excluded"][video_id]})
                continue
            if not path.is_file():
                report.append({**entry, "status": "blocked", "note": "video file missing"})
                continue
            if verify_hashes and digest(path) != recorded_sha256(root, source["sha256"], video_id):
                report.append({**entry, "status": "blocked", "note": "video sha256 differs from export record"})
                continue
            fps, n_frames = video_fps(path)
            for row in shots:
                shot_id, end = int(row["shot_id"]), int(row["end_frame"])
                if end >= n_frames:
                    raise ValueError(f"{row['source_csv']}: shot {shot_id} ends after the video ({n_frames} frames).")
                index.append({
                    "shot_uid": f"{source['name']}_{shot_id:03d}",
                    "recording_id": source["recording_id"],
                    "source": source["footage"],
                    "video_id": video_id,
                    "video_path": f"{videos_dir}/{video_id}",
                    "fps": round(fps, 4),
                    "start_frame": int(row["start_frame"]),
                    "end_frame": end,
                    "release_frame": None,
                    "outcome": row["outcome"],
                    "outcome_source": row["label_source"],
                    "human_verified": is_verified_label(row["label_source"]) or shot_id in checked,
                    "player_id": players.get(f"{source['name']}_{shot_id:03d}"),
                    "shooter_box": None,
                    "source_csv": row["source_csv"],
                })
            report.append({**entry, "status": "indexed", "note": ""})
    index = pd.DataFrame(index, columns=COLUMNS).astype({"release_frame": "Int64"})
    return index, pd.DataFrame(report, columns=["source", "video_id", "shots", "status", "note"])


def check_shot_index(index, root=ROOT):
    """Raise ValueError if the index breaks any of the interface rules."""
    problems = []
    duplicated = index.shot_uid[index.shot_uid.duplicated()].tolist()
    if duplicated:
        problems.append(f"duplicate shot_uid: {duplicated}")
    bad = index.shot_uid[index.start_frame >= index.end_frame].tolist()
    if bad:
        problems.append(f"start_frame >= end_frame: {bad}")
    for video_id, shots in index.sort_values("start_frame").groupby("video_id"):
        previous = None
        for shot in shots.itertuples():
            if previous is not None and shot.start_frame <= previous.end_frame:
                problems.append(f"overlap in {video_id}: {previous.shot_uid} and {shot.shot_uid}")
            previous = shot
    missing = [p for p in index.video_path.unique() if not (Path(root) / p).is_file()]
    if missing:
        problems.append(f"missing videos: {missing}")
    if problems:
        raise ValueError("Shot index check failed:\n" + "\n".join(problems))


def load_shot_index(path=OUTPUT):
    return pd.read_csv(path, dtype={"release_frame": "Int64", "player_id": "string",
                                    "shooter_box": "string"})


def training_shots(index=None, quality=None):
    """Shots usable for training and per-player tests: own footage whose pose extraction is ok.

    Every later pose step selects own-footage shots through this function.
    """
    index = load_shot_index() if index is None else index
    quality = pd.read_csv(QUALITY) if quality is None else quality
    ok = set(quality.shot_uid[quality.status == "ok"])
    return index[(index.source == "own") & index.shot_uid.isin(ok)].reset_index(drop=True)


def main():
    index, report = build_shot_index()
    check_shot_index(index)
    index.to_csv(OUTPUT, index=False, lineterminator="\n")
    print(report.to_string(index=False))
    print()
    print(pd.crosstab([index.recording_id, index.outcome], index.human_verified, margins=True))
    print(f"\n{len(index)} shots written to {OUTPUT.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
