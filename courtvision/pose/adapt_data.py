"""Task 10h: the real windows for training on own footage. No score is computed, no made/missed label is read, and the online videos and
the reserved own clips are never touched (a test checks).

- Old own footage: ``score_diagnosis.own_shots(mined=True)``, which leaves out the reserved clips.
- 6 Nov session, solo videos: the shots the owner marked real. Rows marked N aren't shots.
- 6 Nov session, group videos: unlabelled, so the rows with a ball attempt or a ball rise, which on solo videos were 98% and 80% real, and
  not merged into another row. Their shooting hand is the candidate's unconfirmed ``side``.

A shot seen by phone A and phone B is one ``unit`` with a window from each phone: a positive pair for the contrastive loss. ``phone-b`` adds
poses and the arm-rise match for group rows, in files of their own, so the session's review table doesn't change.

Usage: python -m courtvision.pose.adapt_data phone-b | match | windows | all
"""
import argparse
import time

import numpy as np
import pandas as pd

from courtvision.pose import datasets, extract, preprocess, release, score_diagnosis, session
from courtvision.pose.shot_index import ROOT

OUT = ROOT / "outputs/pose/adapt"
GROUP_POSES = OUT / "poses_b"
WINDOWS = OUT / "windows.npz"
TABLE_CSV = ROOT / "data/pose/adapt_windows.csv"
PAIRS_CSV = ROOT / "data/pose/adapt_group_pairs.csv"
REAL = "real shot (Y/N)"
SEARCH_FRAMES = 15                # around the candidate's release, as ``own_shot_release`` looks back 15 frames at about 30 fps
PAIR_COLUMNS = ["shot_id", "match", "rise", "colour", "x1", "y1", "x2", "y2"]
TABLE_COLUMNS = ["window", "unit", "source", "recording", "phone", "hand", "match"]


def log(message):
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def is_solo(review):
    return review.recording.str.startswith("individual")


def training_rows(review):
    """The session's rows used for training: real shots on solo videos; likely shots on group videos, without merged rows."""
    solo = is_solo(review)
    likely = (review.ball_attempt == "Y") | (review.ball_rises == "Y")
    return review[(solo & (review[REAL] == "Y")) | (~solo & likely & review.merged_into.isna())]


def group_rows(review):
    """Training rows with a window on phone B but no labelled match."""
    rows = training_rows(review)
    return rows[~is_solo(rows) & rows.phone_b_window_start.notna()]


def extract_group_poses():
    """Accurate poses of group rows on phone B, one video read per recording. Saved windows are skipped."""
    rows, model = group_rows(session.load_review()), None
    GROUP_POSES.mkdir(parents=True, exist_ok=True)
    _, imgsz = session.POSE_MODELS["accurate"]
    for recording, table in rows.groupby("recording", sort=False):
        windows = {s.shot_id: (int(s.phone_b_window_start), int(s.phone_b_window_end)) for s in table.itertuples() if not (GROUP_POSES / f"{s.shot_id}.npz").exists()}
        if not windows:
            continue
        model, started, timings = model or session.load_pose_model("accurate"), time.perf_counter(), []
        extract.run_windows(model, session.video_of(recording, "B"), windows, "cuda:0",
                            lambda key, frames, detections, thumbs, scale: session.save_window(GROUP_POSES / f"{key}.npz", frames, detections), timings, imgsz)
        log(f"{recording}: {len(windows)} windows on phone B, {sum(n for _, n in timings)} frames, {time.perf_counter() - started:.0f} s")


def match_group():
    """The shooter on phone B for group rows, with the arm-rise rule, and the candidate's ``side`` as the hand."""
    rows, out = group_rows(session.load_review()), []
    fps = pd.read_csv(session.MANIFEST).query("phone == 'B'").set_index("recording").fps
    for shot in rows.itertuples():
        path = GROUP_POSES / f"{shot.shot_id}.npz"
        if not path.is_file():
            out.append({"shot_id": shot.shot_id, "match": "outside"})
            continue
        match, box, rise, colour = session.match_on_phone_b(shot, shot.side, fps[shot.recording], path)
        out.append({"shot_id": shot.shot_id, "match": match, "rise": None if rise is None else round(rise, 3), "colour": None if colour is None else round(colour, 3),
                    **({} if box is None else dict(zip(("x1", "y1", "x2", "y2"), (round(float(value), 1) for value in box))))})
    table = pd.DataFrame(out, columns=PAIR_COLUMNS)
    session.write_table(table, PAIRS_CSV)
    log(f"group matches: {table.match.value_counts().to_dict()}")


def shooter_window(path, box, release_frame, fps, hand):
    """(normalised window [48, 17, 3], None) of the person in ``box`` at release, or (None, why not)."""
    frames, detections = session.load_window(path)
    track = session.person_track(frames.astype(float), detections, box, release_frame)
    if track is None:
        return None, "no track"
    keypoints = np.full((len(frames), 17, 3), np.nan)
    keypoints[np.searchsorted(frames, track["frames"].astype(int))] = track["keypoints"]
    times = frames / fps
    found = release.own_shot_release(frames, times, keypoints, release_frame - SEARCH_FRAMES, release_frame + SEARCH_FRAMES, before=0, side=hand)
    if not found.found:
        return None, "no release"
    raw = preprocess.window(times, keypoints, times[found.frame])
    if datasets.incomplete_fraction(raw) > datasets.MAX_MISSING_FRAMES:
        return None, "incomplete"
    sequence, torso = preprocess.normalise_2d(raw, hand)
    return (sequence, None) if np.isfinite(torso) else (None, "no torso")


def session_windows():
    """(windows, table rows, rejections) of the session's training rows, on both phones."""
    review = session.load_review()
    rows = training_rows(review)
    hands = session.load_ids()["shooting_hand"]
    rates = pd.read_csv(session.MANIFEST).set_index(["phone", "recording"]).fps
    pairs = pd.read_csv(PAIRS_CSV).set_index("shot_id") if PAIRS_CSV.is_file() else pd.DataFrame(columns=PAIR_COLUMNS).set_index("shot_id")
    windows, table, rejected = [], [], {}

    def add(sequence, why, shot, source, hand, phone, match):
        if sequence is None:
            rejected[(phone, why)] = rejected.get((phone, why), 0) + 1
            return
        windows.append(sequence)
        table.append({"window": f"{shot.shot_id}-{phone}", "unit": shot.shot_id, "source": source, "recording": shot.recording, "phone": phone, "hand": hand, "match": match})

    for shot in rows.itertuples():
        solo = shot.recording.startswith("individual")
        source, hand = ("solo", hands[shot.shooter]) if solo else ("group", shot.side)
        box = [float(shot.x1), float(shot.y1), float(shot.x2), float(shot.y2)]
        add(*shooter_window(session.pose_file(shot.shot_id), box, int(shot.release_frame), rates["A", shot.recording], hand), shot, source, hand, "A", "")
        if solo:
            match = shot.phone_b_match
            path, box_b = session.POSES / "accurate" / "B" / f"{shot.shot_id}.npz", [shot.phone_b_x1, shot.phone_b_y1, shot.phone_b_x2, shot.phone_b_y2]
        elif shot.shot_id in pairs.index:
            found = pairs.loc[shot.shot_id]
            match, path, box_b = found.match, GROUP_POSES / f"{shot.shot_id}.npz", [found.x1, found.y1, found.x2, found.y2]
        else:
            continue
        if match in session.MATCHED and path.is_file():
            add(*shooter_window(path, [float(value) for value in box_b], int(shot.phone_b_release_frame), rates["B", shot.recording], hand), shot, source, hand, "B", match)
    return windows, table, rejected


def old_windows():
    """(windows, table rows) of the old own footage. There is one phone, so no pairs."""
    sequences, table = score_diagnosis.own_shots(mined=True)
    rows = [{"window": f"{shot.shot_uid}-old", "unit": shot.shot_uid, "source": "old", "recording": shot.recording, "phone": "old",
             "hand": datasets.KNOWN_HAND.get(shot.player, ""), "match": ""} for shot in table.itertuples()]
    return list(sequences[table.row.to_numpy()]), rows


def build_windows():
    windows, table, rejected = session_windows()
    old, old_rows = old_windows()
    frame = pd.DataFrame(table + old_rows, columns=TABLE_COLUMNS)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(WINDOWS, sequences=np.array(windows + old, np.float32))
    session.write_table(frame, TABLE_CSV)
    paired = frame[frame.phone == "B"].unit.isin(frame[frame.phone == "A"].unit).sum()
    log(f"{len(frame)} windows of {frame.unit.nunique()} shots, {paired} A/B pairs, by source {frame.groupby('source').unit.nunique().to_dict()}, rejected {rejected}")


def load():
    """(windows [n, 48, 17, 3], table)."""
    return np.load(WINDOWS)["sequences"], pd.read_csv(TABLE_CSV, dtype={"match": "string"})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["phone-b", "match", "windows", "all"])
    args = parser.parse_args()
    if args.command in ("phone-b", "all"):
        extract_group_poses()
    if args.command in ("match", "all"):
        match_group()
    if args.command in ("windows", "all"):
        build_windows()


if __name__ == "__main__":
    main()
