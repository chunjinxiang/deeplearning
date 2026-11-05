"""Replay test of the live engine on own footage at real speed (headless).

Clips from the own adaptation set (not the reserved own test set) are played at their real frame rate
through the engine, dropping frames when processing is slower. A scripted reviewer stands in for the
person at the keyboard: during enrolment it accepts a candidate only if it matches a labelled shot of
the player and drops flagged outliers. Enrolled shots then become the profile; later shots are scored.

Player choice: "click" = a scripted click on the target player (on the first frame, or when their first
labelled shot starts if the clip has two players); "auto" = no click (largest, most central person).

Detected releases are matched to labelled shots as in the offline validation (``shot_detect.match``:
inside the labelled window +/- 15 frames). Reported: recall, false events (matched to no labelled shot;
they may include real unlabelled shots), events on the other player, processed FPS, dropped frames,
latency, re-acquisitions and calibrated scores.

Every re-acquisition is listed in data/pose/live_replay_reacquisitions.csv with an empty "correct (owner)"
column, next to a contact sheet of before/after crops in outputs/pose/replay/ (crops start at the
shoulders, so they show no faces).

Usage: python -m app.pose.replay [--runs accurate-1280-auto lite-960-click ...] [--output results.json]
"""
import argparse
import csv
import json
import tempfile
import time

import cv2
import numpy as np

from app.pose import engine
from courtvision.pose import live, shot_detect
from courtvision.pose.shot_index import ROOT

CLIP = "practice_session_02_camera_a_first_180s_cfr30.mp4"                 # one player, same clip as task 11
TWO_PLAYER_CLIP = "practice_session_01_camera_a_training_360_540_cfr30.mp4"
# Tasks 11 and 11b measured stock Lite, and these keys name their saved rows, so "lite" here still means stock.
RUNS = {f"{model}-{size}-{mode}": ("lite-stock" if model == "lite" else model, size, mode, CLIP)
        for model, size in (("accurate", 1280), ("lite", 640), ("lite", 960)) for mode in ("auto", "click")}
RUNS["accurate-1280-click-two-players"] = ("accurate", 1280, "click", TWO_PLAYER_CLIP)
TASK11_JSON = ROOT / "data/pose/live_replay.json"
RESULTS_JSON = ROOT / "data/pose/live_replay_11b.json"
REVIEW_CSV = ROOT / "data/pose/live_replay_reacquisitions.csv"
SHEETS = ROOT / "outputs/pose/replay"
CROP_HEIGHT = 240


def labelled_shots(video_id):
    index = shot_detect.load_shot_index()
    own = index[(index.source == "own") & (index.video_id == video_id)]
    return own.sort_values("start_frame").reset_index(drop=True)


def click_target(labelled, player, fps, scale=1.0):
    """(time of the scripted click, x, y): the player's box in their first labelled shot, clicked at the start
    of the video when only they are in the clip, else when that shot starts. ``scale``: played width / stored width,
    for a resized copy of the clip."""
    first = labelled[labelled.player_id == player].iloc[0]
    box = np.load(ROOT / "outputs/pose/own_keypoints" / f"{first.shot_uid}.npz")["boxes"][0]
    moment = 0.0 if labelled.player_id.nunique() == 1 else first.start_frame / fps
    return moment, scale * float((box[0] + box[2]) / 2), scale * float((box[1] + box[3]) / 2)


def body_crop(frame, track):
    """The person from the shoulders down (no face), at a fixed height for the review sheet."""
    box, keypoints = track.box, track.keypoints[-1]
    shoulders = keypoints[[5, 6]]
    top = shoulders[:, 1].min() if (shoulders[:, 2] >= 0.3).all() else box[1] + 0.25 * (box[3] - box[1])
    x1, y1, x2, y2 = int(max(box[0], 0)), int(max(top, 0)), int(box[2]), int(box[3])
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return np.full((CROP_HEIGHT, 120, 3), 40, np.uint8)
    return cv2.resize(crop, (max(1, int(crop.shape[1] * CROP_HEIGHT / crop.shape[0])), CROP_HEIGHT))


def sheet_row(before, after, label):
    row = np.full((CROP_HEIGHT + 34, 620, 3), 30, np.uint8)
    cv2.putText(row, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
    for x, crop in ((10, before), (320, after)):
        if crop is not None:
            width = min(crop.shape[1], 290)
            row[34:34 + CROP_HEIGHT, x:x + width] = crop[:, :width]
    return row


def answer_reviews(eng, labelled, player, fps, events):
    """The scripted reviewer: accept labelled shots of the player, drop flagged outliers."""
    mine = labelled[labelled.player_id == player]
    while True:
        review = eng.review()
        if review is None:
            return
        if review["kind"] == "candidate":
            frame = review["time"] * fps
            yes = bool(((mine.start_frame - shot_detect.MATCH_MARGIN <= frame) & (frame <= mine.end_frame + shot_detect.MATCH_MARGIN)).any())
        else:
            yes = False
        events += eng.answer_review(yes)


def replay(name, model, imgsz, mode, video_id, player="red", hand="right", enrol=10, log=print, weights=None, video_file=None):
    """``weights``: another detector file. ``video_file``: a resized copy of the clip, same frames as the labels."""
    labelled = labelled_shots(video_id)
    stored = ROOT / labelled.video_path.iloc[0]
    video = video_file or stored
    detector = engine.PoseDetector(model, imgsz=imgsz, weights=weights)
    for _ in range(3):                                         # warm-up before the clock starts
        detector(np.zeros((720, 1280, 3), np.uint8))
    rows, last_crop, reviews = [], None, []
    with tempfile.TemporaryDirectory() as folder:
        eng = engine.Engine(detector=detector, store=engine.ProfileStore(folder))
        eng.start_enrolment(player, hand, enrol)
        source = engine.FrameSource(str(video), realtime=True)
        width = source.capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        full = cv2.VideoCapture(str(stored))
        scale = width / full.get(cv2.CAP_PROP_FRAME_WIDTH)
        full.release()
        click = click_target(labelled, player, source.fps, scale) if mode == "click" else None
        clicked = click is None
        events, process_seconds, started = [], [], time.perf_counter()
        for frame, t in source:
            tic = time.perf_counter()
            result = eng.process(frame, t)
            process_seconds.append(time.perf_counter() - tic)
            if not clicked and t >= click[0] and eng.visible:
                clicked = eng.select_player(click[1], click[2]) is not None
            batch = [{**event, "stream_time": t} for event in result.events]
            answer_reviews(eng, labelled, player, source.fps, batch)
            events += batch
            if eng.selected in eng.visible:
                track = eng.tracker.tracks[eng.selected]
                if source.frames % 5 == 0 or last_crop is None:
                    last_crop = body_crop(frame, track)
                for event in batch:
                    if event["type"] == "player_reacquired":
                        number = len(reviews) + 1
                        reviews.append(sheet_row(last_crop, body_crop(frame, track),
                                                 f"{number}: {t:.1f} s, gap {event['gap_s']:.1f} s, colour {event.get('colour_distance', float('nan')):.2f}"))
                        rows.append({"run": name, "number": number, "time_s": round(t, 2), "gap_s": round(event["gap_s"], 2),
                                     "old_track": event["old_track"], "new_track": event["new_track"],
                                     "method": event["method"], "colour_distance": round(event.get("colour_distance", np.nan), 3),
                                     "size_ratio": round(event.get("size_ratio", np.nan), 2),
                                     "moved_heights": round(event.get("moved_heights", np.nan), 2), "correct (owner)": ""})
        wall = time.perf_counter() - started
        source.close()
        profile = eng.profiles.get(player)
    fps = source.fps
    norm = live.load_score_calibration()["norms"]["median"]
    releases = [e for e in events if e["type"] == "release"]
    release_frames = [int(round(e["time"] * fps)) for e in releases]
    mine = labelled[labelled.player_id == player].reset_index(drop=True)
    to_label, to_release = shot_detect.match(release_frames, mine)
    others = labelled[labelled.player_id != player].reset_index(drop=True)
    on_other = shot_detect.match(release_frames, others)[0] >= 0 if len(others) else np.zeros(len(releases), bool)
    scored = [e for e in events if e["type"] == "shot_scored"]
    delays = [e["stream_delay_s"] for e in scored]
    walls = [e["latency_s"] for e in scored]
    result = {"run": name, "model": model, "detector": detector.name, "imgsz": detector.imgsz, "mode": mode, "clip": video_id,
              "player": player, "labelled_shots": int(len(mine)), "releases": len(releases),
              "matched": int((to_label >= 0).sum()), "recall": float((to_release >= 0).mean()),
              "false_events": int(((to_label < 0) & ~on_other).sum()), "events_on_other_player": int((on_other & (to_label < 0)).sum()),
              "false_event_times_s": [round(r["time"], 2) for r, m, o in zip(releases, to_label, on_other) if m < 0 and not o],
              "missed_shots": mine.shot_uid[to_release < 0].tolist(),
              "reacquisitions": len(rows), "player_lost_events": sum(e["type"] == "player_lost" for e in events),
              "player_lost_times_s": [round(e["stream_time"], 1) for e in events if e["type"] == "player_lost"],
              "swaps_detected": [round(e["stream_time"], 1) for e in events if e["type"] == "player_swap_detected"],
              "enrolment": {"candidates_accepted": sum(e.get("decision") == "accepted" for e in events),
                            "candidates_rejected": sum(e.get("decision") == "rejected" for e in events),
                            "outliers_dropped": sum(e.get("decision") == "dropped" for e in events),
                            "profile_saved": profile is not None,
                            "references": int(len(profile.references)) if profile else 0},
              "scored_shots": len(scored), "processed_frames": source.frames, "dropped_frames": source.dropped,
              "processed_fps": source.frames / wall, "video_fps": fps,
              "engine_ms_per_frame": 1000 * float(np.mean(process_seconds)),
              "feedback_after_release_s": {"mean": float(np.mean(delays)), "max": float(np.max(delays))} if delays else None,
              "latency_wall_s": {"mean": float(np.mean(walls)), "max": float(np.max(walls))} if walls else None,
              "scoring_compute_ms": float(np.mean([e["compute_ms"] for e in scored])) if scored else None,
              "scores": [round(e["score"], 1) for e in scored],
              "median_norm_scores": [round(live.calibrated(e["relative_distance"], (norm["slope"], norm["midpoint"])), 1)
                                     for e in scored],
              "score_method": scored[0]["score_method"] if scored else None,
              "relative_distances": [round(e["relative_distance"], 2) for e in scored]}
    if reviews:
        SHEETS.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(SHEETS / f"reacquisitions_{name}.jpg"), np.vstack(reviews), [cv2.IMWRITE_JPEG_QUALITY, 85])
    log(f"{name}: recall {result['recall']:.2f} ({result['matched']}/{result['labelled_shots']}), false {result['false_events']}, "
        f"other player {result['events_on_other_player']}, re-acquired {result['reacquisitions']}, lost {result['player_lost_events']}, "
        f"{result['processed_fps']:.1f} fps ({result['dropped_frames']} dropped), scores {result['scores']}")
    return result, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", default=list(RUNS), choices=list(RUNS))
    parser.add_argument("--output", default=None, help="write only these runs here, leaving the task 11b files as they are")
    args = parser.parse_args()
    results, rows = [], []
    for name in args.runs:
        result, review = replay(name, *RUNS[name], log=lambda m: print(m, flush=True))
        results.append(result)
        rows += review
    if args.output:
        (ROOT / args.output).write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(f"Saved {args.output}")
        return
    output = {"task11": json.loads(TASK11_JSON.read_text(encoding="utf-8")), "task11b": results}
    RESULTS_JSON.write_text(json.dumps(output, indent=1) + "\n", encoding="utf-8", newline="\n")
    with open(REVIEW_CSV, "w", newline="\n", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["run", "number", "time_s", "gap_s", "old_track", "new_track", "method",
                                               "colour_distance", "size_ratio", "moved_heights", "correct (owner)"],
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {RESULTS_JSON.relative_to(ROOT)} and {REVIEW_CSV.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
