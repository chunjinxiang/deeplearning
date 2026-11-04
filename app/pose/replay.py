"""Replay test of the live engine on own footage at real speed (headless).

The clip (``CLIP``, from the own adaptation set, not the reserved own test set) is played at its real
frame rate through the engine, dropping frames when processing is slower. The first 5 detected shots
enrol a "red" profile (right-handed); later shots are scored. Two ways of choosing the player:
- "click": a scripted click on the first frame, on the person nearest the first labelled shooter box;
- "auto": no click (the largest, most central person).

Detected releases are matched to the labelled shots as in the offline validation (``shot_detect.match``:
inside the labelled window +/- 15 frames). Reported: recall, false events (unmatched events; they may
include real but unlabelled shots), processed FPS, dropped frames and latency.

Usage: python -m app.pose.replay [--models lite accurate] [--modes click auto]
"""
import argparse
import json
import tempfile
import time

import cv2
import numpy as np

from app.pose import engine
from courtvision.pose import shot_detect
from courtvision.pose.shot_index import ROOT

CLIP = "practice_session_02_camera_a_first_180s_cfr30.mp4"
RESULTS_JSON = ROOT / "data/pose/live_replay.json"


def labelled_shots(video_id=CLIP):
    index = shot_detect.load_shot_index()
    own = index[(index.source == "own") & (index.video_id == video_id)]
    return own.sort_values("start_frame").reset_index(drop=True)


def shooter_box(labelled):
    """The first labelled shooter's box: ``shooter_box`` from the shot index, else the box at the start of
    the first shot in its extracted keypoints (outputs/pose/own_keypoints/<shot_uid>.npz)."""
    if labelled.shooter_box.notna().any():
        return np.array(json.loads(labelled.shooter_box.dropna().iloc[0]), float)
    return np.load(ROOT / "outputs/pose/own_keypoints" / f"{labelled.shot_uid.iloc[0]}.npz")["boxes"][0]


def first_click(detector, video, labelled):
    """(x, y): the centre of the first-frame person nearest the first labelled shooter's box."""
    capture = cv2.VideoCapture(str(video))
    ok, frame = capture.read()
    capture.release()
    boxes, _ = detector(frame)
    target = shooter_box(labelled)
    centres = (boxes[:, :2] + boxes[:, 2:]) / 2
    nearest = centres[np.argmin(np.linalg.norm(centres - (target[:2] + target[2:]) / 2, axis=1))]
    return float(nearest[0]), float(nearest[1])


def replay(model="lite", mode="click", video_id=CLIP, enrol=5, log=print):
    labelled = labelled_shots(video_id)
    video = ROOT / labelled.video_path.iloc[0]
    detector = engine.PoseDetector(model)
    click = first_click(detector, video, labelled) if mode == "click" else None
    for _ in range(3):                                         # warm-up before the clock starts
        detector(np.zeros((720, 1280, 3), np.uint8))
    with tempfile.TemporaryDirectory() as folder:
        eng = engine.Engine(detector=detector, store=engine.ProfileStore(folder))
        eng.start_enrolment("red", "right", enrol)
        source = engine.FrameSource(str(video), realtime=True)
        events, process_seconds, started = [], [], time.perf_counter()
        for frame, t in source:
            tic = time.perf_counter()
            result = eng.process(frame, t)
            if click is not None and source.frames == 1:
                eng.select_player(*click)
            while eng.review():                                 # no reviewer here: accept every candidate
                result.events.extend(eng.answer_review(True))
            process_seconds.append(time.perf_counter() - tic)
            for event in result.events:
                events.append({**{k: v for k, v in event.items() if k not in ("window", "identified")},
                               "stream_time": t})
        wall = time.perf_counter() - started
        source.close()
    fps = source.fps
    releases = [e for e in events if e["type"] == "release"]
    release_frames = [int(round(e["time"] * fps)) for e in releases]
    to_label, to_release = shot_detect.match(release_frames, labelled)
    scored = [e for e in events if e["type"] == "shot_scored"]
    result = {"model": model, "detector": detector.name, "imgsz": detector.imgsz, "mode": mode, "clip": video_id,
              "labelled_shots": int(len(labelled)), "releases": len(releases),
              "matched": int((to_label >= 0).sum()), "recall": float((to_release >= 0).mean()),
              "false_events": int((to_label < 0).sum()),
              "false_event_times_s": [round(r["time"], 2) for r, m in zip(releases, to_label) if m < 0],
              "missed_shots": labelled.shot_uid[to_release < 0].tolist(),
              "player_lost_events": sum(e["type"] == "player_lost" for e in events),
              "enrolled": sum(e["type"] == "enrolment_progress" for e in events), "scored_shots": len(scored),
              "processed_frames": source.frames, "dropped_frames": source.dropped,
              "processed_fps": source.frames / wall, "video_fps": fps,
              "engine_ms_per_frame": 1000 * float(np.mean(process_seconds)),
              "feedback_after_release_s": {"mean": float(np.mean([e["stream_delay_s"] for e in scored])) if scored else None,
                                           "max": float(np.max([e["stream_delay_s"] for e in scored])) if scored else None},
              "latency_wall_s": {"mean": float(np.mean([e["latency_s"] for e in scored])) if scored else None,
                                 "max": float(np.max([e["latency_s"] for e in scored])) if scored else None},
              "scoring_compute_ms": float(np.mean([e["compute_ms"] for e in scored])) if scored else None,
              "scores": [round(e["score"], 1) for e in scored]}
    log(f"{model}/{mode}: recall {result['recall']:.2f} ({result['matched']}/{result['labelled_shots']}), "
        f"false events {result['false_events']}, {result['processed_fps']:.1f} fps processed "
        f"({result['dropped_frames']} dropped), feedback {result['feedback_after_release_s']['mean']} s after release")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["lite", "accurate"], choices=list(engine.DETECTORS))
    parser.add_argument("--modes", nargs="+", default=["click", "auto"], choices=["click", "auto"])
    args = parser.parse_args()
    results = [replay(model, mode, log=lambda m: print(m, flush=True)) for model in args.models for mode in args.modes]
    RESULTS_JSON.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"Saved {RESULTS_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
