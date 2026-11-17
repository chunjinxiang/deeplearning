"""Review mined shots: is each detection really a shot? Fills is_shot in data/pose/unlabelled_review.csv.

For every row without is_shot, the video is read sequentially (the same frame count as the index;
no seeking) and frames detected release - 45 ... + 30 are played in a loop, zoomed on the
shooter and the space above them (where the ball flies and the hoop usually is). The zero-based
frame number is shown; the release frame is marked in red.

Keys: Y = shot, N = not a shot, U = unsure, R = replay from the start, F = full frame / zoom,
Space = pause, Q or Esc = save and quit. The CSV is written after every row, so you can resume.

Usage (from the project root): .venv/Scripts/python.exe tools/review_shots.py
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REVIEW_CSV = ROOT / "data/pose/unlabelled_review.csv"
INDEX_CSV = ROOT / "data/pose/unlabelled_index.csv"
KEYPOINTS = ROOT / "outputs/pose/unlabelled/keypoints"
VIDEOS = ROOT / "videos"
BEFORE, AFTER = 45, 30
DISPLAY_HEIGHT = 860
FRAME_MS = 33                                      # about real time at 30 fps
ANSWERS = {ord("y"): "yes", ord("Y"): "yes", ord("n"): "no", ord("N"): "no", ord("u"): "unsure", ord("U"): "unsure"}
REPLAY, FULL, PAUSE, QUIT = {ord("r"), ord("R")}, {ord("f"), ord("F")}, {32}, {ord("q"), ord("Q"), 27}


class SequentialVideo:
    """Reads one video forwards only, counting frames from 0 like the shot index."""

    def __init__(self, path):
        self.path, self.capture, self.position = path, cv2.VideoCapture(str(path)), 0
        if not self.capture.isOpened():
            raise FileNotFoundError(path)

    def read(self, first, last, prepare):
        """{frame: prepare(image)} for frames first..last; restarts the video if asked to go back."""
        if first < self.position:
            self.capture.release()
            self.capture, self.position = cv2.VideoCapture(str(self.path)), 0
        while self.position < first:
            if not self.capture.grab():
                return {}
            self.position += 1
            if self.position % 500 == 0:
                print(f"  skipping to frame {first}: at {self.position}", end="\r", flush=True)
        frames = {}
        while self.position <= last:
            ok, image = self.capture.read()
            if not ok:
                break
            frames[self.position] = prepare(image)
            self.position += 1
        print(" " * 60, end="\r")
        return frames


def zoom_box(shot_uid, width, height):
    """Shooter's boxes over the shot, widened sideways and extended upwards for the ball and hoop."""
    boxes = np.load(KEYPOINTS / f"{shot_uid}.npz")["boxes"]
    boxes = boxes[np.isfinite(boxes).all(axis=1)]
    if len(boxes) == 0:
        return 0, 0, width, height
    x1, y1 = boxes[:, :2].min(axis=0)
    x2, y2 = boxes[:, 2:].max(axis=0)
    tall = y2 - y1
    return (int(max(0, x1 - 1.2 * tall)), int(max(0, y1 - 1.6 * tall)),
            int(min(width, x2 + 1.2 * tall)), int(min(height, y2 + 0.1 * tall)))


def fit(image, display_height=DISPLAY_HEIGHT):
    scale = display_height / image.shape[0]
    return cv2.resize(image, (int(image.shape[1] * scale), display_height), interpolation=cv2.INTER_AREA)


def overlay(view, frame, release, row_number, rows, shot_uid, paused):
    view = view.copy()
    lines = [(f"frame {frame}" + ("  RELEASE" if frame == release else ""), 1.1,
              (0, 0, 255) if frame == release else (255, 255, 255)),
             (f"row {row_number}/{rows}  {shot_uid}" + ("  (paused)" if paused else ""), 0.6, (255, 255, 255)),
             ("Y shot | N not a shot | U unsure | R replay | F full/zoom | Space pause | Q quit", 0.55, (255, 255, 255))]
    for i, (text, size, colour) in enumerate(lines):
        y = 42 + 32 * i
        cv2.putText(view, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(view, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour, 2, cv2.LINE_AA)
    return view


def review_row(video, shot, row_number, rows):
    """Returns "yes" / "no" / "unsure", or "quit"."""
    release = int(shot.release_frame)
    capture = video.capture
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    x1, y1, x2, y2 = zoom_box(shot.shot_uid, width, height)
    frames = video.read(max(0, release - BEFORE), release + AFTER,
                        lambda image: (fit(image[y1:y2, x1:x2]), fit(image, DISPLAY_HEIGHT * 2 // 3)))
    if not frames:
        print(f"{shot.shot_uid}: no frames read; left blank.")
        return None
    numbers = sorted(frames)
    current, full, paused = 0, False, False
    while True:
        view = frames[numbers[current]][1 if full else 0]
        cv2.imshow("Shot review", overlay(view, numbers[current], release, row_number, rows, shot.shot_uid, paused))
        key = cv2.waitKeyEx(0 if paused else FRAME_MS)
        if key in ANSWERS:
            return ANSWERS[key]
        if key in QUIT:
            return "quit"
        if key in REPLAY:
            current, paused = 0, False
        elif key in FULL:
            full = not full
        elif key in PAUSE:
            paused = not paused
        elif not paused:
            current = (current + 1) % len(numbers)                # loop
            if current == 0:
                cv2.waitKey(400)                                  # short pause before replaying


def main():
    review = pd.read_csv(REVIEW_CSV, dtype={"is_shot": "string"})
    shots = review.merge(pd.read_csv(INDEX_CSV)[["shot_uid", "video_id", "release_frame"]], on="shot_uid")
    blank = shots.is_shot.fillna("").str.strip() == ""
    todo = shots[blank].sort_values(["video_id", "release_frame"])
    print(f"{len(todo)} of {len(review)} rows to review.")
    videos = {}
    cv2.namedWindow("Shot review", cv2.WINDOW_AUTOSIZE)
    try:
        for count, shot in enumerate(todo.itertuples(), 1):
            video = videos.setdefault(shot.video_id, SequentialVideo(VIDEOS / shot.video_id))
            print(f"[{count}/{len(todo)}] {shot.shot_uid}: reading {shot.video_id} ...")
            answer = review_row(video, shot, count, len(todo))
            if answer == "quit":
                break
            if answer is not None:
                review.loc[review.shot_uid == shot.shot_uid, "is_shot"] = answer
                print(f"  {answer}")
            review.to_csv(REVIEW_CSV, index=False, lineterminator="\n")
    finally:
        review.to_csv(REVIEW_CSV, index=False, lineterminator="\n")
        for video in videos.values():
            video.capture.release()
        cv2.destroyAllWindows()
    done = (review.is_shot.fillna("").str.strip() != "").sum()
    print(f"Saved {REVIEW_CSV.relative_to(ROOT).as_posix()}; {done} of {len(review)} rows reviewed.")


if __name__ == "__main__":
    main()
