"""Label the true release frame for each row of data/pose/release_check.csv.

For every row without a true_release_frame, the video is read sequentially from frame 0 (the
same way the shot index counts frames; no seeking) and frames detected_release_frame - 15 ...
+ 10 are shown, zoomed on the shooter's upper body and the space above the head where the ball
is. The zero-based frame number is drawn on each image.

Keys: Left / Right (or A / D) step one frame, Enter saves the shown frame as true_release_frame,
S skips the row (left blank; it is offered again next time), Q or Esc saves and quits.
The CSV is written after every row, so you can stop and resume.

Usage (from the project root): .venv/Scripts/python.exe tools/label_release.py
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CHECK_CSV = ROOT / "data/pose/release_check.csv"
KEYPOINTS = ROOT / "outputs/pose/own_keypoints"
VIDEOS = ROOT / "videos"
BEFORE, AFTER = 15, 10
DISPLAY_HEIGHT = 900
UPPER_BODY = list(range(0, 11)) + [11, 12]          # head, shoulders, arms, hips (COCO17)
LEFT_KEYS, RIGHT_KEYS = {2424832, 65361, ord("a"), ord("A")}, {2555904, 65363, ord("d"), ord("D")}
ENTER_KEYS, SKIP_KEYS, QUIT_KEYS = {13, 10}, {ord("s"), ord("S")}, {ord("q"), ord("Q"), 27}


class SequentialVideo:
    """Reads one video forwards only, counting frames from 0 like the shot index."""

    def __init__(self, path):
        self.path, self.capture, self.position = path, cv2.VideoCapture(str(path)), 0
        if not self.capture.isOpened():
            raise FileNotFoundError(path)

    def read(self, first, last):
        """Frames first..last (inclusive) as {frame number: image}; restarts if asked to go back."""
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
            frames[self.position] = image
            self.position += 1
        return frames


def crop_box(shot_uid, first, last, width, height):
    """Fixed crop around the shooter's upper body and the space above the head, from the saved keypoints."""
    data = np.load(KEYPOINTS / f"{shot_uid}.npz")
    rows = (data["frame_indices"] >= first) & (data["frame_indices"] <= last)
    points = data["keypoints"][rows][:, UPPER_BODY]
    points = points[points[..., 2] >= 0.3][:, :2]
    if len(points) == 0:
        return 0, 0, width, height
    x1, y1 = points.min(axis=0)
    x2, y2 = points.max(axis=0)
    size = max(x2 - x1, y2 - y1)
    x1, x2 = x1 - 0.6 * size, x2 + 0.6 * size
    y1, y2 = y1 - 1.0 * size, y2 + 0.2 * size          # more room above for the ball
    return (int(max(0, x1)), int(max(0, y1)), int(min(width, x2)), int(min(height, y2)))


def show(image, box, frame, detected, row_number, rows, shot_uid):
    x1, y1, x2, y2 = box
    crop = image[y1:y2, x1:x2]
    scale = DISPLAY_HEIGHT / crop.shape[0]
    view = cv2.resize(crop, (int(crop.shape[1] * scale), DISPLAY_HEIGHT), interpolation=cv2.INTER_AREA)
    colour = (0, 0, 255) if frame == detected else (255, 255, 255)
    lines = [f"frame {frame}" + ("  (detected)" if frame == detected else ""),
             f"row {row_number}/{rows}  {shot_uid}",
             "Left/Right step | Enter save | S skip | Q quit"]
    for i, text in enumerate(lines):
        size = 1.2 if i == 0 else 0.6
        y = 45 + 35 * i if i else 45
        cv2.putText(view, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(view, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour if i == 0 else (255, 255, 255),
                    2, cv2.LINE_AA)
    cv2.imshow("Release labelling", view)


def label_row(video, row, row_number, rows):
    """Returns the chosen frame, None to skip, or "quit"."""
    detected = int(row.detected_release_frame)
    frames = video.read(max(0, detected - BEFORE), detected + AFTER)
    print(" " * 60, end="\r")
    if not frames:
        print(f"{row.shot_uid}: no frames read; skipped.")
        return None
    numbers = sorted(frames)
    height, width = frames[numbers[0]].shape[:2]
    box = crop_box(row.shot_uid, numbers[0], numbers[-1], width, height)
    current = numbers.index(detected) if detected in frames else 0
    while True:
        show(frames[numbers[current]], box, numbers[current], detected, row_number, rows, row.shot_uid)
        key = cv2.waitKeyEx(0)
        if key in LEFT_KEYS:
            current = max(0, current - 1)
        elif key in RIGHT_KEYS:
            current = min(len(numbers) - 1, current + 1)
        elif key in ENTER_KEYS:
            return numbers[current]
        elif key in SKIP_KEYS:
            return None
        elif key in QUIT_KEYS:
            return "quit"


def main():
    table = pd.read_csv(CHECK_CSV, dtype={"true_release_frame": "string"})
    blank = table.true_release_frame.isna() | (table.true_release_frame.fillna("").str.strip() == "")
    # Visit rows grouped by video and in frame order, so each video is read forwards only once.
    todo = table[blank].sort_values(["video_id", "detected_release_frame"]).index.tolist()
    print(f"{len(todo)} of {len(table)} rows to label.")
    videos = {}
    cv2.namedWindow("Release labelling", cv2.WINDOW_AUTOSIZE)
    try:
        for count, i in enumerate(todo, 1):
            row = table.loc[i]
            video = videos.setdefault(row.video_id, SequentialVideo(VIDEOS / row.video_id))
            print(f"[{count}/{len(todo)}] {row.shot_uid}: reading {row.video_id} ...")
            choice = label_row(video, row, count, len(todo))
            if choice == "quit":
                break
            if choice is not None:
                table.at[i, "true_release_frame"] = str(choice)
                print(f"  saved frame {choice} (detected {row.detected_release_frame})")
            table.to_csv(CHECK_CSV, index=False, lineterminator="\n")
    finally:
        table.to_csv(CHECK_CSV, index=False, lineterminator="\n")
        for video in videos.values():
            video.capture.release()
        cv2.destroyAllWindows()
    labelled = (table.true_release_frame.fillna("").str.strip() != "").sum()
    print(f"Saved {CHECK_CSV.relative_to(ROOT).as_posix()}; {labelled} of {len(table)} rows labelled.")


if __name__ == "__main__":
    main()
