"""Keyboard labelling of candidate shots: the 6 Nov session's by default, in data/pose/session_20261106_review.csv, or with
--source online the online test videos', in data/pose/online_review.csv.

Each candidate is a short looping 480p clip with the person's box drawn, flashing red at release. Clips are made once with
--prepare and kept in outputs/ (git-ignored); labelling never reads the original videos.

Keys: Y / N  real shot. N clears the row's other labels and moves on
      1-4    shooter p1-p4 (from data/raw/session_20261106/local_ids.json)
      M X U  made, missed, unknown
      F L R T C  spot, optional: free throw, left wing, right wing, top, close
      Left / Right  previous / next
      Backspace  undo the last answer
      Q      save and quit

The CSV is saved after every answer, and only the label columns change. It starts at the first unlabelled row. A row counts
as labelled when it is N, or Y with a shooter and a result. Close the CSV in Excel first: Excel locks it against saving.

With --source online the keys are the same, but each video has one shooter, so Y fills it in and 1-4 do nothing, and made/missed is
optional: a Y counts as labelled without it. A replay is N.

Usage (from the project root):
    .venv/Scripts/python.exe tools/label_session.py --prepare [--videos all]
    .venv/Scripts/python.exe tools/label_session.py [--videos individual_1 individual_2] [--order sheet] [--only-unlabelled]
    .venv/Scripts/python.exe tools/label_session.py --source online --prepare
    .venv/Scripts/python.exe tools/label_session.py --source online [--videos olsino]
"""
import argparse
import csv
import importlib
import json
import os
import sys
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REVIEW_CSV = ROOT / "data/pose/session_20261106_review.csv"
LOCAL_IDS = ROOT / "data/raw/session_20261106/local_ids.json"
CLIPS = ROOT / "outputs/pose/session_20261106/label_clips"


class Source(NamedTuple):
    review: Path
    clips: Path
    module: str                    # has video_of, pose_file, gap_frames, load_window and person_track
    listing: str                   # its function that lists the videos
    default_videos: tuple = None   # None means all
    result_needed: bool = True     # a Y needs made/missed to count as labelled
    fixed_shooter: bool = False    # one shooter per video: Y fills it in


SESSION = Source(REVIEW_CSV, CLIPS, "courtvision.pose.session", "phone_a", ("individual_1", "individual_2"))
ONLINE = Source(ROOT / "data/pose/online_review.csv", ROOT / "outputs/pose/online/label_clips", "courtvision.pose.online", "videos",
                result_needed=False, fixed_shooter=True)
SOURCES = {"session": SESSION, "online": ONLINE}
REAL, SHOOTER, RESULT, SPOT = "real shot (Y/N)", "shooter", "made/missed", "spot (rough)"
LABELS = (REAL, SHOOTER, RESULT, SPOT)
RESULT_KEYS = {"m": "made", "x": "missed", "u": "unknown"}
SPOT_KEYS = {"f": "free throw", "l": "left wing", "r": "right wing", "t": "top", "c": "close"}
SHOOTER_KEYS = {str(number): f"p{number}" for number in range(1, 5)}
PREVIOUS_KEYS, NEXT_KEYS, UNDO_KEYS = {2424832, 65361, 63234}, {2555904, 65363, 63235}, {8, 127}
CLIP_S = (-1.0, 2.0)            # seconds from release
CLIP_SIZE = (854, 480)
RELEASE_FLASH = 3               # frames either side of release with a red box
WINDOW = "Label session"
HELP = ["Y/N real shot   1-4 shooter   M/X/U made, missed, unknown   F/L/R/T/C spot (optional)",
        "Left/Right previous, next   Backspace undo   Q save and quit"]


def key_name(code):
    """A key code from ``cv2.waitKeyEx`` as an action: a lower-case letter or digit, or previous, next, undo. None if unused."""
    if code in PREVIOUS_KEYS:
        return "previous"
    if code in NEXT_KEYS:
        return "next"
    if code in UNDO_KEYS:
        return "undo"
    return chr(code).lower() if 0 <= code < 128 and chr(code).isalnum() else None


class ReviewFile:
    """The review table as text, so columns that aren't labels are written back exactly as they were read."""

    def __init__(self, path):
        self.path = Path(path)
        with self.path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            self.fields, self.rows = reader.fieldnames, list(reader)

    def save(self):
        """Write to a temporary file, then replace, so a crash can't leave half a table."""
        temporary = self.path.with_suffix(".csv.tmp")
        with temporary.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, self.fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(self.rows)
        os.replace(temporary, self.path)


def labelled(row, source=SESSION):
    return row[REAL] == "N" or (row[REAL] == "Y" and bool(row[SHOOTER]) and (bool(row[RESULT]) or not source.result_needed))


def build_queue(rows, videos=None, order="sheet", only_unlabelled=False, source=SESSION):
    """Row positions to show. "sheet" is the order of labelling.html; "time" is by recording, then release."""
    chosen = [i for i, row in enumerate(rows) if (videos is None or row["recording"] in videos) and not (only_unlabelled and labelled(row, source))]
    if order == "sheet":
        return sorted(chosen, key=lambda i: int(rows[i]["review_order"]))
    return sorted(chosen, key=lambda i: (rows[i]["recording"], int(rows[i]["release_frame"])))


class Labeller:
    """What a key press does. Holds no window, so it can be tested without a display."""

    def __init__(self, review, queue, source=SESSION):
        self.review, self.queue, self.source, self.history, self.message = review, queue, source, [], ""
        self.position = next((place for place, index in enumerate(queue) if not labelled(review.rows[index], source)), max(len(queue) - 1, 0))

    @property
    def row(self):
        return self.review.rows[self.queue[self.position]]

    def done(self):
        return sum(labelled(self.review.rows[index], self.source) for index in self.queue)

    def set(self, changes):
        """Apply an answer, remember it for undo, and save."""
        self.history.append((self.position, {column: self.row[column] for column in changes}))
        self.row.update(changes)
        self.save()

    def save(self):
        try:
            self.review.save()
            self.message = ""
            return True
        except PermissionError:
            self.message = "NOT SAVED: the CSV is locked. Close it in Excel; the next key saves again."
            return False

    def move(self, step):
        self.position = min(max(self.position + step, 0), len(self.queue) - 1)

    def press(self, key):
        if key == "y":
            self.set({REAL: "Y", **({SHOOTER: self.row["recording"]} if self.source.fixed_shooter else {})})
        elif key == "n":
            self.set({REAL: "N", SHOOTER: "", RESULT: "", SPOT: ""})
            self.move(1)
        elif key in SHOOTER_KEYS or key in RESULT_KEYS or key in SPOT_KEYS:
            if self.row[REAL] != "Y":
                self.message = "Press Y first."
            elif key in SHOOTER_KEYS:
                if self.source.fixed_shooter:
                    self.message = "Each video has one shooter: Y already set it."
                else:
                    self.set({SHOOTER: SHOOTER_KEYS[key]})
            elif key in RESULT_KEYS:
                self.set({RESULT: RESULT_KEYS[key]})
            else:
                self.set({SPOT: SPOT_KEYS[key]})
        elif key == "previous":
            self.move(-1)
        elif key == "next":
            self.move(1)
        elif key == "undo" and self.history:
            self.position, before = self.history.pop()
            self.row.update(before)
            self.save()


# ---------------------------------------------------------------- the window

def read_clip(shot_id, clips=CLIPS):
    """(all frames of a clip, its frame rate), or one frame saying it is missing."""
    capture = cv2.VideoCapture(str(clips / f"{shot_id}.mp4"))
    frames, fps = [], capture.get(cv2.CAP_PROP_FPS) or 30.0
    while True:
        ok, image = capture.read()
        if not ok:
            break
        frames.append(image)
    capture.release()
    if frames:
        return frames, fps
    empty = np.zeros((CLIP_SIZE[1], CLIP_SIZE[0], 3), np.uint8)
    cv2.putText(empty, "No clip: run with --prepare", (40, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return [empty], 30.0


def panel(labeller, width, names):
    """The text under the clip."""
    row = labeller.row
    who = row[SHOOTER] + (f" ({names[row[SHOOTER]]})" if row[SHOOTER] in names else "")
    lines = [(f"{row['shot_id']}   sheet row {row['review_order']}   {labeller.position + 1} of {len(labeller.queue)}   labelled {labeller.done()} of {len(labeller.queue)}", (255, 255, 255)),
             (f"Real shot: {row[REAL] or '-'}   Shooter: {who or '-'}   Result: {row[RESULT] or '-'}   Spot: {row[SPOT] or '-'}", (120, 230, 255)),
             (HELP[0], (200, 200, 200)), (HELP[1], (200, 200, 200)), (labeller.message, (90, 90, 255))]
    image = np.full((26 * len(lines) + 12, width, 3), 30, np.uint8)
    for number, (text, colour) in enumerate(lines):
        cv2.putText(image, text, (10, 24 + 26 * number), cv2.FONT_HERSHEY_SIMPLEX, 0.52, colour, 1, cv2.LINE_AA)
    return image


def run(labeller):
    ids = json.loads(LOCAL_IDS.read_text(encoding="utf-8")) if LOCAL_IDS.is_file() and not labeller.source.fixed_shooter else {"shooters": {}}
    names = {shooter: name for name, shooter in ids["shooters"].items()}
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    shown, frames, frame, fps = None, [], 0, 30.0
    while True:
        if labeller.row["shot_id"] != shown:
            shown, frame = labeller.row["shot_id"], 0
            frames, fps = read_clip(shown, labeller.source.clips)
        cv2.imshow(WINDOW, np.vstack([frames[frame], panel(labeller, frames[frame].shape[1], names)]))
        frame = (frame + 1) % len(frames)
        code = cv2.waitKeyEx(round(1000 / fps))
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
        key = key_name(code) if code >= 0 else None
        if key == "q":
            break
        if key:
            labeller.press(key)
    cv2.destroyAllWindows()
    if not labeller.save():
        print(labeller.message)
    print(f"Saved. {labeller.done()} of {len(labeller.queue)} labelled.")


# ---------------------------------------------------------------- making the clips

def person_boxes(shot, module, fps):
    """{frame: box} of the candidate's person, from the saved poses; the candidate's box alone if they can't be linked."""
    box = [float(shot["x1"]), float(shot["y1"]), float(shot["x2"]), float(shot["y2"])]
    release = int(shot["release_frame"])
    frames, detections = module.load_window(module.pose_file(shot["shot_id"]))
    track = module.person_track(frames.astype(float), detections, box, release, module.gap_frames(fps))
    return {release: box} if track is None else {int(frame): found.tolist() for frame, found in zip(track["frames"], track["boxes"])}


def box_at(boxes, frame):
    """The box at a frame, or the nearest known one."""
    return boxes[min(boxes, key=lambda known: abs(known - frame))]


def write_clips(recording, shots, fps, frames_total, module, clips=CLIPS):
    """Read the video once, in order, and write each shot's clip as its frames arrive."""
    spans = {}
    for shot in shots:
        release = int(shot["release_frame"])
        spans[shot["shot_id"]] = (max(0, release + round(CLIP_S[0] * fps)), min(frames_total - 1, release + round(CLIP_S[1] * fps)), release, person_boxes(shot, module, fps))
    capture, writers, frame, last = cv2.VideoCapture(str(module.video_of(recording))), {}, 0, max(span[1] for span in spans.values())
    width_scale, height_scale = CLIP_SIZE[0] / capture.get(cv2.CAP_PROP_FRAME_WIDTH), CLIP_SIZE[1] / capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    while frame <= last and capture.grab():
        active = [(shot_id, span) for shot_id, span in spans.items() if span[0] <= frame <= span[1]]
        if active:
            ok, image = capture.retrieve()
            small = cv2.resize(image, CLIP_SIZE, interpolation=cv2.INTER_AREA) if ok else None
            for shot_id, (_, end, release, boxes) in active:
                if small is None:
                    continue
                if shot_id not in writers:
                    writers[shot_id] = cv2.VideoWriter(str(clips / f"{shot_id}.part.mp4"), fourcc, fps, CLIP_SIZE)
                view = small.copy()
                x1, y1, x2, y2 = box_at(boxes, frame)
                colour, thickness = ((40, 40, 255), 3) if abs(frame - release) <= RELEASE_FLASH else ((40, 220, 250), 2)
                cv2.rectangle(view, (int(x1 * width_scale), int(y1 * height_scale)), (int(x2 * width_scale), int(y2 * height_scale)), colour, thickness)
                writers[shot_id].write(view)
                if frame == end:
                    writers.pop(shot_id).release()
                    os.replace(clips / f"{shot_id}.part.mp4", clips / f"{shot_id}.mp4")
        frame += 1
    capture.release()
    for shot_id, writer in writers.items():
        writer.release()
        os.replace(clips / f"{shot_id}.part.mp4", clips / f"{shot_id}.mp4")


def prepare(videos, source=SESSION):
    """Make the clips that are missing. This is the only step that reads the original videos."""
    sys.path.insert(0, str(ROOT))
    module = importlib.import_module(source.module)
    source.clips.mkdir(parents=True, exist_ok=True)
    rows = ReviewFile(source.review).rows
    for video in getattr(module, source.listing)().itertuples():
        if videos is not None and video.recording not in videos:
            continue
        shots = [row for row in rows if row["recording"] == video.recording and not (source.clips / f"{row['shot_id']}.mp4").exists()]
        if shots:
            write_clips(video.recording, shots, video.fps, video.frames, module, source.clips)
        print(f"{video.recording}: {len(shots)} clips made", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default="session", choices=list(SOURCES))
    parser.add_argument("--videos", nargs="+", help='recording IDs, or "all"')
    parser.add_argument("--order", default="sheet", choices=["sheet", "time"])
    parser.add_argument("--only-unlabelled", action="store_true")
    parser.add_argument("--prepare", action="store_true", help="make the clips, reading the original videos, then stop")
    args = parser.parse_args()
    source = SOURCES[args.source]
    chosen = args.videos or source.default_videos
    videos = None if chosen is None or list(chosen) == ["all"] else set(chosen)
    if args.prepare:
        prepare(videos, source)
        return
    review = ReviewFile(source.review)
    queue = build_queue(review.rows, videos, args.order, args.only_unlabelled, source)
    if not queue:
        print("Nothing to label for those options.")
        return
    run(Labeller(review, queue, source))


if __name__ == "__main__":
    main()
