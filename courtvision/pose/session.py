"""Intake of the 6 Nov recording session: registers the videos and prepares them for labelling. It computes no form score,
identity result or model comparison: this footage is locked test data, and this module imports no scorer (a test checks).

Committed files use recording IDs and shooter IDs. Filenames holding people's names stay in a git-ignored local file,
data/raw/session_20261106/local_ids.json. The videos are only read.

Usage: python -m courtvision.pose.session register [--phone A]
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import pandas as pd

from courtvision.pose.shot_index import ROOT, digest

SESSION = "session_20261106"
VIDEOS = ROOT / "videos" / SESSION
LOCAL_IDS = ROOT / "data/raw" / SESSION / "local_ids.json"
MANIFEST = ROOT / "data/pose" / f"{SESSION}_manifest.csv"
OUT = ROOT / "outputs/pose" / SESSION
MANIFEST_COLUMNS = ["file", "phone", "recording", "duration_s", "resolution", "fps", "frames", "sha256", "recorded_utc"]


def log(message):
    print(message, flush=True)


# ---------------------------------------------------------------- recording IDs

def recording_ids(stems_by_start):
    """{recording ID: real file stem}. Individual recordings have people's names in the file name, so they are numbered
    in order of start time; the others keep their stem. ``stems_by_start``: real stems, earliest first."""
    ids, individual = {}, 0
    for stem in stems_by_start:
        if stem.startswith("individual"):
            individual += 1
            ids[f"individual_{individual}"] = stem
        else:
            ids[stem] = stem
    return ids


def names_in(stems):
    """{name: shooter ID} for the names in individual recordings' file names, as a first guess for the owner to correct."""
    names = [name for stem in stems if stem.startswith("individual") for name in stem.split("_")[1:]]
    return {name: f"p{number}" for number, name in enumerate(dict.fromkeys(names), 1)}


def load_ids():
    if not LOCAL_IDS.is_file():
        raise FileNotFoundError(f"{LOCAL_IDS.relative_to(ROOT)} is missing. It maps recording IDs to file names and is not in git.")
    return json.loads(LOCAL_IDS.read_text(encoding="utf-8"))


def video_of(recording, phone="A"):
    """The real video file of a recording on one phone, or None if it isn't there."""
    found = sorted((VIDEOS / phone).glob(f"{load_ids()['recordings'][recording]}.*"))
    return found[0] if found else None


# ---------------------------------------------------------------- registering videos

def probe(path):
    """Duration, resolution, frame rate, frames and start time of a video. Location metadata is not read out."""
    capture = cv2.VideoCapture(str(path))
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps, frames = capture.get(cv2.CAP_PROP_FPS), int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    text = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-i", str(path)], capture_output=True, text=True, errors="replace").stderr
    hours, minutes, seconds = re.search(r"Duration: (\d+):(\d+):([\d.]+)", text).groups()
    return {"duration_s": round(int(hours) * 3600 + int(minutes) * 60 + float(seconds), 2), "resolution": f"{width}x{height}",
            "fps": round(fps, 3), "frames": frames, "recorded_utc": re.search(r"creation_time\s*:\s*(\S+)", text).group(1)}


def write_table(table, path, columns=None):
    (table if columns is None else table[columns]).to_csv(path, index=False, lineterminator="\n")


def manifest_row(path, recording, phone):
    return {"file": f"{phone}/{recording}{path.suffix}", "phone": phone, "recording": recording, **probe(path), "sha256": digest(path)}


def upsert_manifest(rows):
    """Add or replace rows by phone and recording, and keep the file in order of start time."""
    table = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    if MANIFEST.is_file():
        old = pd.read_csv(MANIFEST)
        keep = ~old.set_index(["phone", "recording"]).index.isin(table.set_index(["phone", "recording"]).index)
        table = pd.concat([old[keep], table], ignore_index=True)
    write_table(table.sort_values(["recorded_utc", "phone"]), MANIFEST, MANIFEST_COLUMNS)


def register(phone="A"):
    """Register a phone's videos. The first run writes the local ID file, which is never overwritten."""
    paths = sorted(path for path in (VIDEOS / phone).iterdir() if path.is_file())
    if not paths:
        raise FileNotFoundError(f"no videos in {(VIDEOS / phone).relative_to(ROOT)}")
    if not LOCAL_IDS.is_file():
        stems = [path.stem for path in sorted(paths, key=lambda p: probe(p)["recorded_utc"])]
        LOCAL_IDS.parent.mkdir(parents=True, exist_ok=True)
        LOCAL_IDS.write_text(json.dumps({"note": "Not in git. Shooter IDs are a first guess from file names: correct them when labelling.",
                                         "recordings": recording_ids(stems), "shooters": names_in(stems), "shooting_hand": {}}, indent=1) + "\n", encoding="utf-8")
    real = {stem: recording for recording, stem in load_ids()["recordings"].items()}
    rows = [manifest_row(path, real[path.stem], phone) for path in paths]
    upsert_manifest(rows)
    for row in rows:
        log(f"{row['file']}: {row['duration_s']} s, {row['resolution']}, {row['fps']} fps, {row['frames']} frames")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["register"])
    parser.add_argument("--phone", default="A")
    args = parser.parse_args()
    register(args.phone)


if __name__ == "__main__":
    main()
