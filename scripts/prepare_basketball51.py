"""Download Basketball-51 and create a reproducible, game-separated manifest.

This script prepares data only. It does not run YOLO or train any model.
"""
import argparse
import csv
import hashlib
import json
import random
import re
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "sarbagyashakya/basketball-51-dataset"
LABELS = {name: int(name.endswith("1")) for name in
          ("2p0", "2p1", "3p0", "3p1", "ft0", "ft1", "mp0", "mp1")}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, destination):
    if destination.exists():
        print("Reusing", destination, flush=True)
        return
    partial = destination.with_suffix(destination.suffix + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(url, headers={"User-Agent": "CourtVision academic dataset preparation"})
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    with urllib.request.urlopen(request, timeout=120) as response:
        append = offset > 0 and response.status == 206
        if append and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
            raise RuntimeError("Unexpected resume range; partial download preserved.")
        if not append:
            offset = 0
        total = offset + int(response.headers.get("Content-Length", 0))
        last = time.monotonic()
        with partial.open("ab" if append else "wb") as out:
            for chunk in iter(lambda: response.read(4 * 1024 * 1024), b""):
                out.write(chunk)
                offset += len(chunk)
                if time.monotonic() - last > 10:
                    print(f"Downloaded {offset / 1e9:.2f} / {total / 1e9:.2f} GB", flush=True)
                    last = time.monotonic()
        if total and offset != total:
            raise RuntimeError("Incomplete download; rerun to resume.")
    if not zipfile.is_zipfile(partial):
        raise RuntimeError("Download is not a ZIP; no data extracted.")
    partial.rename(destination)


def parse_name(path):
    match = re.fullmatch(r"(2p[01]|3p[01]|ft[01]|mp[01])_(v\d+)_(\d{6})(?:_x264)?", path.stem)
    if not match:
        raise ValueError(f"Unrecognised label/game/timestamp: {path.name}")
    shot_type, game, stamp = match.groups()
    if path.parent.name != shot_type:
        raise ValueError(f"Folder and filename disagree: {path}")
    seconds = int(stamp[:2]) * 3600 + int(stamp[2:4]) * 60 + int(stamp[4:])
    return shot_type, game, seconds


def game_splits(games, seed=17):
    games = sorted(set(games))
    random.Random(seed).shuffle(games)
    # Allocate whole games, never individual frames/clips. No score-based split selection.
    n_test = max(1, round(len(games) * .2))
    n_val = max(1, round(len(games) * .2))
    return {g: ("test" if i < n_test else "val" if i < n_test + n_val else "train")
            for i, g in enumerate(games)}


def deduplicate_and_group(rows):
    """Link game IDs sharing identical clips, then retain one copy per hash.

    Conflicting binary labels are quarantined, never guessed or relabelled.
    All originals remain on disk and every exclusion is recorded.
    """
    parent = {r["game_id"]: r["game_id"] for r in rows}

    def find(game):
        while parent[game] != game:
            parent[game] = parent[parent[game]]
            game = parent[game]
        return game

    by_hash = {}
    for row in rows:
        by_hash.setdefault(row["sha256"], []).append(row)
    for copies in by_hash.values():
        for row in copies[1:]:
            a, b = find(copies[0]["game_id"]), find(row["game_id"])
            parent[max(a, b)] = min(a, b)
    kept, excluded = [], []
    for copies in by_hash.values():
        conflict = len({r["label"] for r in copies}) > 1
        for i, row in enumerate(copies):
            row["group_id"] = find(row["game_id"])
            if conflict or i > 0:
                excluded.append(dict(**row, reason="conflicting_outcome" if conflict else "exact_duplicate",
                                     retained_clip="" if conflict else copies[0]["clip_id"]))
            else:
                kept.append(row)
    return kept, excluded, {g: find(g) for g in parent}


def prepare():
    raw = ROOT / "data/raw/basketball51"
    meta = ROOT / "data/basketball51"
    raw.mkdir(parents=True, exist_ok=True)
    meta.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen("https://www.kaggle.com/api/v1/datasets/list?search=basketball-51", timeout=60) as response:
        candidates = json.load(response)
    source_metadata = next(item for item in candidates if item["ref"] == SOURCE)
    (meta / "kaggle_metadata.json").write_text(json.dumps(source_metadata, indent=2), encoding="utf-8")
    archive = raw / "basketball51.zip"
    download(f"https://www.kaggle.com/api/v1/datasets/download/{SOURCE}", archive)
    extracted = raw / "clips"
    extracted.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for i, info in enumerate(z.infolist()):
            target = (extracted / info.filename).resolve()
            if not target.is_relative_to(extracted.resolve()):
                raise ValueError("Unsafe archive path")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not target.exists() or target.stat().st_size != info.file_size:
                # Reading a member checks its CRC; output is only renamed after success.
                target.parent.mkdir(parents=True, exist_ok=True)
                temp = target.with_suffix(target.suffix + ".part")
                with z.open(info) as src, temp.open("wb") as dst:
                    for chunk in iter(lambda: src.read(1024 * 1024), b""):
                        dst.write(chunk)
                temp.replace(target)
            if (i + 1) % 1000 == 0:
                print(f"Extracted {i + 1}/{len(z.infolist())}", flush=True)
    rows = []
    for p in sorted(extracted.rglob("*.mp4")):
        category, game, seconds = parse_name(p)
        sha = digest(p)
        rows.append(dict(path=p.relative_to(ROOT).as_posix(), clip_id=p.stem,
                         game_id=game, event_seconds=seconds, original_label=category,
                         label=LABELS[category], outcome="made" if LABELS[category] else "missed",
                         sha256=sha))
    if not rows:
        raise ValueError("No video files found")
    original_count = len(rows)
    rows, excluded, aliases = deduplicate_and_group(rows)
    (meta / "exclusions.json").write_text(json.dumps(excluded, indent=2), encoding="utf-8")
    (meta / "game_groups.json").write_text(json.dumps(aliases, indent=2, sort_keys=True), encoding="utf-8")
    split = game_splits(r["group_id"] for r in rows)
    for row in rows:
        row["split"] = split[row["group_id"]]
    for subset in ("train", "val", "test"):
        selected = [r for r in rows if r["split"] == subset]
        if {r["label"] for r in selected} != {0, 1}:
            raise ValueError(f"Missing outcome class in {subset}")
    with (meta / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {s: {"clips": sum(r["split"] == s for r in rows),
                   "game_groups": sum(v == s for v in split.values()),
                   "made": sum(r["split"] == s and r["label"] == 1 for r in rows),
                   "missed": sum(r["split"] == s and r["label"] == 0 for r in rows)}
               for s in ("train", "val", "test")}
    provenance = dict(source=f"https://www.kaggle.com/datasets/{SOURCE}",
                      paper="https://csitcp.org/paper/11/117csit12.pdf",
                      uploader_declared_license=source_metadata["licenseName"],
                      note="Broadcast footage; uploader licence is recorded, not independently verified ownership. Do not redistribute video in Git.",
                      archive_sha256=digest(archive), manifest_sha256=digest(meta / "manifest.csv"),
                      seed=17, label_order=["missed", "made"], splits=summary,
                      downloaded_clips=original_count, included_clips=len(rows), excluded_clips=len(excluded),
                      deduplication="SHA256 equality; game IDs connected by exact duplicate clips stay together. Re-encoded near-duplicates are not exhaustively detected.",
                      split_note="Custom fixed game-separated split; not a reproduction of the paper split. Test excluded from development.")
    (meta / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print("Prepared data only. No model inference or training.", flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    prepare()
