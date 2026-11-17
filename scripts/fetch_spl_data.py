"""Download the pinned SPL Open Data free-throw trials and write data/pose/spl_manifest_v2.json.

Sparse-clones the SPL repository at a fixed commit into .cache/spl_open_data/, then copies
basketball/freethrow/data into data/raw/spl_pose/<session>/<participant>/ together with the
dataset README and LICENSE. Safe to re-run: files already present with the same hash are
skipped, and an existing file with a different hash stops the script instead of being replaced.
This script prepares data only. It does not train or evaluate any model.
"""
import argparse
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "https://github.com/mlsedigital/SPL-Open-Data"
COMMIT = "a3f9cffbde917b1e1747cedd6ec25dfab18c6051"
SOURCE_DATA = "basketball/freethrow/data"
SUPPORT_FILES = {"README.md": "basketball/freethrow/README.md", "LICENSE": "LICENSE"}
LICENCE = "CC BY-NC-SA 4.0 (see data/raw/spl_pose/LICENSE)"
EXPECTED_COUNTS = {
    "2024-08-28": {"P0001": 125},
    "2025-12-18": {"P0001": 88, "P0002": 93, "P0003": 90, "P0004": 89, "P0005": 98},
}
CLONE = ROOT / ".cache/spl_open_data"
RAW = ROOT / "data/raw/spl_pose"
MANIFEST = ROOT / "data/pose/spl_manifest_v2.json"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob_sha1(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def git(*args):
    # autocrlf off: the copied JSON bytes must match the repository blobs exactly.
    result = subprocess.run(["git", "-c", "core.autocrlf=false", *args],
                            check=True, capture_output=True, text=True)
    return result.stdout


def checkout():
    """Sparse-clone (or reuse) the repository and check out the pinned commit."""
    if not (CLONE / ".git").is_dir():
        print(f"Cloning {REPOSITORY} (sparse, blobs fetched on checkout)...", flush=True)
        CLONE.parent.mkdir(parents=True, exist_ok=True)
        git("clone", "--filter=blob:none", "--no-checkout", "--sparse", REPOSITORY, str(CLONE))
    git("-C", str(CLONE), "config", "core.autocrlf", "false")
    git("-C", str(CLONE), "sparse-checkout", "set", SOURCE_DATA)
    git("-C", str(CLONE), "checkout", "--detach", COMMIT)
    head = git("-C", str(CLONE), "rev-parse", "HEAD").strip()
    if head != COMMIT:
        raise RuntimeError(f"Checked out {head}, expected pinned commit {COMMIT}.")


def blob_ids():
    """Map each repository path to its git blob SHA-1 at the pinned commit."""
    ids = {}
    for line in git("-C", str(CLONE), "ls-tree", "-r", COMMIT).splitlines():
        info, path = line.split("\t", 1)
        ids[path] = info.split()[2]
    return ids


def copy_verified(source_path, destination, expected_blob):
    """Copy one file after checking it against the repository. Returns True if copied."""
    data = (CLONE / source_path).read_bytes()
    if git_blob_sha1(data) != expected_blob:
        raise RuntimeError(f"{source_path} does not match its git blob at {COMMIT}.")
    if destination.exists():
        if digest(destination) != hashlib.sha256(data).hexdigest():
            raise RuntimeError(f"{destination} exists with different contents. It was not replaced; "
                               "check it by hand before re-running.")
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(destination)
    return True


def record(destination, source_path, expected_blob):
    return {"path": destination.relative_to(RAW).as_posix(), "source_path": source_path,
            "bytes": destination.stat().st_size, "sha256": digest(destination),
            "git_blob_sha1": expected_blob}


def main():
    checkout()
    ids = blob_ids()
    trial_paths = sorted(p for p in ids if p.startswith(SOURCE_DATA + "/") and p.endswith(".json"))
    copied = skipped = 0
    trials = []
    for source_path in trial_paths:
        session, participant, name = source_path[len(SOURCE_DATA) + 1:].split("/")
        destination = RAW / session / participant / name
        if copy_verified(source_path, destination, ids[source_path]):
            copied += 1
        else:
            skipped += 1
        trials.append({"session": session, "participant": participant,
                       **record(destination, source_path, ids[source_path])})
    support = []
    for name, source_path in SUPPORT_FILES.items():
        destination = RAW / name
        copy_verified(source_path, destination, ids[source_path])
        support.append(record(destination, source_path, ids[source_path]))

    counts = {}
    for (session, participant), n in sorted(Counter((t["session"], t["participant"]) for t in trials).items()):
        counts.setdefault(session, {})[participant] = n
    if counts != EXPECTED_COUNTS:
        raise RuntimeError(f"Trial counts differ from the expected SPL release.\n"
                           f"Expected: {EXPECTED_COUNTS}\nFound:    {counts}")

    manifest = {
        "schema_version": 2,
        "repository": REPOSITORY,
        "commit": COMMIT,
        "source_path": SOURCE_DATA,
        "local_root": RAW.relative_to(ROOT).as_posix(),
        "licence": LICENCE,
        "counts": counts,
        "total_trials": len(trials),
        "support_files": support,
        "trials": trials,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Copied {copied} trials, skipped {skipped} already present. Total {len(trials)}.", flush=True)
    print(json.dumps(counts), flush=True)
    print(f"Manifest: {MANIFEST.relative_to(ROOT).as_posix()}", flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
