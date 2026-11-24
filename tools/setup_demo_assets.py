"""Install the pinned CourtVision practice assets with the Python standard library."""

import argparse
import hashlib
from http.client import HTTPException
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.error import HTTPError
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile


ROOT = Path(__file__).resolve().parents[1]
REPO = "chunjinxiang/deeplearning"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url, archive, manifest, use_github_cli):
    print(f"Downloading {manifest['archive']} ({manifest['bytes'] / 1e6:.1f} MB)...", flush=True)
    try:
        with urlopen(url, timeout=60) as response, archive.open("wb") as output:
            total = 0
            while chunk := response.read(1024 * 1024):
                total += len(chunk)
                if total > manifest["bytes"]:
                    raise ValueError("Download exceeds the pinned archive size.")
                output.write(chunk)
    except HTTPError as error:
        if not use_github_cli or error.code not in (401, 403, 404):
            raise
        gh = shutil.which("gh")
        if not gh:
            raise ValueError(
                f"GitHub returned HTTP {error.code} for {url}. Check the release and repository access. "
                "For a private release, sign in with GitHub CLI or download the ZIP in your "
                "signed-in browser and run this command again with --from-zip PATH."
            ) from error
        subprocess.run([gh, "release", "download", manifest["release"], "--repo", REPO,
                        "--pattern", manifest["archive"], "--output", str(archive)], check=True)
    if archive.stat().st_size != manifest["bytes"] or digest(archive) != manifest["sha256"]:
        raise ValueError("Downloaded ZIP differs from the pinned release. Check the version or mirror.")


def install(root, manifest, local_zip, mirror):
    files = manifest["files"]
    missing = []
    for name, expected in files.items():
        path = root / name
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"Asset path points outside the project: {name}")
        if not path.exists():
            missing.append(name)
        elif not path.is_file() or digest(path) != expected["sha256"]:
            raise ValueError(f"Existing asset differs: {name}. Move it aside and rerun setup.")
    if not missing:
        print(f"All {len(files)} practice assets already verified.")
        return

    # Stage on the same volume as the checkout so each final rename is atomic.
    with tempfile.TemporaryDirectory(prefix=".practice-setup-", dir=root) as working:
        staging = Path(working)
        archive = local_zip
        if archive is None:
            archive = staging / "download.zip"
            url = f"https://github.com/{REPO}/releases/download/{manifest['release']}/{manifest['archive']}"
            download(mirror or url, archive, manifest, use_github_cli=mirror is None)

        with ZipFile(archive) as bundle:
            # The original Mac handoff has an enclosing directory and extra files.
            # Only exact manifest paths are read, irrespective of its other contents.
            prefix = "" if missing[0] in bundle.namelist() else "CourtVision-dashboard/"
            for name in missing:
                entry = bundle.getinfo(prefix + name)
                expected = files[name]
                if entry.file_size != expected["bytes"]:
                    raise ValueError(f"Unexpected size in ZIP: {name}")
                staged = staging / name
                staged.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(entry) as source, staged.open("wb") as output:
                    shutil.copyfileobj(source, output)
                if digest(staged) != expected["sha256"]:
                    raise ValueError(f"Asset checksum mismatch: {name}")

        for name in missing:
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            (staging / name).replace(target)
    print(f"Installed {len(missing)} of {len(files)} practice assets. All checksums verified.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--from-zip", type=Path, help="Use the release ZIP or matching Mac dashboard ZIP.")
    source.add_argument("--url", help="Download the same versioned release ZIP from a mirror.")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "configs/practice_assets_v1.json").read_text(encoding="utf-8"))
    try:
        install(ROOT, manifest, args.from_zip, args.url)
    except (OSError, HTTPException, ValueError, KeyError, BadZipFile, subprocess.CalledProcessError) as error:
        sys.exit(f"Practice setup failed: {error}")


if __name__ == "__main__":
    main()
