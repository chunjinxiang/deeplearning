"""Build a small source/manifest upload, excluding videos, weights and secrets."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "courtvision/__init__.py", "courtvision/video_classifier.py",
    "scripts/prepare_basketball51.py", "scripts/train_video_classifier.py", "scripts/colab_video.py",
    "configs/video_classifier_v1.json", "tests/test_video_classifier.py", "tests/test_colab_video.py",
    "data/basketball51/manifest.csv", "data/basketball51/provenance.json",
    "data/basketball51/exclusions.json", "data/basketball51/game_groups.json",
]


def build():
    destination = ROOT / "outputs/colab_video_classifier_setup"
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / "courtvision_video_colab_setup.zip"
    checksums = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES}
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in FILES:
            z.write(ROOT / name, name)
        z.writestr("bundle_manifest.json", json.dumps(checksums, indent=2, sort_keys=True))
    print(archive)
    print(f"{archive.stat().st_size / 1024:.0f} KiB; {len(FILES)} source/metadata files; no videos or model weights")
    return archive


if __name__ == "__main__":
    build()
