"""Copy the Docker Space's build inputs into a fresh upload directory."""
import argparse
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
DOCKER = ROOT / "deploy/docker"   # Dockerfile and its .dockerignore; Hugging Face builds them from the Space root


def prepare(destination):
    destination = destination.resolve()
    if destination.is_relative_to(ROOT) or destination == ROOT.parent:
        raise ValueError("Choose a separate empty folder outside the team repository.")
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise ValueError("Choose an empty folder so the upload contains only deployment files.")

    ignore = DOCKER / "Dockerfile.dockerignore"
    files = {ROOT / ".gitattributes"}
    for rule in ignore.read_text(encoding="utf-8").splitlines():
        if rule.startswith("!") and not rule.startswith("!outputs/"):
            matches = [p for p in ROOT.glob(rule[1:]) if p.is_file() and "__pycache__" not in p.parts]
            if not matches:
                raise ValueError(f"Missing build input matching {rule[1:]}")
            files.update(matches)
    for source in sorted(files):
        target = destination / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    # The Space builds ./Dockerfile from its root, with the matching ignore file beside it.
    shutil.copyfile(DOCKER / "Dockerfile", destination / "Dockerfile")
    shutil.copyfile(ignore, destination / "Dockerfile.dockerignore")
    shutil.copyfile(ROOT / "deploy/huggingface/README.md", destination / "README.md")
    print(f"Prepared {len(files) + 3} files in {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New or empty upload folder")
    try:
        prepare(parser.parse_args().destination)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
