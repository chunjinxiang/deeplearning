"""Colab helpers: local video I/O, Drive feature shards and saved model runs.

Import from the small CourtVision upload bundle; do not upload the full project.
No Colab/Drive API is used here: the notebook explicitly mounts Drive first.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_basketball51 import download, digest


def configure(drive_folder):
    drive_folder = Path(drive_folder)
    drive_folder.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / "configs/video_classifier_v1.json").read_text())
    package_hash = digest(ROOT / "bundle_manifest.json")
    cfg["source_bundle_sha256"] = package_hash
    cfg["output"] = str(drive_folder / "runs")
    cfg["feature_cache_root"] = str(ROOT / "outputs/colab_local_features")
    config_path = ROOT / "configs/video_classifier_colab.json"
    config_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    # Preserve the exact source and curated data used for this training run.
    snapshot = drive_folder / "source_snapshots" / package_hash[:12]
    snapshot.mkdir(parents=True, exist_ok=True)
    files = json.loads((ROOT / "bundle_manifest.json").read_text())
    for relative, expected in files.items():
        source = ROOT / relative
        if digest(source) != expected:
            raise ValueError(f"Uploaded source changed: {relative}")
        target = snapshot / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    shutil.copy2(ROOT / "bundle_manifest.json", snapshot / "bundle_manifest.json")
    (drive_folder / "active_source_snapshot.txt").write_text(str(snapshot))
    print("Source snapshot saved:", snapshot)
    print("Config:", config_path)
    return config_path


def prepare_data(config_path):
    from scripts.train_video_classifier import read_setup, feature_location
    cfg, rows, _, _ = read_setup(Path(config_path))
    _, feature_id = feature_location(cfg)
    backup = Path(cfg["output"]).parent / "feature_shards" / feature_id[:12]
    if all((backup / f"{start:05d}.zip").exists() for start in range(0, len(rows), 250)):
        print("All feature shards already exist in Drive. Skip video download; run the feature cell to restore them.")
        return
    raw = ROOT / "data/raw/basketball51"
    raw.mkdir(parents=True, exist_ok=True)
    archive = raw / "basketball51.zip"
    # Pin the source version. We retain the already audited manifest exactly.
    download("https://www.kaggle.com/api/v1/datasets/download/sarbagyashakya/basketball-51-dataset?datasetVersionNumber=1", archive)
    prefix = "data/raw/basketball51/clips/"
    with zipfile.ZipFile(archive) as z:
        for i, row in enumerate(rows):
            relative = row["path"]
            if not relative.startswith(prefix):
                raise ValueError("Unexpected manifest path")
            target = (ROOT / relative).resolve()
            if not target.is_relative_to(raw.resolve()):
                raise ValueError("Video path escapes data folder")
            if not target.exists() or digest(target) != row["sha256"]:
                target.parent.mkdir(parents=True, exist_ok=True)
                temp = target.with_suffix(".part")
                with z.open(relative[len(prefix):]) as src, temp.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                if digest(temp) != row["sha256"]:
                    raise ValueError(f"Source video differs from the audited version: {relative}")
                temp.replace(target)
            if (i + 1) % 500 == 0:
                print(f"Verified {i+1}/{len(rows)} train/validation clips", flush=True)
    print(f"Ready: {len(rows)} clips. Reserved test videos were not extracted.")
    print("No training has run yet.")


def cache_to_drive(config_path, drive_folder):
    import torch
    from scripts.train_video_classifier import read_setup, feature_location, cache_features
    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU in Colab Runtime > Change runtime type, then reconnect.")
    cfg, rows, identity, out = read_setup(Path(config_path))
    cache, feature_id = feature_location(cfg)
    cache.mkdir(parents=True, exist_ok=True)
    backup = Path(drive_folder) / "feature_shards" / feature_id[:12]
    backup.mkdir(parents=True, exist_ok=True)
    # About 16 MB per archive. Avoid thousands of small reads/writes on Drive.
    for start in range(0, len(rows), 250):
        block = rows[start:start + 250]
        names = [r["clip_id"] + ".pt" for r in block]
        shard = backup / f"{start:05d}.zip"
        if shard.exists():
            with zipfile.ZipFile(shard) as z:
                if sorted(z.namelist()) != sorted(names):
                    raise ValueError(f"Unexpected feature archive members: {shard}")
                for name in names:
                    # Names are from the verified manifest, not arbitrary archive paths.
                    target = cache / name
                    if not target.exists():
                        temp = target.with_suffix(".tmp")
                        with z.open(name) as src, temp.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
                        temp.replace(target)
            print(f"Restored {start+len(block)}/{len(rows)} features", flush=True)
        else:
            cache_features(cfg, block, identity, out, torch.device("cuda"))
            temporary = shard.with_suffix(".tmp")
            with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED) as z:
                for name in names:
                    z.write(cache / name, name)
            temporary.replace(shard)
            print(f"Saved {start+len(block)}/{len(rows)} features to Drive", flush=True)
    print("Visual features cached. Next: train the two learned classifiers.")


def train_models(config_path):
    import platform
    import torch
    import torchvision
    from scripts.train_video_classifier import read_setup, train
    if not torch.cuda.is_available():
        raise RuntimeError("Colab GPU is unavailable")
    cfg, rows, identity, out = read_setup(Path(config_path))
    runtime = dict(python=platform.python_version(), torch=torch.__version__,
                   torchvision=torchvision.__version__, gpu=torch.cuda.get_device_name(0),
                   source_bundle_sha256=digest(ROOT / "bundle_manifest.json"))
    (out / "runtime.json").write_text(json.dumps(runtime, indent=2))
    (out / "run_config.json").write_text(json.dumps(cfg, indent=2))
    print("Training begins now. Comparing MLP and temporal CNN heads; visual encoder is frozen.")
    train(cfg, rows, identity, out, torch.device("cuda"), resume=True)
    print("Results saved:", out / "validation_summary.json")
    return out
