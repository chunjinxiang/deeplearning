"""Explicit commands: cache (GPU visual features), train (learn heads).

The first milestone uses train/val only; the reserved test games stay untouched.
This is shot-clip classification, not automatic attempt detection or tracking.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache/torch_video"))
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from courtvision.video_classifier import make_encoder, make_head, sample_video, classification_metrics


def read_setup(config_path):
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    manifest = ROOT / cfg["manifest"]
    rows = list(csv.DictReader(manifest.open(encoding="utf-8")))
    games = {s: {r["group_id"] for r in rows if r["split"] == s} for s in ("train", "val", "test")}
    if any(games[a] & games[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("Source game leaks across splits")
    if len({r["sha256"] for r in rows}) != len(rows) or len({r["clip_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate content or clip ID in manifest")
    if cfg["label_order"] != ["missed", "made"]:
        raise ValueError("Unexpected label order")
    identity = hashlib.sha256(config_path.read_bytes() + manifest.read_bytes()).hexdigest()
    out = ROOT / cfg["output"] / identity[:12]
    out.mkdir(parents=True, exist_ok=True)
    return cfg, [r for r in rows if r["split"] in ("train", "val")], identity, out


def cache_features(cfg, rows, identity, out, device):
    if device.type != "cuda":
        raise RuntimeError("Feature extraction requires an explicitly available GPU for this run.")
    encoder = None
    cache, feature_identity = feature_location(cfg)
    cache.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    for i, row in enumerate(rows):
        destination = cache / (row["clip_id"] + ".pt")
        if destination.exists():
            continue
        if encoder is None:
            encoder = make_encoder().to(device)
        path = ROOT / row["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Video changed: {path}")
        frames = sample_video(path, cfg["frames"], cfg["image_size"], cfg["mask_bottom_fraction"])
        with torch.inference_mode():
            # Small chunks bound memory use even when another application uses the GPU.
            features = torch.cat([encoder(chunk.to(device)).cpu() for chunk in frames.split(8)])
        temp = destination.with_suffix(".tmp")
        torch.save(dict(features=features, identity=feature_identity, video_sha256=row["sha256"]), temp)
        temp.replace(destination)
        if (i + 1) % 50 == 0:
            print(f"Features {i+1}/{len(rows)}; {(time.monotonic()-started)/60:.1f} minutes", flush=True)
    print("Train/validation feature cache complete. No test clips processed.", flush=True)


def feature_location(cfg):
    # Changing head/optimizer settings should not repeat image-CNN inference.
    settings = {key: cfg[key] for key in ("encoder", "frames", "image_size", "mask_bottom_fraction")}
    settings["encoder_source_sha256"] = hashlib.sha256((ROOT / "courtvision/video_classifier.py").read_bytes()).hexdigest()
    feature_identity = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()
                                     + (ROOT / cfg["manifest"]).read_bytes()).hexdigest()
    base = Path(cfg.get("feature_cache_root", ROOT / cfg["output"] / "feature_cache"))
    return base / feature_identity[:12], feature_identity


def load_features(rows, cfg):
    cache, feature_identity = feature_location(cfg)
    features = []
    for row in rows:
        path = cache / (row["clip_id"] + ".pt")
        if not path.exists():
            raise FileNotFoundError(f"Run cache first; missing {path}")
        item = torch.load(path, map_location="cpu", weights_only=True)
        if item["identity"] != feature_identity or item["video_sha256"] != row["sha256"]:
            raise ValueError("Feature cache belongs to another data/config version")
        features.append(item["features"])
    return torch.stack(features), torch.tensor([int(r["label"]) for r in rows])


def train(cfg, rows, identity, out, device, resume=False):
    features, labels = load_features(rows, cfg)
    training = torch.tensor([r["split"] == "train" for r in rows])
    # Fit normalization on training data only.
    mean = features[training].mean(dim=(0, 1), keepdim=True)
    std = features[training].std(dim=(0, 1), keepdim=True).clamp_min(1e-6)
    x = (features - mean) / std
    val_x, val_y = x[~training].to(device), labels[~training]
    train_y = labels[training]
    counts = torch.bincount(train_y, minlength=2).float()
    weights = counts.sum() / (2 * counts)
    summary = []
    majority = int(counts.argmax())
    summary.append(dict(model="training_majority", seed=None,
                        **classification_metrics(val_y.numpy(), [majority] * len(val_y))))
    for kind in cfg["models"]:
        for seed in cfg["seeds"]:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            destination = out / f"{kind}_seed{seed}"
            completion = destination / "completed.json"
            if resume and completion.exists():
                completed = json.loads(completion.read_text(encoding="utf-8"))
                if completed["identity"] != identity or not (destination / "best.pt").exists():
                    raise ValueError("Completed run does not match this experiment")
                summary.append(completed["result"])
                print(f"Reusing completed {kind}, seed {seed}", flush=True)
                (out / "validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
                continue
            if resume and destination.exists():
                print(f"Restarting interrupted {kind}, seed {seed} from its fixed initialization", flush=True)
            # Resuming keeps completed seeds; an interrupted seed starts over.
            destination.mkdir(exist_ok=resume)
            model = make_head(kind, cfg["frames"]).to(device)
            optimiser = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
            criterion = nn.CrossEntropyLoss(weight=weights.to(device))
            generator = torch.Generator().manual_seed(seed)
            loader = DataLoader(TensorDataset(x[training], train_y), batch_size=cfg["batch_size"],
                                shuffle=True, generator=generator)
            best_score, stale, history = -1., 0, []
            for epoch in range(1, cfg["epochs"] + 1):
                model.train()
                total_loss, correct = 0., 0
                for batch_x, batch_y in loader:
                    batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                    optimiser.zero_grad(set_to_none=True)
                    logits = model(batch_x)
                    loss = criterion(logits, batch_y)
                    loss.backward()
                    optimiser.step()
                    total_loss += loss.item() * len(batch_y)
                    correct += int((logits.argmax(1) == batch_y).sum())
                model.eval()
                with torch.inference_mode():
                    predictions = torch.cat([model(b).argmax(1).cpu() for b in val_x.split(cfg["batch_size"])])
                metrics = classification_metrics(val_y.numpy(), predictions.numpy())
                history.append(dict(epoch=epoch, train_loss=total_loss/len(train_y),
                                    train_accuracy_pct=100*correct/len(train_y), **metrics))
                score = metrics["balanced_accuracy_pct"]
                print(f"{kind} seed {seed} epoch {epoch}: validation accuracy {metrics['accuracy_pct']:.2f}%, balanced {score:.2f}%", flush=True)
                if score > best_score:
                    best_score, stale = score, 0
                    checkpoint = dict(state_dict={k: v.cpu() for k, v in model.state_dict().items()}, model=kind, seed=seed,
                                      epoch=epoch, config=cfg, identity=identity,
                                      mean=mean, std=std, label_order=cfg["label_order"],
                                      validation_metrics=metrics)
                    torch.save(checkpoint, destination / "best.tmp")
                    (destination / "best.tmp").replace(destination / "best.pt")
                    with (destination / "validation_predictions.csv").open("w", newline="", encoding="utf-8") as f:
                        writer = csv.writer(f)
                        writer.writerow(["clip_id", "game_id", "actual", "predicted"])
                        for row, pred in zip([r for r in rows if r["split"] == "val"], predictions.tolist()):
                            writer.writerow([row["clip_id"], row["game_id"], row["label"], pred])
                else:
                    stale += 1
                (destination / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
                if stale >= cfg["patience"]:
                    break
            best = torch.load(destination / "best.pt", map_location="cpu", weights_only=True)
            result = dict(model=kind, seed=seed, best_epoch=best["epoch"], **best["validation_metrics"])
            summary.append(result)
            completion.with_suffix(".tmp").write_text(json.dumps(dict(identity=identity, result=result), indent=2), encoding="utf-8")
            completion.with_suffix(".tmp").replace(completion)
            (out / "validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "run_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print("Validation experiment complete. This is not an independent test or full-system score.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["cache", "train", "check"])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/video_classifier_v1.json")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--resume", action="store_true", help="Reuse completed seeds; restart an interrupted seed from its fixed initialization")
    args = parser.parse_args()
    config, selected_rows, run_identity, output = read_setup(args.config)
    if args.command == "check":
        print(f"Ready: {len(selected_rows)} train/validation clips. Test excluded. Output: {output}")
        print("CUDA available:", torch.cuda.is_available())
    else:
        chosen_device = torch.device(args.device)
        if chosen_device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("GPU unavailable; use the separate .venv-video environment.")
        if args.command == "cache":
            cache_features(config, selected_rows, run_identity, output, chosen_device)
        else:
            train(config, selected_rows, run_identity, output, chosen_device, resume=args.resume)
