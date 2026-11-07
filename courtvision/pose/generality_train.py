"""Task 12b, the training: fine-tune Lite and Accurate from their COCO weights, with COCO replay. Pre-registered in docs/pose_plan.md.

- ``l2``: yolo11n-pose at 960 px.
- ``m2``: yolo11m-pose at 960 px.

Every epoch is all the scene images plus a fresh draw of COCO images, so that COCO is about 40% of it. Ultralytics draws mosaic tiles from the
images a worker loaded recently, so the tiles follow the same mix. Its other settings stay at their defaults, as in task 12, except early
stopping that can actually stop, and no plots.

Usage: python -m courtvision.pose.generality_train l2 | m2 [--epochs 50] [--resume]
"""
import argparse
import math
import os
import shutil

import numpy as np
import torch
from ultralytics.data.build import InfiniteDataLoader, seed_worker
from ultralytics.models.yolo.pose.train import PoseTrainer

from courtvision.pose import distill, extract, generality
from courtvision.pose.shot_index import ROOT, digest

MODELS = {"l2": ("yolo11n-pose", 16), "m2": ("yolo11m-pose", 12)}      # weights, batch
IMGSZ = 960
EPOCHS, PATIENCE = 50, 15
SEED = 0


def run_name(key):
    return f"generality-{key}-{IMGSZ}"


class ReplaySampler(torch.utils.data.Sampler):
    """All the scene images and a fresh draw of replay images, shuffled, for one epoch."""

    def __init__(self, scene, replay, share=generality.REPLAY_SHARE, seed=SEED):
        self.scene, self.replay = np.asarray(scene), np.asarray(replay)
        self.count = min(round(len(self.scene) * share / (1 - share)), len(self.replay))
        self.seed, self.epoch = seed, 0

    def __len__(self):
        return len(self.scene) + self.count

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        self.epoch += 1
        drawn = rng.choice(self.replay, self.count, replace=False)
        return iter(rng.permutation(np.concatenate([self.scene, drawn])).tolist())


class ReplayTrainer(PoseTrainer):
    """Ultralytics' pose trainer, with the replay sampler on the training loader."""

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        if mode != "train":
            return super().get_dataloader(dataset_path, batch_size, rank, mode)
        dataset = self.build_dataset(dataset_path, "train", batch_size)
        replay = [index for index, path in enumerate(dataset.im_files) if generality.is_coco(path)]
        scene = sorted(set(range(len(dataset.im_files))) - set(replay))
        sampler = ReplaySampler(scene, replay)
        generator = torch.Generator()
        generator.manual_seed(SEED)
        workers = min(os.cpu_count(), self.args.workers)
        generality.log(f"each epoch: {len(scene)} scene images, {sampler.count} COCO, {math.ceil(len(sampler) / batch_size)} batches")
        return InfiniteDataLoader(dataset=dataset, batch_size=batch_size, shuffle=False, num_workers=workers, sampler=sampler, prefetch_factor=4 if workers else None,
                                  pin_memory=True, collate_fn=getattr(dataset, "collate_fn", None), worker_init_fn=seed_worker, generator=generator)


def train(key, epochs=EPOCHS, resume=False):
    """Fine-tune from the stock COCO weights. The best weights go to .cache/models, and aren't committed."""
    name, (weights, batch) = run_name(key), MODELS[key]
    last = distill.RUNS / name / "weights/last.pt"
    if resume:
        from ultralytics import YOLO
        YOLO(str(last)).train(resume=True, trainer=ReplayTrainer)
    else:
        extract.load_model(weights).train(trainer=ReplayTrainer, data=str(generality.OUT / "generality.yaml"), imgsz=IMGSZ, epochs=epochs, batch=batch, patience=PATIENCE, seed=SEED,
                                          device=0, project=str(distill.RUNS), name=name, exist_ok=True, plots=False, workers=8)
    target = ROOT / ".cache/models" / f"{name}.pt"
    shutil.copyfile(distill.RUNS / name / "weights/best.pt", target)
    generality.log(f"{name}: sha256 {digest(target)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=list(MODELS))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    train(args.model, args.epochs, args.resume)


if __name__ == "__main__":
    main()
