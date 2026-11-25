"""Task 12b, the training: fine-tune Lite and Accurate from their COCO weights, with COCO replay. Pre-registered in docs/pose_plan.md.

- ``l2``: yolo11n-pose at 960 px.
- ``m2``: yolo11m-pose at 960 px.
- ``m3`` (task 12c, the last pose fine-tune): M2's recipe with COCO at 60% of every epoch and half M2's learning rate. M2's ``optimizer: auto``
  chose MuSGD with lr0 0.01 and warmup bias lr 0; ``auto`` ignores lr0, so M3 sets them explicitly with lr0 0.005. Its COCO draw
  is keyed to the epoch, so a run resumed from last.pt draws what an uninterrupted run would.

Every epoch is all the scene images plus a fresh draw of COCO images, so that COCO is about 40% of it. Ultralytics draws mosaic tiles from the
images a worker loaded recently, so the tiles follow the same mix. Its other settings stay at their defaults, as in task 12, except early
stopping that can actually stop, and no plots.

Usage: python -m courtvision.pose.generality_train l2 | m2 | m3 [--epochs 50] [--resume] [--name run]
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

MODELS = {"l2": ("yolo11n-pose", 16), "m2": ("yolo11m-pose", 12), "m3": ("yolo11m-pose", 12)}      # weights, batch
IMGSZ = 960
EPOCHS, PATIENCE = 50, 15
SEED = 0
# Task 12c (docs/pose_plan.md, pre-registered 17 Nov): M3 = M2 with these changes only. L2 and M2 keep the defaults.
M3_SHARE = 0.6
# What auto gave M2, with lr0 halved. Momentum stays at the default (0.937), as for M2: auto built the optimizer with 0.9, but warmup sets
# every group's momentum from the first step towards args.momentum, which stays 0.937 after warmup.
M3_ARGS = {"optimizer": "MuSGD", "lr0": 0.005, "warmup_bias_lr": 0.0}
EXTRA_ARGS = {"m3": M3_ARGS}


def run_name(key):
    return f"generality-{key}-{IMGSZ}"


def draw_key(start_epoch, epochs, close_mosaic):
    """The draw counter a run resumed at ``start_epoch`` must start from to repeat an uninterrupted run's draws.

    The loader asks for the next epoch's indices before the current epoch ends. When Ultralytics closes mosaic it resets the loader, which
    throws one prefetched draw away, so from that epoch on an uninterrupted run uses draw epoch + 1."""
    return start_epoch + int(start_epoch >= epochs - close_mosaic)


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
    """Ultralytics' pose trainer, with the replay sampler on the training loader. ``share`` and ``resume_draws`` are set by the subclass."""

    share = generality.REPLAY_SHARE
    resume_draws = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.resume_draws:
            self.add_callback("on_train_start", self.align_draws)

    @staticmethod
    def align_draws(trainer):
        """On a resume, continue the COCO draws where an uninterrupted run would be."""
        if trainer.start_epoch:
            trainer.replay_sampler.epoch = draw_key(trainer.start_epoch, trainer.epochs, trainer.args.close_mosaic)
            generality.log(f"resumed at epoch {trainer.start_epoch + 1}: COCO draw {trainer.replay_sampler.epoch} next")

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        if mode != "train":
            return super().get_dataloader(dataset_path, batch_size, rank, mode)
        dataset = self.build_dataset(dataset_path, "train", batch_size)
        replay = [index for index, path in enumerate(dataset.im_files) if generality.is_coco(path)]
        scene = sorted(set(range(len(dataset.im_files))) - set(replay))
        sampler = self.replay_sampler = ReplaySampler(scene, replay, share=self.share)
        generator = torch.Generator()
        generator.manual_seed(SEED)
        workers = min(os.cpu_count(), self.args.workers)
        generality.log(f"each epoch: {len(scene)} scene images, {sampler.count} COCO, {math.ceil(len(sampler) / batch_size)} batches")
        return InfiniteDataLoader(dataset=dataset, batch_size=batch_size, shuffle=False, num_workers=workers, sampler=sampler, prefetch_factor=4 if workers else None,
                                  pin_memory=True, collate_fn=getattr(dataset, "collate_fn", None), worker_init_fn=seed_worker, generator=generator)


class M3Trainer(ReplayTrainer):
    """Task 12c: COCO at 60% of every epoch, with resume-safe draws."""

    share = M3_SHARE
    resume_draws = True


def trainer_for(key):
    """M2 and L2 get the task 12b trainer as it was."""
    return M3Trainer if key == "m3" else ReplayTrainer


def train_args(key, epochs=EPOCHS, name=None):
    weights, batch = MODELS[key]
    return dict(data=str(generality.OUT / "generality.yaml"), imgsz=IMGSZ, epochs=epochs, batch=batch, patience=PATIENCE, seed=SEED, device=0,
                project=str(distill.RUNS), name=name or run_name(key), exist_ok=True, plots=False, workers=8, **EXTRA_ARGS.get(key, {}))


def train(key, epochs=EPOCHS, resume=False, name=None):
    """Fine-tune from the stock COCO weights. The best weights go to .cache/models, and aren't committed."""
    name = name or run_name(key)
    last = distill.RUNS / name / "weights/last.pt"
    if resume:
        from ultralytics import YOLO
        YOLO(str(last)).train(resume=True, trainer=trainer_for(key))
    else:
        extract.load_model(MODELS[key][0]).train(trainer=trainer_for(key), **train_args(key, epochs, name))
    target = ROOT / ".cache/models" / f"{name}.pt"
    shutil.copyfile(distill.RUNS / name / "weights/best.pt", target)
    generality.log(f"{name}: sha256 {digest(target)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=list(MODELS))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--name", help="run name (default generality-<model>-960); only for a throwaway check run")
    args = parser.parse_args()
    train(args.model, args.epochs, args.resume, args.name)


if __name__ == "__main__":
    main()
