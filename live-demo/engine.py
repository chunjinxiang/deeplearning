"""Online shot proposals from YOLO tracks, followed by the frozen combined GRU."""
from collections import deque
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch

ASSETS = Path(__file__).resolve().parent / "assets"
sys.path.insert(0, str(ASSETS))
from courtvision.core import HoopTracker, ShotConfig, YOLODetector
from courtvision.pipeline import AttemptConfig, AttemptDetector
from courtvision.practice_candidate import make_tracker
from courtvision.scoring import RimTopAnalyzer
from courtvision.trajectory_classifier import FrozenTrajectoryScorer

FPS = 30  # training time grid. Camera frames may arrive more or less frequently.


class Models:
    def __init__(self, device):
        torch.set_num_threads(2)
        self.device = device
        weights = ASSETS / "best_custom_v2.pt"
        if hashlib.sha256(weights.read_bytes()).hexdigest() != "fba790611f7059e0fe047efe73d37fe7e1f658c9e866c0d96aba47f1440e8e2f":
            raise ValueError("The adapted CourtVision detector has changed.")
        self.config = json.loads((ASSETS / "practice_camera_a.json").read_text())
        self.detector = YOLODetector(weights, .1, 960, device, required=("ball", "hoop", "player"))
        folder = ASSETS / "combined"
        self.gru = FrozenTrajectoryScorer(folder)
        self.manifest = self.gru.manifest
        path = folder / "sampling.py"
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.manifest["sampler_sha256"]:
            raise ValueError("The combined model sampler has changed.")
        spec = importlib.util.spec_from_file_location("combined_sampler", path)
        self.sampler = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.sampler)

    def score(self, xy, start, end, hoop):
        frames, anchor, _ = self.sampler.sample_basket_window(
            xy, start, end, hoop, FPS, self.manifest["seconds_before"], self.manifest["seconds_after"])
        raw = self.sampler.trajectory_features(xy, start, frames, hoop)
        observed = frames[raw[:, 4].astype(bool)]
        # A demo quality gate can abstain; only the neural model chooses made or missed.
        minimum = self.config["features"]["minimum_observed_points"]
        if len(np.unique(observed)) < minimum or not (observed < anchor).any() or not (observed > anchor).any():
            return "insufficient track", len(observed)
        return self.gru.predict(raw[None])[0]["predicted"], len(observed)


class LiveSession:
    def __init__(self, models, width):
        self.models = models
        cfg = models.config
        # Scale the 4K tracker speed to incoming image pixels. Use the full field of view.
        tracker_args = dict(cfg["tracker"], max_speed=cfg["tracker"]["max_speed"] * width / 3840)
        self.ball = make_tracker(width, 1.0, .2)(**tracker_args)
        self.hoop = HoopTracker(**cfg["hoop"])
        geometry = ShotConfig(**cfg["shot"])
        self.attempts = AttemptDetector(geometry, AttemptConfig(**cfg["attempt"]))
        self.attempts.geometry = RimTopAnalyzer(geometry)
        self.history = deque()
        self.pending = deque()
        self.counts = dict(made=0, missed=0, unknown=0)
        self.last_result = "Waiting for first attempt"
        self.last_tick = -1
        self.last_view = None

    def update(self, image, seconds):
        tick = round(seconds * FPS)
        if tick < self.last_tick:
            raise ValueError("Video time went backwards. Start a new session.")
        if tick == self.last_tick:
            return self.last_view
        self.last_tick = tick
        detections = self.models.detector.predict(image)
        hoop = self.hoop.update(tick, detections)
        points = self.ball.update(tick, detections)
        # Store measured positions only. Source timestamps preserve real gaps when the Mac skips frames.
        for point in points:
            if not point.interpolated:
                self.history.append((point.frame, point.x, point.y))
                self.attempts.update(point, hoop)
                if self.attempts.window is not None and self.attempts.geometry.active is not None:
                    active = self.attempts.geometry.active
                    if not active.get("live_queued"):
                        start = self.attempts.window["start_frame"]
                        self.pending.append((max(0, start-15), start+90, active["hoop"]))
                        active["live_queued"] = True
        self.attempts.tick(tick, hoop is not None)
        while self.pending and self.pending[0][1] <= tick:
            a, b, box = self.pending.popleft()
            xy = np.full((b-a+1, 2), np.nan)
            for t, x, y in self.history:
                if a <= t <= b:
                    xy[t-a] = (x,y)
            result, n = self.models.score(xy, a, b, box)
            self.counts[result if result in ("made","missed") else "unknown"] += 1
            self.last_result = f"Shot {sum(self.counts.values())} · {result} · {n}/32 observed"
            print(self.last_result, flush=True)
        while self.history and self.history[0][0] < tick-180:
            self.history.popleft()
        status = "Following attempt" if self.pending else ("Looking for hoop" if hoop is None else "Watching basket")
        self.last_view = dict(status=status, result=self.last_result, counts=dict(self.counts),
                              pending=len(self.pending), hoop=hoop, trail=[list(p) for p in self.history if p[0]>=tick-30],
                              boxes=[[d.label,*d.xyxy] for d in detections])
        return self.last_view
