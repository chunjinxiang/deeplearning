"""Online shot proposals from YOLO tracks, followed by a selected frozen trajectory model."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch

ASSETS = Path(__file__).resolve().parent / "assets"
sys.path.insert(0, str(ASSETS))
from courtvision.core import YOLODetector
from courtvision.live_recovery import RecoverySession
from courtvision.trajectory_classifier import FrozenTrajectoryScorer
from courtvision.trajectory_cnn import FrozenTrajectoryCNNScorer
from courtvision.room_inputs import profile_for_model, score_room_input

MODEL_LABELS = {"gru": "Combined GRU", "cnn": "Trajectory 1D CNN"}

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
        self.cnn = FrozenTrajectoryCNNScorer(ASSETS / "cnn")
        self.classifiers = {"gru": self.gru, "cnn": self.cnn}
        self.manifest = self.gru.manifest
        for key in ("sampler_sha256", "seconds_before", "seconds_after"):
            if self.cnn.manifest[key] != self.manifest[key]:
                raise ValueError("CNN and GRU input contracts differ.")
        for _, mean, std in self.cnn.members:
            if not (np.array_equal(mean, self.gru.members[0][1]) and
                    np.array_equal(std, self.gru.members[0][2])):
                raise ValueError("CNN training normalisation differs from the evaluated comparison.")
        path = folder / "sampling.py"
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.manifest["sampler_sha256"]:
            raise ValueError("The combined model sampler has changed.")
        spec = importlib.util.spec_from_file_location("combined_sampler", path)
        self.sampler = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.sampler)

    def score(self, xy, start, end, hoop, model_name="gru"):
        if model_name not in MODEL_LABELS:
            raise ValueError("Choose gru or cnn before starting a recording.")
        frames, anchor, _ = self.sampler.sample_basket_window(
            xy, start, end, hoop, FPS, self.manifest["seconds_before"], self.manifest["seconds_after"])
        raw = self.sampler.trajectory_features(xy, start, frames, hoop)
        observed = frames[raw[:, 4].astype(bool)]
        # A demo quality gate can abstain; only the neural model chooses made or missed.
        minimum = self.config["features"]["minimum_observed_points"]
        if len(np.unique(observed)) < minimum or not (observed < anchor).any() or not (observed > anchor).any():
            return "insufficient track", len(observed)
        return self.classifiers[model_name].predict(raw[None])[0]["predicted"], len(observed)


class LiveSession:
    """Authoritative session snapshots, including event replacement and finalisation.

    Counters are derived from accepted events, never incremented independently.
    A later primary proposal can replace a secondary proposal without double counting.
    Court inputs are unchanged; opt-in room mode uses the documented input profile.
    """
    def __init__(self, models, width, model_name="gru", room_recovery=False):
        if model_name not in MODEL_LABELS:
            raise ValueError("Choose gru or cnn before starting a recording.")
        self._model_name = model_name
        self.models = models
        self.recovery = RecoverySession(
            models.config, width, self._score, models.sampler,
            seconds_after=models.manifest["seconds_after"],
            lifecycle=True, secondary=True, wide=False, guard=True, room_recovery=room_recovery,
            room_score=self._room_score if room_recovery else None)
        self.last_view = None
        self.boxes = []
        self.revision = 0
        self._event_signature = None

    @property
    def model_name(self):
        return self._model_name

    def _score(self, xy, start, end, hoop):
        result, observed = self.models.score(xy, start, end, hoop, self.model_name)
        known = result in ("made", "missed")
        return {"predictions": {self.model_name: {
            "predicted": result if known else "unknown",
            "reason": "neural_model" if known else "insufficient_track",
            "observed": int(observed)}}}

    def _room_score(self, xy, start, end, hoop, anchor, recovery_points):
        return score_room_input(self.models, xy, start, end, hoop, anchor,
                                recovery_points, self.model_name)

    def snapshot(self):
        r = self.recovery
        events = []
        for event in sorted(r.events, key=lambda e: (e["start_tick"], e["event_id"])):
            prediction = event["predictions"][self.model_name]
            events.append(dict(
                id=event["event_id"], start_seconds=event["start_tick"]/FPS,
                end_seconds=event["end_tick"]/FPS, source=event["source"],
                terminal=event["terminal"], ending_complete=event["ending_complete"],
                **prediction))
            if "room_input" in event:
                events[-1]["room_input"] = event["room_input"]
        signature = json.dumps(events, sort_keys=True)
        if signature != self._event_signature:
            self.revision += 1
            self._event_signature = signature
        counts = dict(made=0, missed=0, unknown=0)
        for event in events:
            counts[event["predicted"]] += 1
        pending = (len(r.primary.pending) + len(r.secondary.pending)
                   + len(r.rescue_buffer))
        hoop = r.primary.hoop.box
        status = ("Recording finished · all pending attempts closed" if r.closed else
                  "Following attempt / checking recovery" if pending else
                  "Looking for hoop" if hoop is None else "Watching basket")
        result = "No attempts detected" if r.closed else "Waiting for first attempt"
        if events:
            last = events[-1]
            reason = {"incomplete_recording_end": "ending not recorded",
                      "insufficient_track": "insufficient track",
                      "basket_interaction_not_observed": "ball lost at basket",
                      "insufficient_ending_context": "ending context unavailable"}.get(last["reason"])
            label = last["predicted"] + (f" ({reason})" if reason else "")
            result = f"Shot {len(events)} · {label} · {last['observed']}/32 observed"
        self.last_view = dict(status=status, result=result, counts=counts,
            model=self.model_name, model_label=MODEL_LABELS[self.model_name],
            events=events, revision=self.revision, closed=r.closed, pending=pending,
            suppressed=len(r.suppressed), hoop=hoop, boxes=self.boxes,
            trail=[list(p) for p in r.primary.history if p[0] >= r.last_tick-30],
            recovery_trail=[list(p) for p in r.secondary.history if p[0] >= r.last_tick-30])
        if r.room_recovery:
            self.last_view.update(room_recovery=True, room_input_profile=profile_for_model(self._model_name),
                                  rejected_proposals=len(r.rejected))
        return self.last_view

    def update_detections(self, detections, seconds):
        """Same path for live YOLO and deterministic cached-detection regression."""
        if self.recovery.closed:
            raise ValueError("Recording has finished. Start a new session.")
        if not np.isfinite(seconds) or seconds < 0:
            raise ValueError("Invalid timestamp")
        tick = round(seconds * FPS)
        if tick < self.recovery.last_tick:
            raise ValueError("Video time went backwards. Start a new session.")
        if tick == self.recovery.last_tick:
            return self.last_view
        self.recovery.update(tick, detections)
        self.boxes = [[d.label, *d.xyxy] for d in detections]
        return self.snapshot()

    def update(self, image, seconds):
        if self.recovery.closed:
            raise ValueError("Recording has finished. Start a new session.")
        return self.update_detections(self.models.detector.predict(image), seconds)

    def finish(self):
        # Never advance the clock to the Stop click: there are no new measurements.
        self.recovery.finish()
        return self.snapshot()
