"""Fixed-camera shot windows built on the preserved tracker/geometric baseline."""
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
import csv
import hashlib
import json
import math

import cv2
import numpy as np

from .core import BallTracker, CachedDetector, HoopTracker, ShotAnalyzer, ShotConfig, YOLODetector
from .scoring import ReboundReviewAnalyzer
from .retry import BallRetry
from .hoop_recovery import HoopCropRetry


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def save_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class AttemptConfig:
    lookback_frames: int = 60
    min_upward_steps: int = 3
    min_rise_widths: float = 0.5
    min_step_widths: float = 0.01
    allow_partial_arcs: bool = True
    min_descending_steps: int = 2

    def __post_init__(self):
        if (self.lookback_frames < 3 or self.min_upward_steps < 1 or self.min_descending_steps < 1
                or self.min_rise_widths <= 0 or self.min_step_widths < 0):
            raise ValueError("Invalid shot-attempt settings.")


class AttemptDetector:
    """Gate the existing above-rim detector with a short ascent/partial-arc check.

    Image y increases downwards. Windows begin at a recent local low point before
    ascent, rather than retaining a whole dribbling sequence. Cropped descending
    arcs can be retained, but are explicitly marked partial. Release is an
    estimate, not a labelled biomechanical event.
    """
    def __init__(self, geometry=None, attempt=None):
        self.geometry = ShotAnalyzer(geometry or ShotConfig())
        self.attempt = attempt or AttemptConfig()
        self.history = deque(maxlen=self.attempt.lookback_frames + 1)
        self.events = []
        self.window = None

    def _evidence(self, point, hoop):
        c = self.attempt
        recent = [p for p in self.history if point.frame-p.frame <= c.lookback_frames]
        if len(recent) < 2 or hoop is None:
            return None
        width = hoop[2]-hoop[0]
        # Only the final uninterrupted segment may justify a new attempt.
        for i in range(len(recent)-1, 0, -1):
            if recent[i].frame-recent[i-1].frame > self.geometry.config.max_gap+1:
                recent = recent[i:]
                break
        if len(recent) < 2:
            return None
        peak = min(range(len(recent)), key=lambda i: recent[i].y)
        start = max(range(peak+1), key=lambda i: recent[i].y)
        ascent = recent[start:peak+1]
        steps = sum(a.y-b.y > c.min_step_widths*width for a, b in zip(ascent, ascent[1:]))
        hoop_x = (hoop[0]+hoop[2])/2
        toward = abs(point.x-hoop_x) <= abs(recent[start].x-hoop_x)+width
        if (steps >= c.min_upward_steps and (recent[start].y-recent[peak].y)/width >= c.min_rise_widths
                and toward):
            return dict(start_frame=recent[start].frame, release_frame=recent[start].frame,
                        attempt_evidence="observed_ascent", partial_arc=False)
        tail = recent[-(c.min_descending_steps+1):]
        if (c.allow_partial_arcs and len(tail) == c.min_descending_steps+1
                and all(b.y-a.y > c.min_step_widths*width for a, b in zip(tail, tail[1:]))):
            return dict(start_frame=tail[0].frame, release_frame=None,
                        attempt_evidence="partial_descending_arc", partial_arc=True)
        return None

    def _capture(self, event):
        if event is None:
            return None
        record = asdict(event)
        record["geometric_start_frame"] = event.start_frame
        record.update(self.window or {})
        self.events.append(record)
        self.window = None
        return record

    def update(self, point, hoop):
        self.history.append(point)
        if self.geometry.active is None:
            evidence = self._evidence(point, hoop)
            if evidence is None:
                return None
            result = self.geometry.update(point, hoop)
            if self.geometry.active:
                self.window = evidence
            return self._capture(result)
        return self._capture(self.geometry.update(point, hoop))

    def tick(self, frame, hoop_available):
        return self._capture(self.geometry.tick(frame, hoop_available))

    def flush(self, frame):
        return self._capture(self.geometry.flush(frame))


def analyze_video(video, model, config, output_dir, session_id, video_id, camera_id,
                  split="development", cache=None, device="cpu", max_frames=None,
                  retry_cache=None, cached_only=False, crop_retry_cache=None):
    """Extract actual observations/attempts; no ground-truth labels are generated."""
    video, model, output_dir = Path(video), Path(model), Path(output_dir)
    if not video.is_file() or not model.is_file():
        raise FileNotFoundError("Video and detector checkpoint must exist.")
    if split not in {"development", "train", "val", "test"}:
        raise ValueError("Use development/train/val/test.")
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be positive.")
    hashes = {"video": sha256(video), "model": sha256(model)}
    inference = config["inference"]
    scoring_mode = config.get("scoring", "baseline")
    if scoring_mode not in {"baseline", "rebound_review"}:
        raise ValueError("scoring must be baseline or rebound_review.")
    if cached_only and cache is None:
        raise ValueError("cached_only requires a base detection cache.")
    cached_metadata = None
    if cache is not None:
        cache = Path(cache)
        sidecar = cache.with_name(cache.name.replace("_detections.csv", "_summary.json"))
        cached_metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        if (Path(cached_metadata["video"]).resolve() != video.resolve()
                or Path(cached_metadata["model"]).resolve() != model.resolve()):
            raise ValueError("Detection-cache video/model paths do not match.")
        if any(cached_metadata["inference"][k] != inference[k] for k in ("confidence", "image_size")):
            raise ValueError("Detection-cache inference settings do not match.")
        provenance = cache.parent/"run_environment.json"
        if provenance.is_file():
            inputs = json.loads(provenance.read_text())["inputs"]
            for path, key in [(video, "video"), (model, "model")]:
                if inputs[path.name]["sha256"] != hashes[key]:
                    raise ValueError("Cached inputs have changed since inference.")
        elif cached_metadata.get("hashes") != hashes:
            raise ValueError("Cache needs input hashes or the original run_environment.json.")
        detector = CachedDetector(cache)
    else:
        detector = YOLODetector(model, inference["confidence"], inference["image_size"], device,
                                required=("ball", "hoop", "player"))
    tracker = BallTracker(**config["tracker"])
    hoop_tracker = HoopTracker(**config["hoop"])
    attempts = AttemptDetector(ShotConfig(**config["shot"]), AttemptConfig(**config["attempt"]))
    if scoring_mode == "rebound_review":
        attempts.geometry = ReboundReviewAnalyzer(ShotConfig(**config["shot"]))
    retry_options = config.get("retry", {})
    retry_mode = retry_options.get("mode", "legacy")
    if retry_mode not in {"legacy", "hoop_crop"}:
        raise ValueError("retry.mode must be legacy or hoop_crop.")
    retry = None
    if retry_options.get("enabled", False):
        retry_class = HoopCropRetry if retry_mode == "hoop_crop" else BallRetry
        extra = (
            dict(tracker=tracker, crop_cache=crop_retry_cache)
            if retry_mode == "hoop_crop" else {}
        )
        retry = retry_class(
            model, video_id, inference["confidence"],
            image_size=retry_options.get("image_size", 1280), device=device,
            cache=retry_cache, cached_only=cached_only, **extra,
        )
    if tracker.max_gap != attempts.geometry.config.max_gap:
        raise ValueError("Tracker and geometry must use the same maximum gap.")
    cap = cv2.VideoCapture(str(video))
    contexts, raw_detections = {}, []
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open video.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        size = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("A known positive video FPS is required.")
        if cached_metadata and (count != cached_metadata["frames"] or abs(fps-cached_metadata["fps"]) > 1e-6):
            raise ValueError("Cache must cover this complete video at its original FPS.")
        frame_index = 0
        while max_frames is None or frame_index < max_frames:
            if cache is None:
                ok, frame = cap.read()
                if not ok:
                    break
            else:
                if frame_index >= count:
                    break
                frame = None  # Cached replay needs no image decoding.
            detections = detector.predict(frame)
            for d in detections:
                raw_detections.append(dict(frame=frame_index, label=d.label, confidence=d.confidence,
                                           **dict(zip(("x1", "y1", "x2", "y2"), d.xyxy))))
            hoop = hoop_tracker.update(frame_index, detections)
            # Keep the exported base cache unchanged; retries are saved separately.
            if retry is not None:
                detections = retry.apply(
                    frame_index, detections, hoop, tracker.last,
                    tracker.max_gap, frame, cap,
                )
            contexts[frame_index] = dict(frame=frame_index, time_seconds=frame_index/fps,
                ball_x=None, ball_y=None, confidence=0., interpolated=False,
                hoop=list(hoop) if hoop else None,
                players=[dict(xyxy=list(d.xyxy), confidence=d.confidence) for d in detections if d.label == "player"])
            for point in tracker.update(frame_index, detections):
                row = contexts[point.frame]
                confidence = 0. if point.interpolated else max(
                    (d.confidence for d in detections if d.label == "ball" and
                     np.allclose(d.center, [point.x, point.y], atol=1e-5)), default=0.)
                row.update(ball_x=point.x, ball_y=point.y, confidence=confidence, interpolated=point.interpolated)
                attempts.update(point, row["hoop"])
            attempts.tick(frame_index, hoop is not None)
            frame_index += 1
        if not contexts:
            raise ValueError("No decodable frames.")
        if max_frames is None and len(contexts) != count:
            raise ValueError("Video decoding ended early; partial data was not published.")
        attempts.flush(frame_index-1)
    finally:
        cap.release()
    records = []
    for event in attempts.events:
        event = dict(event)
        event.update(shot_id=f"{video_id}_{event['shot_id']}", video_id=video_id, session_id=session_id,
                     camera_id=camera_id, split=split, outcome_source="geometric_prediction")
        records.append(event)
    metadata = dict(video=str(video.resolve()), model=str(model.resolve()), hashes=hashes,
                    session_id=session_id, video_id=video_id, camera_id=camera_id, split=split,
                    fps=fps, frames=len(contexts), image_size=size, config=config,
                    inference=cached_metadata["inference"] if cached_metadata else {**inference, "device":str(device)},
                    cache=str(cache) if cache else None, label_status="unlabelled development predictions")
    metadata.update(
        scoring_mode=scoring_mode,
        retry_frames=len(retry.log) if retry else 0,
        retry_new_inference_frames=sum(not row["reused"] for row in retry.log) if retry else 0,
    )
    if isinstance(retry, HoopCropRetry):
        metadata.update(
            retry_mode="hoop_crop",
            crop_retry_frames=len(retry.crop_log),
            crop_retry_new_inference_frames=sum(not r["reused"] for r in retry.crop_log),
            crop_image_size=retry.crop_image_size,
            crop_widths=retry.crop_widths,
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    # Give new caches the same verified sidecar convention as the original cache.
    cache_out = output_dir/f"{video.stem}_detections.csv"
    if cache is not None and cache.resolve() == cache_out.resolve():
        raise ValueError("Use a different output directory to preserve the source cache.")
    save_csv(cache_out, raw_detections, ["frame", "label", "confidence", "x1", "y1", "x2", "y2"])
    save_json(output_dir/f"{video.stem}_summary.json", metadata)
    save_json(output_dir/"observations.json", list(contexts.values()))
    save_json(output_dir/"shots.json", records)
    save_csv(output_dir/"shots.csv", records, ["shot_id", "session_id", "video_id", "start_frame", "end_frame",
             "release_frame", "outcome", "reason", "partial_arc", "attempt_evidence", "split", "outcome_source"])
    if retry is not None:
        save_json(output_dir/"retry_detections.json", retry.records())
    if isinstance(retry, HoopCropRetry):
        save_json(output_dir/"crop_retry_detections.json", retry.crop_records())
    save_json(output_dir/"metadata.json", metadata)
    return records, list(contexts.values()), metadata
