"""Thin adapter around the user's fine-tuned YOLO11 checkpoint."""
from dataclasses import dataclass
from pathlib import Path
import math


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    xyxy: tuple[float, float, float, float]

    def __post_init__(self):
        if len(self.xyxy) != 4 or not all(math.isfinite(v) for v in self.xyxy):
            raise ValueError("Bounding boxes must contain four finite coordinates.")
        if self.xyxy[2] <= self.xyxy[0] or self.xyxy[3] <= self.xyxy[1]:
            raise ValueError("Bounding boxes require x2 > x1 and y2 > y1.")
        if not 0 <= self.confidence <= 1:
            raise ValueError("Detection confidence must be between 0 and 1.")

    @property
    def center(self):
        x1, y1, x2, y2 = self.xyxy
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    @property
    def floor_contact(self):
        return ((self.xyxy[0] + self.xyxy[2]) / 2, self.xyxy[3])


ALIASES = {"basketball": "ball", "rim": "hoop", "person": "player"}


class YOLODetector:
    def __init__(self, model_path, confidence=0.25, image_size=640,
                 device="cpu", required=("ball", "hoop")):
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {path}. Export weights/best.pt from your "
                "existing notebook run and pass --model; no retraining is required."
            )
        if not 0 < confidence <= 1 or image_size <= 0:
            raise ValueError("Use confidence in (0,1] and a positive image size.")
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Install dependencies: python -m pip install -r requirements.txt") from exc
        self.model = YOLO(str(path))
        self.names = {int(k): ALIASES.get(str(v).lower(), str(v).lower())
                      for k, v in self.model.names.items()}
        missing = set(required) - set(self.names.values())
        if missing:
            raise ValueError(f"Checkpoint is missing classes {sorted(missing)}; found {self.names}. "
                             "Use your basketball-trained best.pt, not generic COCO weights.")
        self.options = dict(conf=confidence, imgsz=image_size, device=device, verbose=False)

    def predict(self, frame):
        result = self.model.predict(source=frame, **self.options)[0]
        if result.boxes is None:
            return []
        return [Detection(self.names[int(cls)], float(conf), tuple(map(float, box)))
                for box, conf, cls in zip(result.boxes.xyxy.cpu().tolist(),
                                          result.boxes.conf.cpu().tolist(),
                                          result.boxes.cls.cpu().tolist())]


class CachedDetector:
    """Replay saved YOLO observations in frame order; performs no new inference."""
    def __init__(self, path):
        import csv
        from collections import defaultdict
        self.frames = defaultdict(list)
        self.current_frame = 0
        with Path(path).open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if not {"frame", "label", "confidence", "x1", "y1", "x2", "y2"}.issubset(reader.fieldnames or []):
                raise ValueError("Detection cache is missing required columns.")
            for row in reader:
                frame = int(row["frame"])
                if frame < 0:
                    raise ValueError("Cached frame indices must be nonnegative.")
                self.frames[frame].append(Detection(row["label"], float(row["confidence"]),
                    tuple(float(row[k]) for k in ["x1", "y1", "x2", "y2"])))

    def predict(self, frame):
        detections = self.frames.get(self.current_frame, [])
        self.current_frame += 1
        return detections

"""Single ball association and bounded, explicitly marked interpolation."""
from collections import deque
from dataclasses import dataclass
from math import dist


@dataclass(frozen=True)
class TrackPoint:
    frame: int
    x: float
    y: float
    interpolated: bool = False


class BallTracker:
    def __init__(self, max_gap=3, max_speed=100.0, trail_length=45):
        if max_gap < 0 or max_speed <= 0 or trail_length < 2:
            raise ValueError("Invalid ball-tracker settings.")
        self.max_gap, self.max_speed = max_gap, max_speed
        self.history = deque(maxlen=trail_length)
        self.last = None
        self.frame = -1

    def update(self, frame, detections):
        """Return newly observed/interpolated points in chronological order.

        At most max_gap missing frames are interpolated, only after both endpoints
        are observed. Long gaps clear the trail; we never extrapolate missing balls.
        """
        if frame <= self.frame:
            raise ValueError("Tracker frames must strictly increase.")
        self.frame = frame
        if self.last and frame - self.last.frame > self.max_gap + 1:
            self.last = None
            self.history.clear()
        balls = [d for d in detections if d.label == "ball"]
        if self.last:
            origin = (self.last.x, self.last.y)
            eligible = [d for d in balls
                        if dist(origin, d.center) <= self.max_speed * (frame - self.last.frame)]
            chosen = min(eligible, key=lambda d: (dist(origin, d.center), -d.confidence), default=None)
        else:
            chosen = max(balls, key=lambda d: d.confidence, default=None)
        if chosen is None:
            return []
        point = TrackPoint(frame, *chosen.center)
        points = []
        if self.last:
            delta = frame - self.last.frame
            for step in range(1, delta):
                t = step / delta
                points.append(TrackPoint(self.last.frame + step,
                                         self.last.x + t * (point.x - self.last.x),
                                         self.last.y + t * (point.y - self.last.y), True))
        points.append(point)
        self.history.extend(points)
        self.last = point
        return points


class HoopTracker:
    """Hold one fixed-camera hoop briefly; avoid switching to another basket."""
    def __init__(self, max_gap=15, smoothing=0.2):
        if not isinstance(max_gap, int) or max_gap < 0 or not 0 < smoothing <= 1:
            raise ValueError("Hoop tracker needs an integer nonnegative gap and smoothing in (0,1].")
        self.max_gap, self.smoothing = max_gap, smoothing
        self.box, self.last_frame = None, -1

    def update(self, frame, detections):
        if frame - self.last_frame > self.max_gap:
            self.box = None
        hoops = [d for d in detections if d.label == "hoop"]
        if self.box:
            cx, cy = (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2
            width = self.box[2] - self.box[0]
            hoops = [h for h in hoops if dist(h.center, (cx, cy)) <= width]
            chosen = min(hoops, key=lambda h: dist(h.center, (cx, cy)), default=None)
        else:
            chosen = max(hoops, key=lambda h: h.confidence, default=None)
        if chosen:
            self.box = (tuple((1-self.smoothing)*a + self.smoothing*b
                              for a, b in zip(self.box, chosen.xyxy))
                        if self.box else chosen.xyxy)
            self.last_frame = frame
        return self.box

"""Geometric candidate detector, not proof that a ball passed through a 3D net."""
from dataclasses import asdict, dataclass


@dataclass
class ShotConfig:
    above_margin: float = 0.15
    below_margin: float = 0.35
    approach_padding: float = 1.5
    max_above: float = 4.0
    rim_padding: float = 0.0
    below_padding: float = 0.25
    max_gap: int = 3
    lost_timeout_frames: int = 0
    timeout_frames: int = 90
    cooldown_frames: int = 15

    def __post_init__(self):
        import math
        if any(not math.isfinite(v) or v < 0 for v in asdict(self).values()):
            raise ValueError("Shot settings must be finite and nonnegative.")
        if self.timeout_frames < 1 or self.max_above <= self.above_margin:
            raise ValueError("Invalid timeout or upper region.")
        if self.lost_timeout_frames and self.lost_timeout_frames < self.max_gap + 1:
            raise ValueError("lost_timeout_frames must be zero (use max_gap+1) or at least max_gap+1.")


@dataclass
class ShotEvent:
    shot_id: str
    start_frame: int
    end_frame: int
    outcome: str
    reason: str
    crossing_frame: float | None
    crossing_x: float | None
    used_interpolation: bool


class ShotAnalyzer:
    def __init__(self, config=None):
        self.config = config or ShotConfig()
        self.events = []
        self.active = None
        self.previous = None
        self.cooldown_until = -1

    def _finish(self, frame, outcome, reason):
        a = self.active
        event = ShotEvent(f"{len(self.events)+1:03d}", a["start"], frame, outcome, reason,
                          a["cross_frame"], a["cross_x"], a["interpolated"])
        self.events.append(event)
        self.active = self.previous = None
        self.cooldown_until = frame + self.config.cooldown_frames
        return event

    def tick(self, frame, hoop_available=True):
        """Expire unsupported candidates without calling them misses."""
        if self.active:
            if not hoop_available:
                return self._finish(frame, "unknown", "hoop_lost")
            lost_timeout = self.config.lost_timeout_frames or self.config.max_gap + 1
            if frame - self.previous.frame > lost_timeout:
                return self._finish(frame, "unknown", "ball_lost")
            if frame - self.active["start"] > self.config.timeout_frames:
                return self._finish(frame, "unknown", "timeout")
        return None

    def update(self, point, hoop):
        c = self.config
        if self.active:
            expired = self.tick(point.frame, hoop is not None)
            if expired:
                return expired
        if hoop is None or point.frame <= self.cooldown_until:
            return None
        if self.active is None:
            x1, y1, x2, y2 = hoop
            w = x2-x1
            if (not point.interpolated and x1-c.approach_padding*w <= point.x <= x2+c.approach_padding*w
                    and y1-c.max_above*w <= point.y <= y1-c.above_margin*w):
                self.active = dict(start=point.frame, hoop=hoop, cross_x=None,
                                   cross_frame=None, interpolated=False)
                self.previous = point
            return None
        a = self.active
        # Retain one pending attempt while an arc is temporarily out of frame,
        # but never construct a crossing segment over a gap beyond max_gap.
        if point.frame - self.previous.frame > c.max_gap + 1:
            a["cross_x"] = a["cross_frame"] = None
            self.previous = point
            return None
        x1, y1, x2, y2 = a["hoop"]  # Freeze geometry through one candidate.
        w, rim_y = x2-x1, (y1+y2)/2
        prev = self.previous
        a["interpolated"] |= point.interpolated
        if prev.y < rim_y <= point.y and point.y > prev.y:
            t = (rim_y-prev.y)/(point.y-prev.y)
            a["cross_x"] = prev.x + t*(point.x-prev.x)
            a["cross_frame"] = prev.frame + t*(point.frame-prev.frame)
        # A bounce back above the rim invalidates an earlier crossing.
        if point.y < rim_y and prev.y >= rim_y:
            a["cross_x"] = a["cross_frame"] = None
        self.previous = point
        if a["cross_x"] is not None and point.y >= rim_y+c.below_margin*w:
            inside = x1-c.rim_padding*w <= a["cross_x"] <= x2+c.rim_padding*w
            below = x1-c.below_padding*w <= point.x <= x2+c.below_padding*w
            return self._finish(point.frame, "made" if inside and below else "miss",
                                "downward_inside_crossing" if inside and below else "downward_outside_crossing")
        return None

    def flush(self, frame):
        if self.active:
            return self._finish(frame, "unknown", "end_of_video")
        return None