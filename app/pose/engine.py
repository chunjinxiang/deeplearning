"""Live pose engine: frames in, overlay data and shot events out (no UI; the demo and a dashboard wrap it).

Per frame: YOLO11-pose -> IoU tracking (rolling 3 s keypoint buffer per person) -> shooter choice (the
clicked player, else the largest, most central person; a clicked player who disappears is re-acquired
by torso colour for up to 10 s) -> streaming ball-free release detection. On each
release the shot window (1.0 s before to 0.3 s after) goes through exactly the training preprocessing
and is scored with the final models (``courtvision.pose.live``: B2 consistency score, B5-kNN deviation
map, per-phase scores and one feedback sentence) against the active player profile. Identity is only a
suggestion ("Looks like <name>"): the active profile changes only when the user accepts it.

``Engine.process(frame, timestamp)`` returns a ``Result`` with ``overlay`` (what to draw) and ``events``
(release, shot_scored, shot_skipped, player_selected, player_reacquired, player_lost, ...).
``select_player(x, y)`` and ``clear_selection()`` let any UI choose the player to follow.
"""
import time
import warnings
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from courtvision.pose import deploy, extract, kinematics, live, release, shot_detect
from courtvision.pose.preprocess import GRID48

LITE_SIZES = {"file": 960, "live": 640}
LITE_STOCK = "yolo11n-pose"
LITE_STUDENT = "distill-own-trackid-960"       # task 12; the weights are not committed
LITE_STUDENT_SHA256 = "2aff9b54a2db6395d6a26c51e9265cd0cb29f23d5b773e0ba7f07237044df856"
LITE_STUDENT_PATH = extract.ROOT / ".cache/models" / f"{LITE_STUDENT}.pt"
DETECTORS = {"lite-court": (LITE_STUDENT, LITE_SIZES), "lite-general": (LITE_STOCK, LITE_SIZES),
             "accurate": ("yolo11m-pose", {"file": 1280, "live": 1280}),
             "max": ("yolo11x-pose", {"file": 1920})}                # task 12's teacher, one pass; video files only (post-freeze task A)
ALIASES = {"lite": "lite-court", "lite-stock": "lite-general"}      # the names before task 12b, kept for saved runs and scripts
FILE_ONLY = ("max", "m3")
# Post-freeze task A (data/pose/max_model.json): max feeds the scorers only if its scores agree with Accurate's (pooled Spearman at least
# 0.9 for V1 upper and V1 upper + A on old own shots). Otherwise it is for pose display only: no enrolment and no score.
MAX_FEEDS_SCORERS = False
DISPLAY_ONLY_NOTE = "max is for pose display only: its scores didn't agree closely enough with Accurate's (app/pose/README.md)"
# M3 (task 12c): pose display only, for video files. Its scores didn't agree with Accurate's, and it didn't help V1 upper (post-M3 task), so
# with "m3" stock Accurate's joints are still tracked and scored, and M3 only draws the skeleton. The weights are not committed.
M3_DISPLAY = "generality-m3-960"
M3_DISPLAY_SHA256 = "0e2023b92c579165dae99732629719eeb3f6797492dca9c74ded7fc6420c0155"
M3_DISPLAY_PATH = extract.ROOT / ".cache/models" / f"{M3_DISPLAY}.pt"
DISPLAY_MODELS = {"m3": ("accurate", M3_DISPLAY_PATH, M3_DISPLAY_SHA256)}      # choice: (detector whose joints are scored, weights, sha256)
DISPLAY_IOU = 0.5              # a display person draws a tracked person if their boxes overlap at least this much
M3_NOTE = "m3: the skeleton is drawn from M3 (task 12c); the joints that are scored come from stock Accurate, unchanged"


SCORERS = ("v1-upper", "upper", "deep", "b2")
# The final tests (pose_03), after the online re-run with corrected hands: V1 upper passed the one rule for all candidates with the highest AUC and
# is the default; A stays the classical scorer; V1 upper + A earned the "Deep" option in the session test.
FROZEN_SCORERS = {"v1-upper": ("V1 upper", "score_calibration_v1-upper.json"), "deep": ("V1 upper + A", "score_calibration_fusion.json")}


def frozen_scorer(choice, device=None, backend="torch"):
    """(model behind the score, mapping) of a frozen scorer, or (None, None) if its fit isn't on this machine."""
    from courtvision.pose import deep_last, frozen
    name, mapping = FROZEN_SCORERS[choice]
    model = frozen.saved_fit(name, device, backend)
    if model is None:
        return None, None
    return (deep_last.FusionDistance(model) if choice == "deep" else model), live.load_score_calibration(extract.ROOT / "data/pose" / mapping)


def default_model(live):
    """``lite-general`` for a webcam or stream, ``lite-court`` for a video file. The court Lite (task 12) finds players on our court that
    stock misses, but it scores about 0 on COCO and often finds nobody on an unfamiliar scene, which is what a webcam usually shows."""
    return "lite-general" if live else "lite-court"
BUFFER_S = 3.0                 # keypoints kept per track
TRACK_TIMEOUT_S = 0.5          # a track unseen this long is dropped
REACQUIRE_S = 10.0             # a lost selected player is searched for by torso colour this long
FALLBACK_REACQUIRE_S = 1.0     # without a colour signature (no frames): nearest person, this long
REACQUIRE_HEIGHTS = 1.5        # position check: within this many box heights of the last position ...
REACQUIRE_SPEED = 1.0          # ... plus this many box heights per second lost
HEIGHT_RATIO = (0.33, 3.0)     # size check: new box height / height while confidently tracked (wide:
                               # the player can walk towards the camera before leaving the frame)
SIGNATURE_BINS = (12, 4)       # hue x saturation histogram of the shoulder-to-hip box
SIGNATURE_CONF = 0.6           # torso joints must be this confident for a signature
SIGNATURE_RATE = 0.02          # running-average weight of each new signature (slow: about 2 s half-life)
OVERLAP_IOU = 0.02             # another person's box overlapping more than this makes a torso unreliable
SWAP_FRAMES = 15               # clear frames in a row with the wrong colour: the track has swapped to someone else
COLOUR_THRESHOLD = 0.6         # Bhattacharyya distance; on practice_session_02 training_180_360 (not a replay
                               # clip) averaged signature vs single frame: same player 96% pass, red vs navy 0%
COLOUR_FRAMES = 3              # frames in a row a candidate must match
WINDOW_AFTER_S = float(GRID48[-1])
CONFIRM_S = 0.15               # extra wait after the window end before a release is final
MIN_ELBOW_DEG = 140.0          # the shooting elbow must be this straight at release (a raised bent arm is no shot)
HIGHLIGHT_S = 2.0              # the deviating joint stays highlighted this long
FPS_FRAMES = 30
LOST_MESSAGE = "player lost - click to reselect"


# ---------------------------------------------------------------- frames and detections

class FrameSource:
    """Frames from a webcam index, a video file (played at its real frame rate, dropping frames when
    processing is slower) or a stream URL. Iterating yields (frame, timestamp in seconds)."""

    def __init__(self, setting, realtime=True):
        import cv2
        self.cv2 = cv2
        self.setting = int(setting) if str(setting).isdigit() else str(setting)
        self.is_file = isinstance(self.setting, str) and Path(self.setting).is_file()
        self.capture = cv2.VideoCapture(self.setting)
        if not self.capture.isOpened():
            raise ValueError(f"Cannot open video source {setting!r}.")
        self.fps = self.capture.get(cv2.CAP_PROP_FPS) or 30.0
        self.realtime, self.dropped, self.frames = realtime, 0, 0

    def __iter__(self):
        start, index = time.perf_counter(), -1
        while True:
            if self.is_file and self.realtime:
                behind = int((time.perf_counter() - start) * self.fps) - (index + 1)
                for _ in range(max(0, behind)):                # drop frames to stay at real speed
                    if not self.capture.grab():
                        return
                    index += 1
                    self.dropped += 1
            ok, frame = self.capture.read()
            if not ok:
                return
            index += 1
            self.frames += 1
            if self.is_file:
                if self.realtime:
                    ahead = index / self.fps - (time.perf_counter() - start)
                    if ahead > 0:
                        time.sleep(ahead)
                yield frame, index / self.fps
            else:
                yield frame, time.perf_counter() - start

    def close(self):
        self.capture.release()


def lite_student_weights():
    """The distilled Lite weights, or None with a warning if they are not on this machine."""
    if not LITE_STUDENT_PATH.is_file():
        warnings.warn(f"{LITE_STUDENT_PATH.name} is not in .cache/models, so Lite falls back to stock {LITE_STOCK}, "
                      "which finds far fewer distant players.", stacklevel=3)
        return None
    if extract.digest(LITE_STUDENT_PATH) != LITE_STUDENT_SHA256:
        raise ValueError(f"{LITE_STUDENT_PATH.name} does not match the recorded sha256.")
    return LITE_STUDENT_PATH


def make_detectors(model=None, device=None, imgsz=None, live=False, backend="torch", int8=False):
    """(detector whose joints are tracked and scored, display detector or None). For "m3", stock Accurate is the first and M3 the
    second, at Accurate's input size; any other choice has no display detector."""
    choice = ALIASES.get(model, model)
    if choice not in DISPLAY_MODELS:
        return PoseDetector(model, device=device, imgsz=imgsz, live=live, backend=backend, int8=int8), None
    if live:
        raise ValueError(f"--model {choice} is for video files only: it runs two pose models on every frame")
    scored_by, weights, sha256 = DISPLAY_MODELS[choice]
    if not weights.is_file():
        raise FileNotFoundError(f"{weights.name} is not in .cache/models: --model {choice} needs it (not committed; see app/pose/README.md)")
    if extract.digest(weights) != sha256:
        raise ValueError(f"{weights.name} does not match the recorded sha256.")
    detector = PoseDetector(scored_by, device=device, imgsz=imgsz, live=live, backend=backend, int8=int8)
    display = PoseDetector(scored_by, device=device, imgsz=detector.imgsz, live=live, weights=weights)
    display.choice = choice
    return detector, display


class PoseDetector:
    """YOLO11-pose: "lite-court" = yolo11n-pose fine-tuned on our court (task 12), "lite-general" = stock yolo11n-pose,
    "accurate" = stock yolo11m-pose, "max" = yolo11x-pose at 1920 px, for video files only; "lite" and "lite-stock" are the earlier
    names. With no model, the source decides (``default_model``).
    Returns boxes [N, 4] and keypoints [N, 17, 3] (x, y, confidence) in frame pixels.
    The input size defaults by source: video files can afford more than a laptop webcam (``live=True``); ``imgsz``
    overrides it, and ``weights`` runs another weights file at that model's input sizes."""

    def __init__(self, model=None, device=None, imgsz=None, live=False, weights=None, backend="torch", int8=False):
        self.choice = ALIASES.get(model, model) or default_model(live)
        if self.choice in FILE_ONLY and live:
            raise ValueError(f"--model {self.choice} is for video files only: it is too slow for a webcam or stream")
        name, sizes = DETECTORS[self.choice]
        if name == LITE_STUDENT and weights is None:
            weights = lite_student_weights()
            name = LITE_STOCK if weights is None else name
        self.name, self.imgsz = name, imgsz or sizes["live" if live else "file"]
        self.device = deploy.resolve_device(device)
        exported, self.backend = (None, "torch") if weights is not None and Path(weights).stem != LITE_STUDENT else \
            deploy.pose_weights(Path(weights).stem if weights is not None else name, self.imgsz, backend, int8 and backend == "openvino")
        if exported is not None:
            self.model, self.device = extract.load_weights(exported), deploy.predict_device(self.backend, self.device)
        else:
            self.model = extract.load_model(name) if weights is None else extract.load_weights(weights)
        if weights is not None:
            self.name = Path(weights).stem

    def __call__(self, frame):
        result = self.model.predict(frame, imgsz=self.imgsz, conf=extract.DETECTION_CONF, device=self.device,
                                    verbose=False)[0]
        if not len(result.boxes):
            return np.zeros((0, 4)), np.zeros((0, 17, 3))
        return result.boxes.xyxy.cpu().numpy().astype(float), result.keypoints.data.cpu().numpy().astype(float)


# ---------------------------------------------------------------- tracking and selection

@dataclass
class Track:
    id: int
    times: deque = field(default_factory=deque)
    boxes: deque = field(default_factory=deque)
    keypoints: deque = field(default_factory=deque)

    def add(self, t, box, keypoints):
        self.times.append(float(t))
        self.boxes.append(np.asarray(box, float))
        self.keypoints.append(np.asarray(keypoints, float))
        while self.times and self.times[0] < t - BUFFER_S:
            for buffer in (self.times, self.boxes, self.keypoints):
                buffer.popleft()

    @property
    def last_time(self):
        return self.times[-1]

    @property
    def box(self):
        return self.boxes[-1]

    def arrays(self):
        return np.array(self.times), np.array(self.boxes), np.array(self.keypoints)


def torso_signature(frame, keypoints, box, min_conf=SIGNATURE_CONF):
    """Normalised H-S histogram of the shoulder-to-hip box, or None unless the torso is confidently seen
    and the person's box is inside the frame (a person cut off by the edge gives a partial torso)."""
    if frame is None or (keypoints[[5, 6, 11, 12], 2] < min_conf).any():
        return None
    high, wide = frame.shape[:2]
    if box[0] <= 1 or box[1] <= 1 or box[2] >= wide - 2 or box[3] >= high - 2:
        return None
    torso = extract.torso_box(keypoints)
    if torso is None:
        return None
    x1, y1, x2, y2 = np.clip(torso, 0, [wide, high] * 2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    histogram = cv2.calcHist([hsv], [0, 1], None, list(SIGNATURE_BINS), [0, 180, 0, 256])
    return histogram / max(float(histogram.sum()), 1.0)


def colour_distance(a, b):
    """Bhattacharyya distance between two signatures: 0 = the same colours, 1 = no overlap."""
    return float(cv2.compareHist(a.astype(np.float32), b.astype(np.float32), cv2.HISTCMP_BHATTACHARYYA))


def centre(box):
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


def height(box):
    return float(box[3] - box[1])


class StreamTracker:
    """Greedy IoU tracking (``extract.box_iou``) with a rolling keypoint buffer per track."""

    def __init__(self, iou_threshold=extract.IOU_THRESHOLD):
        self.iou_threshold, self.tracks, self.next_id = iou_threshold, {}, 0

    def update(self, t, boxes, keypoints):
        """Add one frame's detections; returns the ids of the tracks seen in this frame."""
        for track_id in [i for i, tr in self.tracks.items() if t - tr.last_time > TRACK_TIMEOUT_S]:
            del self.tracks[track_id]
        active = list(self.tracks.values())
        seen, taken = [], set()
        if active and len(boxes):
            iou = extract.box_iou(boxes, [tr.box for tr in active])
            for d, a in sorted(np.ndindex(iou.shape), key=lambda p: -iou[p]):
                if iou[d, a] < self.iou_threshold:
                    break
                if d in taken or active[a].id in seen:
                    continue
                taken.add(d)
                active[a].add(t, boxes[d], keypoints[d])
                seen.append(active[a].id)
        for d in range(len(boxes)):
            if d not in taken:
                track = Track(self.next_id)
                track.add(t, boxes[d], keypoints[d])
                self.tracks[track.id] = track
                seen.append(track.id)
                self.next_id += 1
        return seen


# ---------------------------------------------------------------- release detection

class ReleaseDetector:
    """Streaming ball-free release detection on one track's buffer, with the offline rule
    (``shot_detect.raise_events`` + ``release.ballfree_release``) plus a minimum elbow extension.

    A release is reported once the post-release window is complete (release + 0.3 s + ``CONFIRM_S``);
    releases within ``shot_detect.MERGE_S`` of the previous one belong to the same shot.
    """

    def __init__(self, min_elbow=MIN_ELBOW_DEG, confirm_s=CONFIRM_S, merge_s=shot_detect.MERGE_S):
        self.min_elbow, self.confirm_s, self.merge_s = min_elbow, confirm_s, merge_s
        self.last_release = -np.inf

    def check(self, times, boxes, keypoints, now, side=None):
        """The confirmed release of a new shot as a dict (time, side, peak_rise, elbow), or None."""
        if len(times) < 3:
            return None
        rise = extract.wrist_rise(keypoints, boxes)
        points = kinematics.image_points(keypoints)
        candidates = []
        for side_index, arm in enumerate(kinematics.SIDES):
            if side is not None and arm != side:
                continue
            for first, last in shot_detect.raise_events(rise[:, side_index], times):
                peak = first + int(np.nanargmax(rise[first:last + 1, side_index]))
                found = release.ballfree_release(points, times, side=arm, up=kinematics.UP_IMAGE,
                                                 search=(max(0, first - 1), peak))
                if not found.found or times[found.frame] <= self.last_release + self.merge_s:
                    continue
                elbow = float(kinematics.elbow_angle(points[found.frame:found.frame + 1], arm)[0])
                if elbow >= self.min_elbow:
                    candidates.append({"time": float(times[found.frame]), "side": arm,
                                       "peak_rise": float(rise[peak, side_index]), "elbow": elbow})
        if not candidates:
            return None
        earliest = min(c["time"] for c in candidates)
        if now < earliest + WINDOW_AFTER_S + self.confirm_s:
            return None
        best = max([c for c in candidates if c["time"] - earliest < self.merge_s], key=lambda c: c["peak_rise"])
        self.last_release = best["time"]
        return best


# ---------------------------------------------------------------- engine

@dataclass
class Profile:
    name: str
    hand: str                                   # shooting hand: "right" or "left"
    references: np.ndarray                      # normalised reference windows [k, 48, 17, 3]
    review: dict = None                         # enrolment review decisions
    normalisation: dict = None                  # median and spread of the leave-one-out B2 distances
    spots: list = None                          # where each reference was taken in the frame (``live.shot_spot``)


PROFILES_DIR = extract.ROOT / "outputs/pose/profiles"


class ProfileStore:
    """Player profiles as <name>.json (name, shooting hand, when, model, review decisions, distance
    normalisation, enrolment spots) + <name>.npz (reference windows)."""

    def __init__(self, folder=PROFILES_DIR):
        self.folder = Path(folder)

    @staticmethod
    def slug(name):
        return "".join(c if c.isalnum() or c in "-_" else "_" for c in name.strip()) or "player"

    def save(self, profile):
        import json
        self.folder.mkdir(parents=True, exist_ok=True)
        stem = self.folder / self.slug(profile.name)
        np.savez_compressed(stem.with_suffix(".npz"), references=np.asarray(profile.references, np.float32))
        stem.with_suffix(".json").write_text(json.dumps(
            {"name": profile.name, "hand": profile.hand, "references": int(len(profile.references)),
             "created": time.strftime("%Y-%m-%d %H:%M:%S"), "score_model": f"B2 ({live.FINAL_COMPONENTS} components)",
             "map_model": "B5-kNN", "review": profile.review, "normalisation": profile.normalisation,
             "spots": profile.spots}, indent=1) + "\n", encoding="utf-8")
        return stem

    def load(self, name):
        import json
        stem = self.folder / self.slug(name)
        info = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
        return Profile(info["name"], info["hand"], np.load(stem.with_suffix(".npz"))["references"].astype(float),
                       info.get("review"), info.get("normalisation"), info.get("spots"))

    def load_all(self):
        import json
        if not self.folder.is_dir():
            return {}
        names = [json.loads(p.read_text(encoding="utf-8"))["name"] for p in sorted(self.folder.glob("*.json"))]
        return {name: self.load(name) for name in names}


@dataclass
class Result:
    overlay: dict
    events: list


class Engine:
    """Frames -> overlay + events. ``detector`` may be None when detections are passed to ``update``."""

    def __init__(self, detector=None, b2=None, store=None, identity_threshold=None, score_norm="spread", scorer=None, device=None, backend=None,
                 display_detector=None):
        self.detector = detector
        self.display_detector = display_detector       # draws only: tracking, releases, enrolment and scores never read it
        self.display_model = getattr(display_detector, "choice", None) if display_detector is not None else None
        self.display = None                            # the display model's (boxes, keypoints) of the latest frame
        self.device = device or getattr(detector, "device", None) or "auto"         # the scorers' device follows the pose model's
        self.backend = backend or getattr(detector, "backend", "torch")
        self.b2 = b2
        self.scorer_name = scorer or ("b2" if b2 is not None else "v1-upper")  # one of SCORERS; a given B2 means b2
        self.display_only = getattr(detector, "choice", None) == "max" and not MAX_FEEDS_SCORERS   # post-freeze task A
        self.score_norm = score_norm                   # ``live.FormScorer``: "spread", or "median" to compare
        self.tracker = StreamTracker()
        self.releases = ReleaseDetector()
        self.profile, self.scorer = None, None
        self.store = store if store is not None else ProfileStore()
        self.profiles = self.store.load_all()
        self.scorers, self.enrolment, self.suggestion = {}, None, None
        self.identity_threshold = identity_threshold
        if len(self.profiles) == 1:
            self.set_profile(next(iter(self.profiles.values())))
        self.selected, self.selection_box, self.lost_since, self.lost = None, None, None, False
        self.others_at_loss, self.streaks, self.reacquisitions = set(), {}, []
        self.mismatches, self.rejected_track, self.swaps = 0, None, []
        self.signature, self.reference_height = None, None
        self.shooter, self.visible = None, []
        self.card, self.highlight_until, self.last_release_time = None, -np.inf, -np.inf
        self.frame_size = None
        self.wall_times, self.stream_wall = deque(maxlen=FPS_FRAMES), deque()
        self.now = 0.0

    # ------------------------------------------------ profiles and selection

    def set_profile(self, profile):
        """Score shots against this profile (``Profile``), or None for detection only."""
        self.profile = profile
        self.scorer = self.profile_scorer(profile) if profile else None
        if profile is not None:
            self.profiles.setdefault(profile.name, profile)

    def final_b2(self):
        if self.b2 is None:
            self.b2 = live.final_b2()
        return self.b2

    def build_scorer(self, profile):
        """The upper-body scores keep B2 for identity, and work out their normalisation from the references: a profile stores B2's.
        "v1-upper" and "deep" use their frozen fit and mapping (pose_03); without the fit on this machine they fall back to "upper"."""
        if self.scorer_name == "b2":
            return live.FormScorer(profile.references, self.final_b2(), norm=self.score_norm, normalisation=profile.normalisation)
        model, calibration = frozen_scorer(self.scorer_name, self.device, self.backend) if self.scorer_name in FROZEN_SCORERS else (None, None)
        if model is None:
            model, calibration = live.final_part("a"), live.load_score_calibration(live.UPPER_CALIBRATION_JSON)
        return live.FormScorer(profile.references, model, norm=self.score_norm, legs=live.final_part("lower"), identity=self.final_b2(), calibration=calibration)

    def profile_scorer(self, profile):
        if profile.name not in self.scorers or self.scorers[profile.name].references.shape != profile.references.shape:
            self.scorers[profile.name] = self.build_scorer(profile)
        return self.scorers[profile.name]

    def prepare_profiles(self):
        """Build every profile's scorer now, so the first shot is not slowed down."""
        for profile in self.profiles.values():
            self.profile_scorer(profile)

    def cycle_profile(self):
        """The next saved profile becomes active; returns its name, or None if there are no profiles."""
        names = sorted(self.profiles)
        if not names:
            return None
        current = self.profile.name if self.profile else None
        name = names[(names.index(current) + 1) % len(names)] if current in names else names[0]
        self.set_profile(self.profiles[name])
        self.suggestion = None
        return name

    def accept_suggestion(self):
        """Make the suggested player the active profile; identity never switches it on its own."""
        if not self.suggestion or self.suggestion["kind"] != "match":
            return None
        name = self.suggestion["name"]
        self.set_profile(self.profiles[name])
        self.suggestion = None
        return {"type": "profile_accepted", "name": name}

    def start_enrolment(self, name, hand, shots=live.ENROLMENT_SHOTS):
        """Start reviewed enrolment: each detected shot waits in a queue for ``review_candidate``; once
        ``shots`` are accepted, outliers go through ``review_outlier``; then the profile is saved."""
        if hand not in ("right", "left"):
            raise ValueError("hand must be 'right' or 'left'")
        if self.display_only:
            return {"type": "enrolment_refused", "reason": DISPLAY_ONLY_NOTE}
        self.enrolment = {"name": name, "hand": hand, "target": shots, "stage": "collect", "queue": [], "accepted": [],
                          "flagged": [], "log": [], "outliers": None}
        return {"type": "enrolment_started", "name": name, "hand": hand, "shots": shots}

    def enrol(self, window, reason, found, spot=None):
        """Queue a detected shot for review; the live video keeps running meanwhile."""
        enrolment = self.enrolment
        if enrolment["stage"] != "collect":
            return [{"type": "shot_skipped", "reason": "enrolment review in progress"}]
        record = {"number": len(enrolment["log"]) + 1, "release_time": found["time"], "decision": None,
                  "loo_distance": None, "flagged": False, "outlier_decision": None}
        enrolment["log"].append(record)
        if window is None:
            record["decision"] = f"unusable: {reason}"
            return [{"type": "shot_skipped", "reason": reason}]
        enrolment["queue"].append({"record": record, "window": window, "spot": spot})
        return [{"type": "enrolment_candidate", "number": record["number"], "time": found["time"],
                 "queued": len(enrolment["queue"])}]

    def review(self):
        """What is waiting for a Y/N answer: a candidate shot, a flagged outlier, or None."""
        enrolment = self.enrolment
        if not enrolment:
            return None
        if enrolment["stage"] == "outliers" and enrolment["flagged"]:
            item = enrolment["flagged"][0]
            return {"kind": "outlier", "number": item["record"]["number"], "window": item["window"],
                    "distance": item["record"]["loo_distance"], "limit": enrolment["outliers"]["limit"],
                    "median": enrolment["outliers"]["median"], "left": len(enrolment["flagged"])}
        if enrolment["queue"]:
            item = enrolment["queue"][0]
            return {"kind": "candidate", "number": item["record"]["number"], "window": item["window"],
                    "time": item["record"]["release_time"], "accepted": len(enrolment["accepted"]),
                    "target": enrolment["target"],
                    "left": len(enrolment["queue"])}
        return None

    def answer_review(self, yes):
        """Y or N on whatever ``review`` shows; returns the resulting events."""
        current = self.review()
        if current is None:
            return []
        return self.review_outlier(yes) if current["kind"] == "outlier" else self.review_candidate(yes)

    def review_candidate(self, accept):
        """Accept or reject the oldest candidate shot."""
        enrolment = self.enrolment
        item = enrolment["queue"].pop(0)
        item["record"]["decision"] = "accepted" if accept else "rejected"
        if accept:
            enrolment["accepted"].append(item)
        events = [{"type": "enrolment_progress", "name": enrolment["name"], "number": item["record"]["number"],
                   "decision": item["record"]["decision"], "done": len(enrolment["accepted"]),
                   "shots": enrolment["target"]}]
        if len(enrolment["accepted"]) >= enrolment["target"]:
            for spare in enrolment["queue"]:
                spare["record"]["decision"] = "not needed"
            enrolment["queue"] = []
            events += self.check_outliers()
        return events

    def check_outliers(self):
        """Flag enrolment shots far from the others (``live.flag_outliers``) for a keep or drop decision."""
        enrolment = self.enrolment
        outliers = live.flag_outliers(self.final_b2(), [item["window"] for item in enrolment["accepted"]])
        enrolment["outliers"] = outliers
        for item, distance in zip(enrolment["accepted"], outliers["distances"]):
            item["record"]["loo_distance"] = distance
        flagged = [enrolment["accepted"][i] for i in outliers["flagged"]
                   if enrolment["accepted"][i]["record"]["outlier_decision"] is None]
        for item in flagged:
            item["record"]["flagged"] = True
        if not flagged:
            return self.finish_enrolment()
        enrolment["stage"], enrolment["flagged"] = "outliers", flagged
        return [{"type": "enrolment_outliers", "numbers": [item["record"]["number"] for item in flagged],
                 "limit": outliers["limit"], "rule": live.OUTLIER_RULE}]

    def review_outlier(self, keep):
        """Keep or drop the oldest flagged shot; fewer than ``live.MIN_PROFILE_SHOTS`` left means more shots."""
        enrolment = self.enrolment
        item = enrolment["flagged"].pop(0)
        item["record"]["outlier_decision"] = "kept" if keep else "dropped"
        events = [{"type": "enrolment_outlier_decision", "number": item["record"]["number"],
                   "decision": item["record"]["outlier_decision"]}]
        if not keep:
            enrolment["accepted"].remove(item)
        if enrolment["flagged"]:
            return events
        needed = min(live.MIN_PROFILE_SHOTS, enrolment["target"])
        if len(enrolment["accepted"]) < needed:
            enrolment["stage"], enrolment["target"] = "collect", needed
            return events + [{"type": "enrolment_progress", "name": enrolment["name"], "number": None,
                              "decision": "more shots needed", "done": len(enrolment["accepted"]), "shots": needed}]
        return events + self.finish_enrolment()

    def finish_enrolment(self):
        enrolment = self.enrolment
        review = {"rule": live.OUTLIER_RULE, "median": enrolment["outliers"]["median"],
                  "limit": enrolment["outliers"]["limit"], "shots": enrolment["log"]}
        windows = np.array([item["window"] for item in enrolment["accepted"]])
        spots = [item["spot"] for item in enrolment["accepted"]]
        profile = Profile(enrolment["name"], enrolment["hand"], windows, review,
                          live.profile_normalisation(live.leave_one_out_distances(self.final_b2(), windows)),
                          None if any(spot is None for spot in spots) else spots)
        path = self.store.save(profile)
        self.profiles[profile.name] = profile
        self.scorers.pop(profile.name, None)
        self.enrolment = None
        self.set_profile(profile)
        return [{"type": "profile_saved", "name": profile.name, "references": len(profile.references),
                 "path": str(path.with_suffix(".json"))}]

    def suggest(self, found, times, keypoints):
        """Nearest profile by relative B2 distance as a suggestion, or "unknown player" above the threshold."""
        distances = {}
        for name, profile in self.profiles.items():
            window, _ = live.shot_window(times, keypoints, found["time"], profile.hand)
            if window is not None:
                distances[name] = self.profile_scorer(profile).relative_distance(window)
        if not distances:
            return []
        nearest = min(distances, key=distances.get)
        block = live.load_identity_block(len(self.profiles[nearest].references))
        threshold = block["threshold"] if self.identity_threshold is None else self.identity_threshold
        confidence = live.identity_confidence(distances[nearest], block)
        active = self.profile.name if self.profile else None
        if distances[nearest] > threshold:
            self.suggestion = {"kind": "unknown", "name": None, "confidence": confidence, "text": "Unknown player - enrol?"}
        elif nearest != active:
            self.suggestion = {"kind": "match", "name": nearest, "confidence": confidence,
                               "text": f"Looks like {nearest} ({confidence:.0%}) - press A to accept"}
        else:
            self.suggestion = None
        if self.suggestion is None:
            return []
        return [{"type": "identity_suggestion", **self.suggestion, "relative_distances": distances, "threshold": threshold}]

    def select_player(self, x, y):
        """Follow the person whose box contains (x, y) (the smallest such box), else the nearest box."""
        tracks = [self.tracker.tracks[i] for i in self.visible if i in self.tracker.tracks]
        if not tracks:
            return None
        inside = [tr for tr in tracks if tr.box[0] <= x <= tr.box[2] and tr.box[1] <= y <= tr.box[3]]
        if inside:
            chosen = min(inside, key=lambda tr: (tr.box[2] - tr.box[0]) * (tr.box[3] - tr.box[1]))
        else:
            chosen = min(tracks, key=lambda tr: np.linalg.norm(centre(tr.box) - [x, y]))
        self.selected, self.selection_box, self.lost_since, self.lost = chosen.id, chosen.box.copy(), None, False
        self.signature, self.reference_height, self.streaks = None, height(chosen.box), {}
        self.mismatches, self.rejected_track = 0, None
        self.shooter = chosen.id
        return chosen.id

    def clear_selection(self):
        """Back to the automatic choice (largest, most central person)."""
        self.selected, self.selection_box, self.lost_since, self.lost = None, None, None, False
        self.signature, self.reference_height, self.streaks = None, None, {}
        self.mismatches, self.rejected_track = 0, None

    def overlapped(self, track):
        """Is another visible person's box on top of this one? Then its torso may show their colours."""
        others = [self.tracker.tracks[i].box for i in self.visible if i != track.id]
        return bool(others) and float(extract.box_iou([track.box], others).max()) > OVERLAP_IOU

    def check_torso(self, track, frame, t, events):
        """Learn the followed player's torso colour from clear, confident, matching frames, and notice when
        the track has silently swapped to someone else. Returns False after a swap."""
        signature = None if self.overlapped(track) else torso_signature(frame, track.keypoints[-1], track.box)
        if signature is None:
            return True
        if self.signature is None:
            self.signature, self.reference_height = signature, height(track.box)
            return True
        distance = colour_distance(self.signature, signature)
        if distance <= COLOUR_THRESHOLD:
            self.mismatches = 0
            self.signature = (1 - SIGNATURE_RATE) * self.signature + SIGNATURE_RATE * signature
            self.reference_height = height(track.box)
            return True
        self.mismatches += 1
        if self.mismatches < SWAP_FRAMES:
            return True
        self.mismatches, self.rejected_track, self.lost_since = 0, track.id, t
        self.others_at_loss, self.streaks = {track.id}, {}
        record = {"time": float(t), "track": track.id, "colour_distance": distance}
        self.swaps.append(record)
        events.append({"type": "player_swap_detected", **record})
        return False

    def attach(self, track, t, events, method, **details):
        """Follow ``track`` from now on; every re-acquisition is logged."""
        record = {"time": float(t), "gap_s": float(t - self.lost_since), "old_track": self.selected,
                  "new_track": track.id, "method": method, **details}
        self.reacquisitions.append(record)
        events.append({"type": "player_reacquired", **record})
        self.selected, self.selection_box, self.lost_since, self.streaks = track.id, track.box.copy(), None, {}
        self.rejected_track, self.mismatches = None, 0
        return track.id

    def colour_match(self, gap, frame):
        """(track, details) of the closest new person whose torso colour, size and position have matched
        the lost player for ``COLOUR_FRAMES`` frames in a row, or None."""
        last, allowed = centre(self.selection_box), (REACQUIRE_HEIGHTS + REACQUIRE_SPEED * gap) * self.reference_height
        streaks, ready = {}, []
        for track_id in self.visible:
            if track_id in self.others_at_loss:
                continue
            track = self.tracker.tracks[track_id]
            signature = None if self.overlapped(track) else torso_signature(frame, track.keypoints[-1], track.box)
            if signature is None:
                continue
            distance = colour_distance(self.signature, signature)
            ratio = height(track.box) / self.reference_height
            moved = float(np.linalg.norm(centre(track.box) - last))
            if distance <= COLOUR_THRESHOLD and HEIGHT_RATIO[0] <= ratio <= HEIGHT_RATIO[1] and moved <= allowed:
                streaks[track_id] = self.streaks.get(track_id, 0) + 1
                if streaks[track_id] >= COLOUR_FRAMES:
                    ready.append((distance, track, {"colour_distance": distance, "size_ratio": ratio,
                                                    "moved_heights": moved / self.reference_height}))
        self.streaks = streaks
        if not ready:
            return None
        _, track, details = min(ready, key=lambda item: item[0])
        return track, details

    def follow_selection(self, t, events, frame=None):
        if self.selected in self.visible and self.selected != self.rejected_track:
            track = self.tracker.tracks[self.selected]
            self.selection_box, self.lost_since = track.box.copy(), None
            if self.check_torso(track, frame, t, events):
                return self.selected
        if self.lost:
            return None
        if self.lost_since is None:                    # people seen before the player vanished are others
            self.lost_since = t
            self.others_at_loss = {i for i in self.visible if self.tracker.tracks[i].times[0] < t}
            self.streaks, self.mismatches = {}, 0
        gap = t - self.lost_since
        if self.signature is not None and frame is not None:
            found = self.colour_match(gap, frame) if gap <= REACQUIRE_S else None
            if found:
                return self.attach(found[0], t, events, "colour", **found[1])
            limit = REACQUIRE_S
        else:                                          # no colour available: nearest new person, briefly
            last = centre(self.selection_box)
            near = [self.tracker.tracks[i] for i in self.visible if i not in self.others_at_loss
                    and np.linalg.norm(centre(self.tracker.tracks[i].box) - last) <= REACQUIRE_HEIGHTS * height(self.selection_box)]
            if near and gap <= FALLBACK_REACQUIRE_S:
                return self.attach(min(near, key=lambda tr: np.linalg.norm(centre(tr.box) - last)), t, events, "position")
            limit = FALLBACK_REACQUIRE_S
        if gap > limit:
            self.lost = True
            events.append({"type": "player_lost", "message": LOST_MESSAGE})
        return None

    def automatic_shooter(self):
        """Largest, most central person; the current shooter is kept unless another is clearly better."""
        if not self.visible:
            return None
        width, high = self.frame_size or (1.0, 1.0)
        half_diagonal = np.hypot(width, high) / 2

        def merit(track_id):
            box = self.tracker.tracks[track_id].box
            area = (box[2] - box[0]) * (box[3] - box[1])
            offset = np.linalg.norm(centre(box) - [width / 2, high / 2]) / half_diagonal if self.frame_size else 0.0
            return area * (1 - 0.5 * offset)

        best = max(self.visible, key=merit)
        if self.shooter in self.visible and merit(self.shooter) >= 0.8 * merit(best):
            return self.shooter
        return best

    # ------------------------------------------------ frames

    def process(self, frame, timestamp=None):
        """Detect people in a frame and update the engine; returns a ``Result``."""
        self.frame_size = (frame.shape[1], frame.shape[0])
        boxes, keypoints = self.detector(frame)
        display = self.display_detector(frame) if self.display_detector is not None else None
        return self.update(time.perf_counter() if timestamp is None else timestamp, boxes, keypoints, frame, display)

    def update(self, t, boxes, keypoints, frame=None, display=None):
        """One frame of detections (boxes [N, 4], keypoints [N, 17, 3] in pixels) at stream time t; ``frame``
        (BGR image) is only needed for torso colours. ``display``: the display model's (boxes, keypoints) of the same frame, which
        only the overlay reads."""
        wall = time.perf_counter()
        self.display = display
        self.now = t
        self.wall_times.append(wall)
        self.stream_wall.append((t, wall))
        while self.stream_wall and self.stream_wall[0][0] < t - BUFFER_S:
            self.stream_wall.popleft()
        events = []
        self.visible = self.tracker.update(t, np.asarray(boxes, float).reshape(-1, 4),
                                           np.asarray(keypoints, float).reshape(-1, 17, 3))
        self.shooter = self.follow_selection(t, events, frame) if self.selected is not None else self.automatic_shooter()
        if self.shooter is not None:
            track = self.tracker.tracks[self.shooter]
            times, track_boxes, track_keypoints = track.arrays()
            side = self.shooting_side()
            found = self.releases.check(times, track_boxes, track_keypoints, t, side)
            if found:
                self.last_release_time = found["time"]
                events.append({"type": "release", "time": found["time"], "side": found["side"],
                               "track": self.shooter, "elbow": found["elbow"]})
                events += self.on_release(found, times, track_boxes, track_keypoints, wall)
        return Result(self.overlay(), events)

    def shooting_side(self):
        """The enrolling or active profile's shooting hand, or None (then the higher-rising wrist decides)."""
        if self.enrolment:
            return self.enrolment["hand"]
        return self.profile.hand if self.profile else None

    def shot_spot(self, found, times, boxes, keypoints):
        """Where the release happened in the frame, or None when the frame size is unknown."""
        if self.frame_size is None:
            return None
        index = int(np.argmin(np.abs(times - found["time"])))
        return live.shot_spot(keypoints[index], boxes[index], self.frame_size)

    def on_release(self, found, times, boxes, keypoints, wall):
        """Enrol, identify and score, or report the shot as unscored."""
        if self.display_only:
            return [{"type": "shot_unscored", "reason": DISPLAY_ONLY_NOTE}]
        spot = self.shot_spot(found, times, boxes, keypoints)
        if self.enrolment:
            return self.enrol(*live.shot_window(times, keypoints, found["time"], self.enrolment["hand"]), found, spot)
        hand = self.profile.hand if self.profile else found["side"]
        window, reason = live.shot_window(times, keypoints, found["time"], hand)
        if window is None:
            return [{"type": "shot_skipped", "reason": reason}]
        if self.scorer is None:
            events = [{"type": "shot_unscored", "reason": "no active profile (press E to enrol, P to choose)"}]
        else:
            events = [self.scored(self.profile, self.scorer, window, found, wall, spot)]
        return events + self.suggest(found, times, keypoints)

    def scored(self, profile, scorer, window, found, wall, spot=None):
        tic = time.perf_counter()
        card = scorer.score(window)
        compute = time.perf_counter() - tic
        if spot is not None and profile.spots:
            card["spot_distance"] = live.spot_distance(spot, profile.spots)     # logged; not a reliability flag
        release_wall = next((w for s, w in self.stream_wall if s >= found["time"]), wall)
        card.update({"player": profile.name, "hand": profile.hand, "release_time": found["time"],
                     "track": self.shooter, "compute_ms": 1000 * compute, "stream_delay_s": self.now - found["time"],
                     "latency_s": time.perf_counter() - release_wall})
        self.card, self.highlight_until = card, self.now + HIGHLIGHT_S
        return {"type": "shot_scored", **{k: v for k, v in card.items() if k != "map"}}

    # ------------------------------------------------ overlay

    @property
    def fps(self):
        if len(self.wall_times) < 2:
            return 0.0
        return (len(self.wall_times) - 1) / max(self.wall_times[-1] - self.wall_times[0], 1e-6)

    def phase(self):
        if self.shooter is None:
            return "no player"
        if self.now - self.last_release_time <= WINDOW_AFTER_S:
            return "release / follow-through"
        if self.card is not None and self.now < self.highlight_until:
            return "scored"
        track = self.tracker.tracks[self.shooter]
        side = self.shooting_side() or "right"
        index = kinematics.SIDES.index(side)
        rise = extract.wrist_rise(np.array([track.keypoints[-1]]), np.array([track.box]))[0, index]
        return "set" if np.isfinite(rise) and rise > 0 else "ready"

    def drawn_pose(self, box):
        """(keypoints to draw, their model) for a tracked box: the display model's person that overlaps it best, else the tracked joints."""
        boxes, keypoints = (np.asarray(part, float) for part in self.display)
        if len(boxes):
            overlap = extract.box_iou([box], boxes.reshape(-1, 4))[0]
            best = int(np.argmax(overlap))
            if overlap[best] >= DISPLAY_IOU:
                return keypoints.reshape(-1, 17, 3)[best], self.display_model
        return None, None

    def overlay(self):
        tracks = []
        for track_id in self.visible:
            track = self.tracker.tracks[track_id]
            role = "selected" if track_id == self.selected else ("shooter" if track_id == self.shooter else "other")
            tracks.append({"id": track_id, "box": track.box, "keypoints": track.keypoints[-1], "role": role})
            if self.display_model is not None:
                drawn, source = self.drawn_pose(track.box) if self.display is not None else (None, None)
                tracks[-1].update({"keypoints": track.keypoints[-1] if drawn is None else drawn, "pose_source": source or "accurate"})
        highlight = None
        if self.card is not None and self.now < self.highlight_until and self.shooter is not None:
            highlight = {"track": self.shooter, "joint": self.mirrored_joint(self.card["top"]["joint"])}
        searching = self.selected is not None and self.lost_since is not None and not self.lost
        message = LOST_MESSAGE if self.lost else ("Looking for the player..." if searching else None)
        if self.enrolment:
            player = f"enrolling {self.enrolment['name']} ({len(self.enrolment['accepted'])}/{self.enrolment['target']})"
        else:
            player = self.profile.name if self.profile else None
        return {"tracks": tracks, "shooter": self.shooter, "phase": self.phase(), "fps": self.fps, "display_model": self.display_model,
                "player": player, "message": message, "suggestion": self.suggestion,
                "selection": ("lost" if self.lost else "searching" if searching
                              else "selected" if self.selected is not None else "auto"),
                "card": self.card, "highlight": highlight, "review": self.review()}

    def mirrored_joint(self, joint):
        """The image joint for a joint index of the (mirrored) normalised window: left-handed players were
        mirrored, so their left and right joints swap back."""
        hand = (self.card or {}).get("hand") or (self.profile.hand if self.profile else "right")
        if hand == "right" or joint < 1:
            return joint
        return joint + 1 if joint % 2 == 1 else joint - 1
