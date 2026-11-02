"""Explicit COCO demo adapter; the team's detector and scorers remain unchanged."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import csv
import hashlib
import json
import uuid

import cv2
import numpy as np

from . import pipeline
from .core import Detection, YOLODetector, BallTracker, HoopTracker
from .retry import BallRetry
from . import shot_chart as chart


class BasicDetector(YOLODetector):
    """Reuse YOLO inference, with COCO aliases confined to the opt-in demo mode."""
    def __init__(self, model_path, confidence=.25, image_size=640, device="cpu"):
        super().__init__(model_path, confidence, image_size, device, required=("player", "sports ball"))
        if getattr(self.model, "task", "detect") != "detect":
            raise ValueError("Basic Demo requires an object-detection checkpoint.")
        self.original_names = dict(self.model.names)
        self.names = {k: "ball" if v == "sports ball" else v for k, v in self.names.items()}
        self.options["classes"] = [k for k, v in self.names.items() if v in {"ball", "player"}]

    def predict(self, frame):
        return [d for d in super().predict(frame) if d.label in {"ball", "player"}]

    def predict_crop(self, image, box, *, confidence, image_size):
        left,top,right,bottom = box
        options = {**self.options, "conf": max(self.options["conf"],confidence), "imgsz": image_size}
        result = self.model.predict(source=image[top:bottom,left:right], **options)[0]
        if result.boxes is None:
            return []
        # Ultralytics xyxy is already in the input crop's native pixel space.
        # Undo the crop translation only; applying the network resize again is wrong.
        return [Detection(self.names[int(cls)],float(conf),
                          (float(b[0])+left,float(b[1])+top,float(b[2])+left,float(b[3])+top))
                for b,conf,cls in zip(result.boxes.xyxy.cpu().tolist(),result.boxes.conf.cpu().tolist(),
                                      result.boxes.cls.cpu().tolist())
                if self.names[int(cls)] in {"ball","player"}]


def _box_iou(a, b):
    a,b = np.asarray(a),np.asarray(b)
    intersection = np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    return float(intersection/((a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-intersection))


class BallCropRecovery:
    """Additional real YOLO observations; no new tracker or shot-scoring rules."""
    settings = dict(image_size=1280,confidence=.25,hoop_widths=6.,max_players=2,nms_iou=.45,
                    min_aspect=.55,max_aspect=1.8,min_side_hoop_widths=.05,max_side_hoop_widths=1.5,
                    player_overlap_iou=.35,rim_overlap_iou=.65)

    def __init__(self, detector):
        self.detector = detector
        self.log = []

    def regions(self, image, hoop, detections, last, frame, max_gap):
        height,width = image.shape[:2]
        x1,y1,x2,_ = hoop
        rim_width = x2-x1
        requests = [("hoop",(x1+x2)/2,y1,self.settings["hoop_widths"]*rim_width)]
        if last is not None and frame-last.frame <= max_gap+1:
            requests.append(("recent_ball",last.x,last.y,4*rim_width))
        players = [d for d in detections if d.label == "player" and d.confidence >= .25
                   and d.xyxy[3]-d.xyxy[1] >= rim_width*.75]
        target = (last.x,last.y) if last is not None and frame-last.frame <= max_gap+1 else ((x1+x2)/2,y1)
        players.sort(key=lambda d: np.linalg.norm(np.array(d.center)-target))
        for i,player in enumerate(players[:self.settings["max_players"]]):
            px1,py1,px2,py2 = player.xyxy
            ph = py2-py1
            requests.append((f"player_{i}",(px1+px2)/2,py1+.25*ph,max(2*rim_width,1.4*ph)))
        regions = []
        for source,cx,cy,side in requests:
            box = [max(0,int(np.floor(cx-side/2))),max(0,int(np.floor(cy-side/2))),
                   min(width,int(np.ceil(cx+side/2))),min(height,int(np.ceil(cy+side/2)))]
            if min(box[2]-box[0],box[3]-box[1]) < 16:
                continue
            if any(_box_iou(box,r["box"]) > .85 for r in regions):
                continue
            regions.append(dict(source=source,box=box))
        return regions

    def _rejection(self, detection, region, hoop, players, image_shape):
        s = self.settings
        x1,y1,x2,y2 = detection.xyxy
        width,height = x2-x1,y2-y1
        rim_width = hoop[2]-hoop[0]
        if detection.confidence < s["confidence"]:
            return "low_crop_confidence"
        if min(x1,y1) < 0 or x2 > image_shape[1] or y2 > image_shape[0]:
            return "outside_image"
        if not s["min_aspect"] <= width/height <= s["max_aspect"]:
            return "noncompact_box"
        if min(width,height) < max(3,s["min_side_hoop_widths"]*rim_width):
            return "too_small"
        if max(width,height) > s["max_side_hoop_widths"]*rim_width:
            return "too_large_relative_to_hoop"
        left,top,right,bottom = region["box"]
        if min(x1-left,y1-top,right-x2,bottom-y2) < 2:
            return "crop_boundary_truncation"
        if _box_iou(detection.xyxy,hoop) > s["rim_overlap_iou"]:
            return "rim_sized_box"
        if any(_box_iou(detection.xyxy,p.xyxy) > s["player_overlap_iou"] for p in players):
            return "player_sized_box"
        return ""

    def apply(self, frame, image, detections, hoop, tracker):
        base_balls = [d for d in detections if d.label == "ball"]
        usable = deepcopy(tracker).update(frame,detections)
        if usable and max(d.confidence for d in base_balls) >= self.settings["confidence"]:
            self.log.append(dict(frame=frame,regions=[],candidates=[],added=[],reason="usable_full_frame_ball"))
            return list(detections)
        regions = self.regions(image,hoop,detections,tracker.last,frame,tracker.max_gap)
        players = [d for d in detections if d.label == "player"]
        candidates = []
        for region in regions:
            predictions = self.detector.predict_crop(image,region["box"],confidence=self.settings["confidence"],
                                                       image_size=self.settings["image_size"])
            crop_players = [d for d in predictions if d.label == "player"]
            for detection in predictions:
                if detection.label != "ball":
                    continue
                reason = self._rejection(detection,region,hoop,players+crop_players,image.shape)
                candidates.append(dict(detection=detection,source=region["source"],rejection=reason))
        # Keep existing full-frame observations; suppress duplicates only among
        # additional candidates and against the base detections.
        merged = list(base_balls)
        added = []
        for item in sorted(candidates,key=lambda r:r["detection"].confidence,reverse=True):
            if item["rejection"]:
                continue
            d = item["detection"]
            if any(_box_iou(d.xyxy,b.xyxy) >= self.settings["nms_iou"] for b in merged):
                item["rejection"] = "duplicate"
                continue
            merged.append(d)
            added.append(d)
        self.log.append(dict(frame=frame,regions=regions,reason="crop_recovery",
            candidates=[dict(source=c["source"],confidence=c["detection"].confidence,
                             xyxy=list(c["detection"].xyxy),rejection=c["rejection"]) for c in candidates],
            added=[dict(confidence=d.confidence,xyxy=list(d.xyxy)) for d in added]))
        return list(detections)+added


def ball_continuity(frames, count):
    """Describe actual observations only, with no interpolated points counted."""
    present = set(frames)
    longest_present = longest_missing = current_present = current_missing = 0
    missing_runs = []
    for f in range(count):
        if f in present:
            current_present += 1
            longest_present = max(longest_present,current_present)
            if current_missing:
                missing_runs.append([f-current_missing,f-1])
            current_missing = 0
        else:
            current_missing += 1
            longest_missing = max(longest_missing,current_missing)
            current_present = 0
    if current_missing:
        missing_runs.append([count-current_missing,count-1])
    return dict(observed_frames=len(present),total_frames=count,longest_observed_run=longest_present,
                longest_missing_run=longest_missing,missing_ranges=missing_runs)


def make_hoop_reference(video, box, reference_frame=0, *, start_frame=0, end_frame=None,
                        mode="tracked", tracking_box=None):
    end_frame = video.frames - 1 if end_frame is None else end_frame
    if (mode not in {"fixed", "tracked"}
            or not all(isinstance(v, int) and not isinstance(v, bool)
                       for v in (reference_frame, start_frame, end_frame))
            or not 0 <= start_frame <= reference_frame <= end_frame < video.frames):
        raise ValueError("Choose fixed/tracked and an integer reference inside its inclusive segment.")
    box = tuple(map(float, box))
    Detection("hoop", 1., box)
    if min(box) < 0 or box[2] > video.width or box[3] > video.height:
        raise ValueError("Hoop box must be inside the original-resolution video frame.")
    reference = dict(reference_id=uuid.uuid4().hex, video_sha256=video.sha256,
                image_size=[video.width, video.height], fps=video.fps, video_frames=video.frames,
                reference_frame=reference_frame, start_frame=start_frame, end_frame=end_frame,
                box=list(box), mode=mode, confirmed=False, fixed_confirmed=False,
                source="manual_rim_box", coordinates="original_resolution_pixels")
    if mode == "tracked":
        reference["tracking_box"] = _template_box(video, {**reference, "tracking_box": tracking_box})
    return reference


def _template_box(video, reference):
    box = reference.get("tracking_box")
    if box is None:
        x1,y1,x2,_ = reference["box"]
        width = x2-x1
        box = [max(0,x1-width*.9), max(0,y1-width*1.8),
               min(video.width,x1+width*.35), min(video.height,y1-width*.3)]
    box = list(map(float,box))
    try:
        Detection("hoop",1.,tuple(box))
    except ValueError as exc:
        raise ValueError("Choose a visible textured backboard tracking box in original pixels.") from exc
    if min(box) < 0 or box[2] > video.width or box[3] > video.height:
        raise ValueError("Backboard tracking box must lie within the video frame.")
    return box


def validate_reference(reference, video, require_confirmed=True):
    if (reference.get("video_sha256") != video.sha256
            or reference.get("image_size") != [video.width, video.height]
            or reference.get("video_frames") != video.frames
            or abs(reference.get("fps", 0)-video.fps) > 1e-6):
        raise ValueError("Hoop reference belongs to a different video or resolution.")
    make_hoop_reference(video, reference["box"], reference["reference_frame"],
                        start_frame=reference["start_frame"], end_frame=reference["end_frame"],
                        mode=reference["mode"], tracking_box=reference.get("tracking_box"))
    if require_confirmed and (reference.get("confirmed") is not True
            or (reference["mode"] == "fixed" and reference.get("fixed_confirmed") is not True)):
        raise ValueError("Visually confirm the rim box and, for fixed mode, the stationary segment.")


def save_hoop_reference(root, video, reference, *, confirmed=False, fixed_confirmed=False):
    validate_reference(reference, video, require_confirmed=False)
    if not confirmed or (reference["mode"] == "fixed" and not fixed_confirmed):
        raise ValueError("Explicit hoop confirmation and fixed-camera confirmation (if used) are required.")
    saved = {**reference, "confirmed": True, "fixed_confirmed": bool(fixed_confirmed)}
    folder = chart.unique_directory(Path(root)/"outputs/integration/hoops"/video.sha256[:16], "hoop")
    path = folder/"hoop.json"
    saved["path"] = str(path.resolve())
    chart.json_write(path, saved)
    image = chart.read_frame(video, reference["reference_frame"])
    x1, y1, x2, y2 = map(round, reference["box"])
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 255), 3)
    if not cv2.imwrite(str(folder/"reference.png"), image):
        raise OSError("Could not save hoop reference preview.")
    return saved


def load_hoop_reference(path, video):
    reference = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_reference(reference, video)
    return reference


def discover_hoops(root, video):
    result = []
    for path in (Path(root)/"outputs/integration/hoops"/video.sha256[:16]).glob("*/hoop.json"):
        try:
            ref = load_hoop_reference(path, video)
            result.append((f"Frame {ref['reference_frame']} [{ref['start_frame']}, {ref['end_frame']}] {ref['mode']}", str(path)))
        except (ValueError, KeyError, TypeError, OSError):
            continue
    return result


def select_hoop_references(root, video, count, paths=None):
    """Select saved anchors for a prefix without extending their reviewed bounds.

    Prefer tracked references and wider coverage when anchors share a frame.
    This keeps an older short fixed reference from shadowing a newer tracked one.
    Actual template validation still runs before any new inference.
    """
    if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= video.frames:
        raise ValueError("Scoring frame count must be inside the selected video.")
    if paths is None:
        paths = [path for _, path in discover_hoops(root, video)]
    references = [load_hoop_reference(chart.project_path(root, p), video) for p in paths]
    references = [r for r in references if r["start_frame"] < count]
    references.sort(key=lambda r: (r["mode"] != "tracked",
                                    -(r["end_frame"]-r["start_frame"]), r["reference_id"]))
    selected = {}
    for frame in range(count):
        eligible = [r for r in references if r["start_frame"] <= frame <= r["end_frame"]]
        if not eligible:
            raise ValueError(f"No confirmed hoop reference covers frame {frame} of 0-{count-1}. "
                             "Add a reviewed tracked reference or a verified fixed-camera segment; "
                             "saved bounds are never extended automatically.")
        ref = min(eligible, key=lambda r: abs(r["reference_frame"]-frame))
        selected[ref["reference_id"]] = ref
    return [r for r in references if r["reference_id"] in selected]


def select_hoop(video, reference_frame, *, title="drag tight RIM box"):
    """Desktop drag rectangle; notebook text coordinates remain available headlessly."""
    frame = chart.read_frame(video, reference_frame)
    scale = min(1400/video.width, 850/video.height, 1.)
    size = (round(video.width*scale), round(video.height*scale))
    window = f"CourtVision: {title}; Enter accept; Esc cancel"
    try:
        x, y, w, h = cv2.selectROI(window, cv2.resize(frame, size), showCrosshair=True, fromCenter=False)
        if w <= 0 or h <= 0:
            raise ValueError("Hoop selection cancelled.")
        return [x*video.width/size[0], y*video.height/size[1],
                (x+w)*video.width/size[0], (y+h)*video.height/size[1]]
    except cv2.error as exc:
        raise RuntimeError("Desktop picker unavailable. Enter [x1,y1,x2,y2] original pixels instead.") from exc
    finally:
        try:
            cv2.destroyWindow(window)
        except cv2.error:
            pass


def hoop_figure(video, reference):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    image = chart.read_frame(video, reference["reference_frame"])
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    x1, y1, x2, y2 = reference["box"]
    ax.add_patch(Rectangle((x1,y1), x2-x1, y2-y1, fill=False, edgecolor="yellow", linewidth=2))
    if reference["mode"] == "tracked":
        a,b,c,d = _template_box(video,reference)
        ax.add_patch(Rectangle((a,b),c-a,d-b,fill=False,edgecolor="cyan",linewidth=2))
    ax.set_title(f"Frame {reference['reference_frame']} | {reference['mode']} | yellow: rim; cyan: rigid backboard texture")
    fig.tight_layout()
    return fig


def track_hoops(video, references, count, progress=print):
    """Match a local rim/backboard template directly to its anchor; never use floor H.

    This deliberately supports modest camera translation only. Low texture, an
    ambiguous match, occlusion or substantial zoom needs another reviewed anchor.
    Matching always uses the original template, avoiding cumulative template drift.
    """
    if not references:
        raise ValueError("Basic Demo needs at least one confirmed hoop reference.")
    groups = {}
    records = {}
    for ref in references:
        validate_reference(ref, video)
    for frame in range(count):
        eligible = [r for r in references if r["start_frame"] <= frame <= r["end_frame"]]
        if not eligible:
            records[frame] = dict(valid=False, reason="no_confirmed_hoop_segment")
            continue
        ref = min(eligible, key=lambda r: abs(r["reference_frame"]-frame))
        groups.setdefault(ref["reference_id"], (ref, []))[1].append(frame)
    scale = min(1280/video.width, 1.)
    size = (round(video.width*scale), round(video.height*scale))
    ratios = np.array([size[0]/video.width, size[1]/video.height]*2)
    cap = cv2.VideoCapture(str(video.path))

    def gray_at(frame):
        if round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != frame:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = cap.read()
        if not ok or image.shape[:2] != (video.height, video.width):
            raise ValueError(f"Cannot decode hoop tracking frame {frame}.")
        return cv2.cvtColor(cv2.resize(image, size), cv2.COLOR_BGR2GRAY)

    try:
        for ref, requested in groups.values():
            base = dict(reference_id=ref["reference_id"], reference_frame=ref["reference_frame"])
            if ref["mode"] == "fixed":
                for f in requested:
                    records[f] = dict(base, valid=True, box=ref["box"], source="manual_fixed_confirmed")
                continue
            anchor = gray_at(ref["reference_frame"])
            box = np.array(ref["box"])*ratios
            rim_width = box[2]-box[0]
            # Use rigid backboard texture above the rim; the ball and moving net
            # must not become the template that determines hoop motion.
            patch = np.array(_template_box(video,ref))*ratios
            x1, y1 = np.floor(patch[:2]).astype(int)
            x2, y2 = np.ceil(patch[2:]).astype(int)
            template = anchor[y1:y2, x1:x2]
            if min(template.shape) < 8 or template.std() < 8:
                for f in requested:
                    records[f] = dict(base, valid=False, reason="hoop_template_has_insufficient_texture")
                continue
            if ref["reference_frame"] in requested:
                records[ref["reference_frame"]] = dict(base, valid=True, box=ref["box"], source="manual_reference")
            for direction in (-1, 1):
                needed = [f for f in requested if (f-ref["reference_frame"])*direction > 0]
                if not needed:
                    continue
                last = min(needed) if direction < 0 else max(needed)
                offset = np.zeros(2)
                for f in range(ref["reference_frame"]+direction, last+direction, direction):
                    current = gray_at(f)
                    search_radius = max(12, round(rim_width*.8))
                    lo = np.maximum(0, np.floor(np.array([x1,y1])+offset-search_radius)).astype(int)
                    hi = np.minimum(size, np.ceil(np.array([x2,y2])+offset+search_radius)).astype(int)
                    search = current[lo[1]:hi[1], lo[0]:hi[0]]
                    reason = ""
                    score, margin = 0., 0.
                    if search.shape[0] < template.shape[0] or search.shape[1] < template.shape[1]:
                        reason = "hoop_left_frame"
                    else:
                        response = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
                        _, score, _, peak = cv2.minMaxLoc(response)
                        alternatives = response.copy()
                        px, py = peak
                        alternatives[max(0,py-6):py+7, max(0,px-6):px+7] = -1
                        margin = float(score-alternatives.max())
                        candidate = lo+np.array(peak)-[x1,y1]
                        if not np.isfinite(score) or score < .82 or margin < .035:
                            reason = "hoop_template_match_failed_or_ambiguous"
                        elif np.max(np.abs(candidate-offset)) >= search_radius-2:
                            reason = "hoop_motion_exceeds_search_window"
                        else:
                            offset = candidate
                    moved = (box+np.tile(offset,2))/ratios
                    if min(moved) < 0 or moved[2] > video.width or moved[3] > video.height:
                        reason = "hoop_left_frame"
                    if reason:
                        for pending in needed:
                            if (pending-f)*direction >= 0:
                                records[pending] = dict(base, valid=False, reason=reason, failed_at_frame=f,
                                                        template_score=float(score), uniqueness_margin=margin)
                        progress(f"Hoop tracking stopped at Frame {f}: {reason}; add a confirmed reference segment.")
                        break
                    if f in needed:
                        records[f] = dict(base, valid=True, box=moved.tolist(), source="anchor_template_tracked",
                                          template_score=float(score), uniqueness_margin=margin)
                    if f % 60 == 0 or f == last:
                        progress(f"Hoop anchor {ref['reference_frame']} -> {f}; template score {score:.3f}")
    finally:
        cap.release()
    for f in range(1,count):
        a,b = records.get(f-1,{}),records.get(f,{})
        if a.get("valid") and b.get("valid"):
            before,after = np.array(a["box"]),np.array(b["box"])
            size_before,size_after = before[2:]-before[:2],after[2:]-after[:2]
            displacement = np.linalg.norm((after[:2]+after[2:]-before[:2]-before[2:])/2)
            if displacement > size_before[0]*.5 or np.any(np.abs(size_after/size_before-1) > .2):
                records[f] = dict(b,valid=False,reason="discontinuous_hoop_geometry_review_references_or_use_separate_clip")
    return records


def _identity(video, model, config, device, count, references, ball_crops):
    value = dict(detector_mode="basic_demo", video_sha256=video.sha256, model_sha256=pipeline.sha256(model),
                 config=config, device=str(device), processed_frames=count,
                 references=references, pipeline_revision=chart.pipeline_revision(),
                 adapter_sha256=pipeline.sha256(__file__),
                 ball_crop_recovery={"enabled":ball_crops, **BallCropRecovery.settings})
    value["signature"] = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
    return value


def _load(directory, video, model_hash, config, count, identity):
    result = chart.load_analysis(directory, video, model_hash, config, count, detector_mode="basic_demo")
    saved = result.metadata.get("basic_demo", {})
    if saved.get("identity") != identity:
        raise ValueError("Basic cache hoop references, scope, device or adapter version differ.")
    manifest = json.loads((result.directory/"basic_integrity.json").read_text(encoding="utf-8"))
    expected = {"shots.json", "observations.json", "metadata.json", "hoop_tracks.json", "basic_diagnostics.json",
                "retry_detections.json", "ball_crop_detections.json", f"{video.path.stem}_detections.csv", f"{video.path.stem}_summary.json"}
    if set(manifest) != expected or any(pipeline.sha256(result.directory/name) != digest for name,digest in manifest.items()):
        raise ValueError("Basic Demo output artifacts changed after analysis.")
    return result


def run_basic_analysis(root, video, model_path, config_path, *, hoop_references, max_frames=300,
                       device="cpu", cache_directory=None, reuse=True, progress=print, ball_crops=True,
                       run_if_missing=True):
    root = Path(root)
    model, config_path = chart.project_path(root, model_path), chart.project_path(root, config_path)
    config = chart.load_config(config_path)
    if not isinstance(ball_crops,bool):
        raise ValueError("ball_crops must be True or False.")
    if max_frames is not None and (not isinstance(max_frames, int) or isinstance(max_frames, bool) or max_frames < 1):
        raise ValueError("max_frames must be a positive integer or None.")
    if config.get("retry", {}).get("enabled") and config["retry"].get("mode", "legacy") != "legacy":
        raise ValueError("Basic Demo supports the existing baseline and legacy rebound-review configs, not hoop-crop retry.")
    if pipeline.sha256(video.path) != video.sha256:
        raise ValueError("Video changed after selection; select it again.")
    for reference in hoop_references:
        validate_reference(reference, video)
    if not hoop_references:
        raise ValueError("Select and confirm a hoop reference before Basic Demo inference.")
    count = min(video.frames, max_frames) if max_frames is not None else video.frames
    detector = BasicDetector(model, config["inference"]["confidence"], config["inference"]["image_size"], device)
    identity = _identity(video, model, config, device, count, hoop_references, ball_crops)
    model_hash = identity["model_sha256"]
    if cache_directory:
        return _load(chart.project_path(root, cache_directory), video, model_hash, config, count, identity)
    if reuse:
        for path in sorted((root/"outputs/integration/basic_runs").glob("*/pipeline/metadata.json")):
            try:
                result = _load(path.parent, video, model_hash, config, count, identity)
                progress(f"Reusing verified Basic Demo predictions: {result.directory}")
                return result
            except (ValueError, KeyError, TypeError, OSError):
                continue
    if not run_if_missing:
        raise ValueError(f"No verified complete scoring cache for frames 0-{count-1}. "
                         "Set RUN_TEAM_ANALYSIS=True to analyze the selected range.")
    folder = chart.unique_directory(root/"outputs/integration/basic_runs", video.path.stem)
    tracks = track_hoops(video, hoop_references, count, progress)
    chart.json_write(folder/"hoop_tracks.json", {str(k): v for k,v in tracks.items()})
    invalid = [f for f in range(count) if not tracks.get(f, {}).get("valid")]
    if invalid:
        raise ValueError(f"No reliable hoop at Frame {invalid[0]} ({len(invalid)} frames invalid). "
                         f"Add/review a reference segment, then rerun. No scoring was run. Diagnostics: {folder}")
    cache = folder/f"{video.path.stem}_detections.csv"
    tracker, hoop_tracker = BallTracker(**config["tracker"]), HoopTracker(**config["hoop"])
    crop_recovery = BallCropRecovery(detector) if ball_crops else None
    retry = None
    if config.get("retry", {}).get("enabled"):
        retry = BallRetry(model, video.path.stem, config["inference"]["confidence"],
                          config["retry"].get("image_size", 1280), device)
        retry.detector = BasicDetector(model, config["inference"]["confidence"], retry.image_size, device)
    cap = cv2.VideoCapture(str(video.path))
    counts, ball_frames, player_frames = Counter(), [], []
    merged_counts, merged_ball_frames, crop_added_frames = Counter(), [], []
    try:
        with cache.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["frame","label","confidence","x1","y1","x2","y2"])
            writer.writeheader()
            for f in range(count):
                ok, image = cap.read()
                if not ok or image.shape[:2] != (video.height, video.width):
                    raise ValueError(f"Video decoding failed at Frame {f}; partial cache will not be scored.")
                detections = list(detector.predict(image))
                if any(d.label == "ball" for d in detections):
                    ball_frames.append(f)
                if any(d.label == "player" for d in detections):
                    player_frames.append(f)
                counts.update(d.label for d in detections)
                if crop_recovery:
                    detections = crop_recovery.apply(f,image,detections,tracks[f]["box"],tracker)
                    if crop_recovery.log[-1]["added"]:
                        crop_added_frames.append(f)
                if any(d.label == "ball" for d in detections):
                    merged_ball_frames.append(f)
                merged_counts.update(d.label for d in detections)
                # Confidence 1 is a manual geometric anchor weight, not a learned hoop probability.
                detections.append(Detection("hoop", 1., tuple(tracks[f]["box"])))
                for d in detections:
                    writer.writerow(dict(frame=f,label=d.label,confidence=d.confidence,
                                         **dict(zip(("x1","y1","x2","y2"),d.xyxy))))
                hoop = hoop_tracker.update(f, detections)
                if retry:
                    detections = retry.apply(f, detections, hoop, tracker.last, tracker.max_gap, image, cap)
                tracker.update(f, detections)
                if (f+1) % 30 == 0 or f == count-1:
                    progress(f"Basic YOLO: {f+1}/{count} frames; full-frame ball {len(ball_frames)}, "
                             f"merged ball {len(merged_ball_frames)}, person {len(player_frames)}")
    finally:
        cap.release()
    # The original replay API checks container frame count, even for a prefix run.
    # Both total frames and exact processed scope are explicit; replay is capped at count.
    inference = {**config["inference"], "device": str(device)}
    summary = dict(video=str(video.path.resolve()), model=str(model.resolve()), fps=video.fps,
                   frames=video.frames, processed_frames=count, processed_frame_range=[0,count-1],
                   complete_video=count == video.frames, image_size=[video.width,video.height],
                   inference=inference, hashes={"video":video.sha256,"model":model_hash},
                   detector_mode="basic_demo", basic_identity=identity)
    chart.json_write(cache.with_name(f"{video.path.stem}_summary.json"), summary)
    progress("Replaying converted observations through unchanged pipeline.analyze_video()...")
    output = folder/"pipeline"
    shots, observations, metadata = pipeline.analyze_video(
        video.path, model, deepcopy(config), output, session_id=f"basic_demo_{folder.name}",
        video_id=video.path.stem, camera_id="manual_hoop_segments", split="development", cache=cache,
        device=device, max_frames=count, retry_cache=retry.cache if retry else None, cached_only=True)
    metadata.update(detector_mode="basic_demo", basic_demo=dict(identity=identity,
        adapter_base_inference_frames=count, adapter_retry_inference_frames=len(retry.cache) if retry else 0,
        ball_crop_recovery=identity["ball_crop_recovery"],
        adapter_crop_inference_calls=sum(len(r["regions"]) for r in crop_recovery.log) if crop_recovery else 0,
        generic_class_names=detector.original_names, aliases={"person":"player", "sports ball":"ball"},
        hoop_source="manual_rim_box_with_confirmed_fixed_segment_or_anchor_template_tracking",
        hoop_confidence="1.0 denotes a manually supplied anchor, not a model prediction probability",
        limitations=["COCO sports ball is not basketball-specific; small/occluded balls may be missed.",
                     "Hoop template matching supports modest translation; zoom/cuts/occlusion require new references.",
                     "Original image-space ball tracking and scoring remain camera-motion sensitive."]))
    for name in ("metadata.json",f"{video.path.stem}_summary.json"):
        chart.json_write(output/name, metadata)
    for shot in shots:
        shot["detector_mode"] = "basic_demo"
    chart.json_write(output/"shots.json", shots)
    observed = [r["frame"] for r in observations if r["ball_x"] is not None and not r["interpolated"]]
    diagnostics = dict(detector_mode="basic_demo", processed_frames=count, base_detection_counts=dict(counts),
        base_ball_frames=ball_frames, base_player_frames=player_frames, tracked_observed_ball_frames=observed,
        merged_detection_counts=dict(merged_counts), merged_ball_frames=merged_ball_frames,
        crop_added_ball_frames=crop_added_frames,
        crop_inference_calls=metadata["basic_demo"]["adapter_crop_inference_calls"],
        crop_rejection_counts=dict(Counter(c["rejection"] for r in crop_recovery.log for c in r["candidates"]
                                          if c["rejection"])) if crop_recovery else {},
        ball_continuity={"full_frame":ball_continuity(ball_frames,count),
                         "merged":ball_continuity(merged_ball_frames,count),
                         "tracked_observed":ball_continuity(observed,count)},
        tracked_interpolated_frames=sum(r["interpolated"] for r in observations),
        retry_frames=len(retry.log) if retry else 0, shot_count=len(shots),
        outcome_counts=dict(Counter(s["outcome"] for s in shots)),
        event_reasons=dict(Counter(s["reason"] for s in shots)),
        zero_event_reason=("no_sports_ball_detections" if not merged_ball_frames and not observed else
                           "no_ball_track_observations" if not observed else
                           "observed_trajectory_did_not_satisfy_existing_attempt_and_rim_rules") if not shots else None)
    chart.json_write(output/"basic_diagnostics.json", diagnostics)
    chart.json_write(output/"ball_crop_detections.json", crop_recovery.log if crop_recovery else [])
    chart.json_write(output/"hoop_tracks.json", {str(k):v for k,v in tracks.items()})
    if not (output/"retry_detections.json").exists():
        chart.json_write(output/"retry_detections.json", [])
    chart.validate_outputs(shots, observations, metadata, video, model_hash, config, count)
    names = ("shots.json","observations.json","metadata.json","hoop_tracks.json","basic_diagnostics.json",
             "retry_detections.json","ball_crop_detections.json",f"{video.path.stem}_detections.csv",f"{video.path.stem}_summary.json")
    chart.json_write(output/"basic_integrity.json", {name:pipeline.sha256(output/name) for name in names})
    progress(f"Basic Demo finished: {len(shots)} events. Diagnostics: {output/'basic_diagnostics.json'}")
    if not shots:
        progress(f"Zero events: {diagnostics['zero_event_reason']}. An empty chart is not evidence of shot detection.")
    return chart.Analysis(shots, observations, metadata, output)
