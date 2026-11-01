"""Join the existing pipeline's predictions to reviewed court locations.

This adapter never trains a model, changes scoring rules, or reads human shot labels.
"""
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import csv
import json
import math
import uuid

import cv2
import numpy as np

from . import pipeline
from .core import Detection, YOLODetector, BallTracker, HoopTracker, ShotConfig
from .court_utils import (get_court_settings, draw_court_base, draw_paint_area,
                          draw_three_point_line, draw_basket_details, style_court,
                          image_to_court)

VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv"}
CSV_FIELDS = [
    "shot_id", "source_video", "video_sha256", "event_frame", "event_time_seconds",
    "estimated_release_frame", "release_quality", "raw_outcome", "predicted_outcome",
    "outcome_source", "outcome_confidence", "location_frame", "location_time_seconds",
    "shooter_id", "shooter_status", "association_score", "association_evidence_frames",
    "foot_x", "foot_y", "court_x", "court_y", "mapping_status", "exclusion_reason",
    "alignment_status", "alignment_inliers", "alignment_error_px", "calibration_id",
    "location_sensitivity_m",
]


def project_path(root, value):
    path = Path(str(value).strip().strip('"')).expanduser()
    return (path if path.is_absolute() else Path(root) / path).resolve()


def json_write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def unique_directory(parent, prefix):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = Path(parent) / f"{prefix}_{stamp}_{uuid.uuid4().hex[:10]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    fps: float
    frames: int
    width: int
    height: int
    sha256: str

    @property
    def duration(self):
        return self.frames / self.fps

    def record(self):
        return dict(path=str(self.path), fps=self.fps, frames=self.frames,
                    width=self.width, height=self.height, duration=self.duration,
                    sha256=self.sha256)


def inspect_video(path):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")
    if path.suffix.lower() not in VIDEO_SUFFIXES:
        raise ValueError("Select an MP4, MOV, AVI or MKV file.")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"OpenCV cannot open this video/codec: {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width, height = (int(cap.get(k)) for k in
                         (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        ok, frame = cap.read()
        if not ok or not math.isfinite(fps) or fps <= 0 or min(count, width, height) <= 0:
            raise ValueError("Video must have a decodable first frame and positive FPS/frame count.")
        if frame.shape[:2] != (height, width):
            raise ValueError("Decoded resolution differs from the container metadata.")
    finally:
        cap.release()
    # Streaming hashing reads bytes in bounded chunks, not decoded frames into RAM.
    return VideoInfo(path, fps, count, width, height, pipeline.sha256(path))


def read_frame(video, frame_index):
    index = int(frame_index)
    if index != frame_index or not 0 <= index < video.frames:
        raise ValueError(f"Frame must be an integer in [0, {video.frames - 1}].")
    cap = cv2.VideoCapture(str(video.path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"Cannot decode frame {index} from {video.path.name}.")
        if frame.shape[:2] != (video.height, video.width):
            raise ValueError("Resolution changed; this segment requires separate calibration.")
        return frame
    finally:
        cap.release()




def load_config(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Pipeline configuration not found: {path}")
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    required = {"inference", "tracker", "hoop", "shot", "attempt"}
    if not required.issubset(config):
        raise ValueError(f"Use a direct analyze_video configuration; missing {sorted(required-set(config))}. "
                         "Experiment manifests with tracking_filters are not interchangeable configs.")
    BallTracker(**config["tracker"])
    HoopTracker(**config["hoop"])
    ShotConfig(**config["shot"])
    pipeline.AttemptConfig(**config["attempt"])
    if config["tracker"]["max_gap"] != config["shot"]["max_gap"]:
        raise ValueError("Tracker and scorer max_gap must match in the existing config.")
    inference = config["inference"]
    if not 0 < inference["confidence"] <= 1 or inference["image_size"] <= 0:
        raise ValueError("Invalid configured inference confidence/image size.")
    if config.get("scoring", "baseline") not in {"baseline", "rebound_review"}:
        raise ValueError("This pipeline supports baseline or rebound_review scoring only.")
    if config.get("retry", {}).get("mode", "legacy") not in {"legacy", "hoop_crop"}:
        raise ValueError("Unsupported retry mode.")
    return config


def check_model(model_path, config, device="cpu"):
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Missing basketball detector checkpoint: {model_path}. "
                                "Supply the teammate's existing ball/hoop/player checkpoint.")
    detector = YOLODetector(model_path, config["inference"]["confidence"],
                            config["inference"]["image_size"], device,
                            required=("ball", "hoop", "player"))
    if getattr(detector.model, "task", "detect") != "detect":
        raise ValueError("The team pipeline requires an object-detection checkpoint.")
    return detector.names


def pipeline_revision():
    folder = Path(__file__).parent
    return {name: pipeline.sha256(folder / name) for name in
            ("pipeline.py", "core.py", "scoring.py", "retry.py", "hoop_recovery.py")}


def validate_outputs(shots, observations, metadata, video, model_hash, config, max_frames):
    """Validate actual analyze_video schemas and the exact frame-0 processing scope."""
    expected_frames = min(video.frames, max_frames) if max_frames is not None else video.frames
    if metadata.get("hashes") != {"video": video.sha256, "model": model_hash}:
        raise ValueError("Cached video/model SHA256 does not match the selected inputs.")
    if metadata.get("config") != config:
        raise ValueError("Cached pipeline configuration differs from the selected config.")
    if (metadata.get("image_size") != [video.width, video.height]
            or abs(float(metadata.get("fps", 0)) - video.fps) > 1e-6
            or metadata.get("frames") != expected_frames):
        raise ValueError("Cached resolution, FPS or frame scope differs (partial/full caches are separate).")
    if not isinstance(observations, list) or len(observations) != expected_frames:
        raise ValueError("Observations must cover every processed frame starting at Frame 0.")
    for index, row in enumerate(observations):
        required = {"frame", "time_seconds", "ball_x", "ball_y", "confidence", "interpolated", "hoop", "players"}
        if not required.issubset(row) or row["frame"] != index:
            raise ValueError(f"Malformed/missing observation at Frame {index}.")
        if abs(row["time_seconds"] - index / video.fps) > 1e-5:
            raise ValueError(f"Observation timestamp mismatch at Frame {index}.")
        if (row["ball_x"] is None) != (row["ball_y"] is None):
            raise ValueError("Ball x/y must both be present or both be null.")
        if row["ball_x"] is not None and not np.isfinite([row["ball_x"], row["ball_y"]]).all():
            raise ValueError("Nonfinite ball coordinates.")
        if not 0 <= row["confidence"] <= 1 or not isinstance(row["interpolated"], bool):
            raise ValueError("Invalid ball confidence/interpolation flag.")
        for player in row["players"]:
            Detection("player", player["confidence"], tuple(player["xyxy"]))
        if row["hoop"] is not None:
            Detection("hoop", 1., tuple(row["hoop"]))
    if not isinstance(shots, list):
        raise ValueError("shots.json must contain a list of predicted events.")
    ids = set()
    for shot in shots:
        required = {"shot_id", "start_frame", "end_frame", "outcome", "outcome_source"}
        if not required.issubset(shot):
            raise ValueError("Shot is missing pipeline event fields.")
        if shot["outcome_source"] != "geometric_prediction":
            raise ValueError("Expected analyze_video predictions, not human ground-truth labels.")
        if shot["shot_id"] in ids or not 0 <= shot["start_frame"] <= shot["end_frame"] < expected_frames:
            raise ValueError("Duplicate shot ID or out-of-range event frames.")
        ids.add(shot["shot_id"])


@dataclass
class Analysis:
    shots: list
    observations: list
    metadata: dict
    directory: Path
    reused: bool = False


def load_analysis(directory, video, model_hash, config, max_frames=None, *, detector_mode="custom"):
    directory = Path(directory)
    files = [directory / name for name in ("shots.json", "observations.json", "metadata.json")]
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing pipeline outputs: " + ", ".join(missing))
    shots, observations, metadata = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    if metadata.get("detector_mode", "custom") != detector_mode:
        raise ValueError("Cached detector mode differs from the selected custom/basic_demo mode.")
    validate_outputs(shots, observations, metadata, video, model_hash, config, max_frames)
    provenance = directory / "integration_provenance.json"
    if provenance.exists():
        saved = json.loads(provenance.read_text(encoding="utf-8"))
        if saved["pipeline_revision"] != pipeline_revision():
            raise ValueError("Pipeline code changed since this integration cache was generated.")
        if saved["output_hashes"] != {p.name: pipeline.sha256(p) for p in files}:
            raise ValueError("Cached pipeline outputs changed after inference.")
    return Analysis(shots, observations, metadata, directory, True)


def run_analysis(root, video, model_path, config_path, *, max_frames=300, device="cpu",
                 cache_directory=None, reuse=True, progress=print, detector_mode="custom",
                 hoop_references=None, basic_ball_crops=True):
    if detector_mode == "basic_demo":
        from .basic_detector import run_basic_analysis
        return run_basic_analysis(root, video, model_path, config_path,
                                  hoop_references=hoop_references or [], max_frames=max_frames,
                                  device=device, cache_directory=cache_directory, reuse=reuse, progress=progress,
                                  ball_crops=basic_ball_crops)
    if detector_mode != "custom":
        raise ValueError("Choose detector_mode='custom' or 'basic_demo'.")
    root = Path(root)
    model_path, config_path = project_path(root, model_path), project_path(root, config_path)
    config = load_config(config_path)
    if max_frames is not None and (not isinstance(max_frames, int) or max_frames < 1):
        raise ValueError("max_frames must be a positive integer or None for the complete video.")
    if not model_path.is_file():
        raise FileNotFoundError(f"Required basketball checkpoint is missing: {model_path}")
    if pipeline.sha256(video.path) != video.sha256:
        raise ValueError("Video changed after selection; select it again.")
    model_hash = pipeline.sha256(model_path)
    progress("Checking checkpoint classes and unchanged team configuration...")
    names = check_model(model_path, config, device)
    if cache_directory:
        result = load_analysis(project_path(root, cache_directory), video, model_hash, config, max_frames)
        progress(f"Reusing verified predictions: {result.directory}")
        return result
    if reuse:
        for metadata_path in sorted((root / "outputs").rglob("metadata.json")):
            try:
                result = load_analysis(metadata_path.parent, video, model_hash, config, max_frames)
            except (OSError, ValueError, KeyError, TypeError):
                continue
            progress(f"Reusing verified predictions: {result.directory}")
            return result
    folder = unique_directory(root / "outputs/integration/runs", video.path.stem)
    output = folder / "pipeline"
    progress(f"Running analyze_video from Frame 0 ({max_frames or 'all'} frames). "
             "The unchanged team pipeline has no per-frame progress callback.")
    shots, observations, metadata = pipeline.analyze_video(
        video.path, model_path, config, output, session_id=f"integration_{folder.name}",
        video_id=video.path.stem, camera_id="selected_video", split="development",
        device=device, max_frames=max_frames)
    validate_outputs(shots, observations, metadata, video, model_hash, config, max_frames)
    json_write(output / "integration_provenance.json", {
        "pipeline_revision": pipeline_revision(), "classes": names, "start_frame": 0,
        "max_frames": max_frames, "output_hashes": {name: pipeline.sha256(output / name)
            for name in ("shots.json", "observations.json", "metadata.json")}})
    progress(f"Finished: {len(observations)} frames, {len(shots)} predicted shots.")
    return Analysis(shots, observations, metadata, output)


def normalize_outcome(value):
    return {"made": "made", "miss": "missed", "missed": "missed"}.get(str(value).strip().lower(), "unknown")


def _box_similarity(a, b):
    a, b = np.asarray(a), np.asarray(b)
    intersection = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    union = np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - intersection
    return float(intersection / union) if union else 0.


def associate_shooter(shot, observations, options=None):
    """Conservative local box continuity + repeated upper-body ball proximity.

    IDs are local to one event, not team identities. Scores are evidence ratios,
    not calibrated probabilities. Partial descending arcs have no release evidence.
    """
    options = options or {}
    search = int(options.get("search_frames", 15))
    distance_limit = float(options.get("max_ball_distance_heights", .75))
    margin = float(options.get("ambiguity_margin_heights", .15))
    release = shot.get("release_frame")
    reliable = (isinstance(release, int) and shot["start_frame"] <= release <= shot["end_frame"]
                and shot.get("attempt_evidence") == "observed_ascent" and not shot.get("partial_arc", False))
    result = dict(shooter_status="unknown_shooter", shooter_id=None, association_score=0.,
                  association_evidence_frames=0, estimated_release_frame=release,
                  release_quality="estimated_ascent" if reliable else "event_start_fallback",
                  location_frame=None, foot_x=None, foot_y=None)
    if shot.get("partial_arc", False):
        return {**result, "exclusion_reason": "partial_arc_has_no_supported_release"}
    anchor = release if reliable else int(shot["start_frame"])
    window = [r for r in observations if max(0, anchor-search) <= r["frame"] <= min(anchor+3, shot["end_frame"])]
    tracks, active, votes = {}, {}, []
    next_id = 1
    for row in window:
        players = [p for p in row["players"] if p["confidence"] >= .25]
        similarities = {(tid, j): _box_similarity(last[1], p["xyxy"])
                        for tid, last in active.items() if row["frame"] - last[0] <= 2
                        for j, p in enumerate(players)}
        current = {}
        for j, player in enumerate(players):
            candidates = sorted(((score, tid) for (tid, k), score in similarities.items() if k == j and score >= .3), reverse=True)
            tid = None
            if candidates:
                score, candidate = candidates[0]
                rivals = [s for (t, k), s in similarities.items() if t == candidate and k != j]
                if (len(candidates) < 2 or score-candidates[1][0] >= .1) and (not rivals or score-max(rivals) >= .1):
                    tid = candidate
            if tid is None:
                tid, next_id = next_id, next_id+1
            tracks.setdefault(tid, []).append((row["frame"], player["xyxy"]))
            current[tid] = (row["frame"], player["xyxy"])
        active = current
        if row["ball_x"] is None or row["interpolated"] or row["confidence"] <= 0:
            continue
        bx, by = row["ball_x"], row["ball_y"]
        distances = []
        for tid, (_, box) in current.items():
            x1, y1, x2, y2 = box
            h = y2-y1
            if by > y1+.65*h:
                continue
            dx = max(x1-bx, 0, bx-x2)
            dy = max(y1-by, 0, by-(y1+.5*h))
            distances.append((math.hypot(dx, dy)/h, tid))
        distances.sort()
        if not distances or distances[0][0] > distance_limit:
            continue
        if len(distances) > 1 and distances[1][0]-distances[0][0] < margin:
            votes.append((None, row["frame"]))
        else:
            votes.append((distances[0][1], row["frame"]))
    counts = Counter(tid for tid, _ in votes if tid is not None)
    if not counts:
        return {**result, "exclusion_reason": "no_unambiguous_ball_player_evidence"}
    ranked = counts.most_common()
    winner, count = ranked[0]
    score = count / max(1, len(votes))
    evidence_frames = [f for tid, f in votes if tid == winner]
    if count < 3 or max(evidence_frames)-min(evidence_frames) < 2 or score < .7 or (len(ranked) > 1 and count-ranked[1][1] < 2):
        return {**result, "association_score": score, "association_evidence_frames": count,
                "exclusion_reason": "ambiguous_or_insufficient_temporal_association"}
    candidates = [(f, box) for f, box in tracks[winner] if abs(f-anchor) <= 3]
    if not candidates or min(abs(f-anchor) for f in evidence_frames) > 3:
        return {**result, "exclusion_reason": "no_player_evidence_near_estimated_release"}
    frame, box = min(candidates, key=lambda entry: (abs(entry[0]-anchor), entry[0] > anchor))
    foot = Detection("player", 1., tuple(box)).floor_contact
    return {**result, "shooter_status": "associated_estimate", "shooter_id": f"local_{winner}",
            "association_score": score, "association_evidence_frames": count,
            "location_frame": frame, "foot_x": foot[0], "foot_y": foot[1], "exclusion_reason": ""}


def associate_shots(analysis, manual_locations=None):
    manual_locations = manual_locations or {}
    if set(manual_locations) - {s["shot_id"] for s in analysis.shots}:
        raise ValueError("Manual location references a shot outside this analysis.")
    rows = []
    for shot in analysis.shots:
        association = associate_shooter(shot, analysis.observations, analysis.metadata["config"].get("shooter"))
        if shot["shot_id"] in manual_locations:
            manual = manual_locations[shot["shot_id"]]
            frame = manual["frame"]
            if (manual.get("confirmed") is not True or not isinstance(frame, int)
                    or not 0 <= frame < analysis.metadata["frames"]
                    or not np.isfinite([manual["x"], manual["y"]]).all()):
                raise ValueError("Manual location needs confirmation, finite original pixels and a processed frame.")
            association.update(shooter_status="manual_confirmed", shooter_id="manual",
                               location_frame=frame, foot_x=float(manual["x"]), foot_y=float(manual["y"]),
                               association_score=None, association_evidence_frames=0, exclusion_reason="")
        rows.append({**shot, **association})
    return rows


def map_shots(associated, video, alignments):
    rows = []
    court = get_court_settings()
    for shot in associated:
        row = {key: None for key in CSV_FIELDS}
        row.update({k: shot.get(k) for k in CSV_FIELDS if k in shot})
        event_frame = int(shot["end_frame"])
        row.update(source_video=str(video.path), video_sha256=video.sha256,
                   event_frame=event_frame, event_time_seconds=event_frame/video.fps,
                   raw_outcome=shot["outcome"], predicted_outcome=normalize_outcome(shot["outcome"]),
                   mapping_status="excluded", outcome_confidence=None)
        frame = shot["location_frame"]
        if frame is None:
            rows.append(row)
            continue
        row["location_time_seconds"] = frame/video.fps
        alignment = alignments.get(frame, {})
        row.update(alignment_status=alignment.get("status", "missing_calibration"),
                   alignment_inliers=alignment.get("inliers"), alignment_error_px=alignment.get("error_px"),
                   calibration_id=alignment.get("calibration_id"))
        x, y = shot["foot_x"], shot["foot_y"]
        if not (0 <= x < video.width and 0 <= y < video.height):
            row["exclusion_reason"] = "ground_contact_outside_video"
        elif not alignment.get("valid", False):
            row["exclusion_reason"] = alignment.get("reason", "no_verified_homography")
        else:
            try:
                H = np.asarray(alignment["H"], dtype=float)
                point = image_to_court(x, y, H)
                nearby = np.array([image_to_court(x+dx, y+dy, H) for dx, dy in ((3,0),(-3,0),(0,3),(0,-3))])
                sensitivity = float(np.linalg.norm(nearby-point, axis=1).max())
                row["location_sensitivity_m"] = sensitivity
                if sensitivity > 1.0:
                    row["exclusion_reason"] = "projection_too_sensitive_to_pixel_error"
                elif not (0 <= point[0] <= court["width"] and 0 <= point[1] <= court["length"]):
                    row["exclusion_reason"] = "outside_calibrated_half_court"
                else:
                    row.update(court_x=float(point[0]), court_y=float(point[1]),
                               mapping_status="mapped", exclusion_reason="")
            except (ValueError, np.linalg.LinAlgError):
                row["exclusion_reason"] = "invalid_projection"
        rows.append(row)
    return rows


def draw_shot_chart(rows):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    court = get_court_settings()
    fig, ax = plt.subplots(figsize=(8, 8), dpi=160)
    for draw in (draw_court_base, draw_paint_area, draw_three_point_line, draw_basket_details, style_court):
        draw(ax, court)
    styles = {"made": ("#087f23", "o"), "missed": ("#cb181d", "x"), "unknown": ("#444444", "D")}
    mapped = [r for r in rows if r["mapping_status"] == "mapped"]
    for row in mapped:
        color, marker = styles[row["predicted_outcome"]]
        ax.scatter(row["court_x"], row["court_y"], c=color, marker=marker, s=100, zorder=20)
        ax.annotate(str(row["shot_id"]), (row["court_x"], row["court_y"]), xytext=(5, 5),
                    textcoords="offset points", fontsize=7, zorder=21)
    counts = Counter(r["predicted_outcome"] for r in mapped)
    ax.legend(handles=[Line2D([], [], color=color, marker=marker, linestyle="None",
               label=f"{name.title()} ({counts[name]})") for name, (color, marker) in styles.items()],
              loc="upper right", fontsize=9)
    ax.set_title(f"CourtVision — {len(mapped)}/{len(rows)} predicted shots located\n"
                 "Estimated player ground contact; one verified half court", fontsize=12)
    fig.tight_layout()
    return fig


def processing_summary(rows):
    return {"shots_predicted": len(rows), "shots_mapped": sum(r["mapping_status"] == "mapped" for r in rows),
            "shots_excluded": sum(r["mapping_status"] != "mapped" for r in rows),
            "exclusion_reasons": dict(Counter(r["exclusion_reason"] for r in rows if r["mapping_status"] != "mapped")),
            "predicted_outcomes": dict(Counter(r["predicted_outcome"] for r in rows))}


def export_results(root, video, analysis, rows, alignments, *, annotated_frame=None):
    import matplotlib.pyplot as plt
    folder = unique_directory(Path(root) / "outputs/integration/exports", video.path.stem)
    figure = draw_shot_chart(rows)
    figure.savefig(folder / "shot_chart.png", dpi=180)
    plt.close(figure)
    with (folder / "mapped_shots.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    json_write(folder / "alignment.json", {str(k): v for k, v in alignments.items()})
    summary = {**processing_summary(rows), "video": video.record(),
               "pipeline_outputs": str(analysis.directory), "cache_reused": analysis.reused,
               "pipeline_metadata": analysis.metadata,
               "limitations": ["Outcomes come unchanged from the team's geometric scorer, not a learned video classifier.",
                               "Release and shooter ground contact are estimates; association scores are not probabilities.",
                               "Dynamic homographies require reviewed floor landmarks and successful alignment; cuts need new segments."]}
    json_write(folder / "run_summary.json", summary)
    if annotated_frame is not None:
        frame = read_frame(video, int(annotated_frame))
        for row in rows:
            if row["location_frame"] == annotated_frame and row["foot_x"] is not None:
                point = (round(row["foot_x"]), round(row["foot_y"]))
                cv2.circle(frame, point, 12, (0, 255, 255), 3)
                cv2.putText(frame, f"{row['shot_id']} {row['predicted_outcome']}", point,
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        if not cv2.imwrite(str(folder / "annotated_frame.png"), frame):
            raise OSError("Could not save annotated frame.")
    return folder, summary


def compatible_analyses(root, video):
    """Return verified outputs for this exact video, longest prefix first."""
    from . import basic_detector as basic
    candidates=[]
    for path in (Path(root)/"outputs/integration").rglob("metadata.json"):
        try:
            m=json.loads(path.read_text(encoding="utf-8"))
            if m.get("hashes",{}).get("video")==video.sha256:
                candidates.append((m["frames"],path.stat().st_mtime,path,m))
        except (ValueError,KeyError,OSError):
            continue
    for _,_,path,m in sorted(candidates,key=lambda x:x[:2],reverse=True):
        try:
            if "basic_demo" in m:
                identity=m["basic_demo"]["identity"]
                if (identity["pipeline_revision"]!=pipeline_revision()
                        or identity["adapter_sha256"]!=pipeline.sha256(basic.__file__)):
                    continue
                for ref in identity["references"]:basic.validate_reference(ref,video)
                model=Path(m["model"])
                if model.is_file() and basic._identity(video,model,m["config"],identity["device"],
                        m["frames"],identity["references"],identity["ball_crop_recovery"]["enabled"])!=identity:
                    continue
                yield basic._load(path.parent,video,m["hashes"]["model"],m["config"],m["frames"],identity)
            else:
                model=Path(m["model"])
                if model.is_file() and pipeline.sha256(model)!=m["hashes"]["model"]:continue
                yield load_analysis(path.parent,video,m["hashes"]["model"],m["config"],m["frames"])
        except (ValueError,KeyError,OSError,TypeError):
            continue
