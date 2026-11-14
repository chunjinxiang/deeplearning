"""Real player observations and original-pixel ground-contact projection."""
from pathlib import Path
import hashlib
import json
import numpy as np
import cv2
from . import shot_chart as chart


def detect_players(root, video, model_path, frame_count, *, analysis=None, model=None,
                   confidence=.25, image_size=1280, device="cpu", progress=print):
    """Reuse verified observations, or run person inference without a ball/scoring pipeline."""
    model_path = chart.project_path(root, model_path)
    if type(frame_count) is not int or not 1 <= frame_count <= video.frames:
        raise ValueError("Player frame count is outside this video.")
    model_hash = chart.pipeline.sha256(model_path)
    if analysis is not None and analysis.metadata["hashes"]["model"] == model_hash:
        return complete_player_observations(root, video, analysis, frame_count,
                                           device=device, infer_missing=True, progress=progress)
    identity = dict(video_sha256=video.sha256, image_size=[video.width, video.height],
                    fps=video.fps, frame_count=frame_count, model_sha256=model_hash,
                    confidence=confidence, inference_size=image_size, device=device)
    folder = Path(root)/"outputs/integration/player_only"/digest(identity)
    records_path, metadata_path = folder/"observations.json", folder/"metadata.json"
    if records_path.exists() and metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("identity") == identity and metadata.get("sha256") == chart.pipeline.sha256(records_path):
            records = json.loads(records_path.read_text(encoding="utf-8"))
            if len(records) == frame_count and all(r["frame"] == f for f,r in enumerate(records)):
                progress(f"Loaded {frame_count} real player-only observation frames.")
                return records
    if model is None:
        from ultralytics import YOLO
        model = YOLO(str(model_path))
    names = model.names.items() if isinstance(model.names, dict) else enumerate(model.names)
    player_ids = [i for i,name in names if name.lower() in {"person", "player"}]
    if not player_ids:
        raise ValueError("The selected checkpoint has no person/player class.")
    records = []
    cap = cv2.VideoCapture(str(video.path))
    try:
        for f in range(frame_count):
            ok, frame = cap.read()
            if not ok or frame.shape[:2] != (video.height, video.width):
                raise ValueError(f"Cannot decode original source frame {f}.")
            result = model.predict(frame, classes=player_ids, conf=confidence, imgsz=image_size,
                                   device=device, verbose=False)[0]
            players = [dict(xyxy=box.tolist(), confidence=float(score)) for box,score in
                       zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy())]
            records.append(dict(frame=f, time_seconds=f/video.fps, players=players, ball_x=None,
                                ball_y=None, confidence=0., interpolated=False, hoop=None,
                                observation_source="real_player_detection_only"))
            if (f+1)%100 == 0 or f == frame_count-1:
                progress(f"Real player inference: {f+1}/{frame_count}")
    finally:
        cap.release()
    folder.mkdir(parents=True, exist_ok=True)
    chart.json_write(records_path, records)
    chart.json_write(metadata_path, dict(identity=identity, sha256=chart.pipeline.sha256(records_path)))
    return records


def map_players(video, observations, alignments, frame_count, *, confidence=.25):
    """Return the render timeline and every detected contact, including excluded records."""
    from .player_identity import track_players
    if not all("player_id" in p for r in observations for p in r["players"]):
        observations = track_players(observations)
    by_frame = {r["frame"]:r for r in observations}
    timeline, records = [], []
    for f in range(frame_count):
        alignment = alignments.get(f, dict(valid=False, reason="frame_not_aligned"))
        observation = by_frame.get(f)
        mapped, boxes, excluded_reasons = [], [], []
        for index,p in enumerate(observation["players"] if observation else []):
            x1,y1,x2,y2 = p["xyxy"]
            foot = [(x1+x2)/2, y2]
            point = map_contact(*foot, alignment)
            reason = ""
            if p["confidence"] < confidence:
                reason = "low_player_confidence"
            elif not (0 <= foot[0] < video.width and 0 <= foot[1] < video.height-1):
                reason = "ground_contact_outside_or_clipped_at_image_edge"
            elif not alignment.get("valid"):
                reason = alignment.get("reason", "invalid_alignment")
            elif point is None:
                reason = "outside_half_court_or_unstable_projection"
            identity = dict(player_id=p.get("player_id"), identity_status=p.get("identity_status"),
                            identity_score=p.get("identity_score"))
            boxes.append(dict(index=index, box=p["xyxy"], confidence=p["confidence"], foot=foot, **identity))
            if not reason:
                mapped.append(dict(index=index, foot=foot, court=point, box=p["xyxy"], confidence=p["confidence"], **identity))
            else:
                excluded_reasons.append(reason)
            records.append(dict(video_sha256=video.sha256, frame=f, time_seconds=f/video.fps,
                player_index=index+1, **identity, confidence=p["confidence"], foot_x=foot[0], foot_y=foot[1],
                court_x=point[0] if not reason else None, court_y=point[1] if not reason else None,
                mapping_status="mapped" if not reason else "excluded", exclusion_reason=reason,
                calibration_id=alignment.get("calibration_id"), alignment_status=alignment.get("status"),
                alignment_inliers=alignment.get("inliers"), alignment_error_px=alignment.get("error_px")))
        missing_reason = (alignment.get("reason") or "; ".join(sorted(set(excluded_reasons)))
                          or "no player detections")
        status = (f"{len(mapped)} mapped observations; persistent IDs, ? = uncertain" if mapped else
                  "No reliable mapped players: "+missing_reason.replace("_", " "))
        timeline.append(dict(frame=f, video_sha256=video.sha256, time_seconds=f/video.fps, players=mapped, player_boxes=boxes,
                             alignment=alignment, observation_available=observation is not None, status=status))
    return timeline, records

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def complete_player_observations(root, video, analysis, frame_count, *, device="cpu",
                                 infer_missing=False, progress=print):
    """Extend real player detections only; preserve the team's scored analysis."""
    from . import basic_detector as basic, core
    if type(frame_count) is not int or not 1 <= frame_count <= video.frames:
        raise ValueError("Player observation scope must be within the selected video.")
    if analysis.metadata["hashes"]["video"] != video.sha256:
        raise ValueError("Player observations belong to a different video.")
    from .video_workflow import require_frame_rows
    require_frame_rows(analysis.observations, analysis.metadata["frames"], "Cached player observations")
    if (analysis.metadata.get("image_size", [video.width,video.height]) != [video.width,video.height]
            or abs(analysis.metadata.get("fps",video.fps)-video.fps) > 1e-6):
        raise ValueError("Cached player resolution/FPS differs from the selected video.")
    if len(analysis.observations) >= frame_count:
        return analysis.observations[:frame_count]
    mode = "basic_demo" if "basic_demo" in analysis.metadata else "custom"
    inference = analysis.metadata["config"]["inference"]
    identity = dict(schema_version=1, video=video.record(), frame_count=frame_count,
                    model_sha256=analysis.metadata["hashes"]["model"], inference=inference,
                    device=str(device), detector_mode=mode,
                    scored_prefix=digest(analysis.observations),
                    detector_sources={"core":chart.pipeline.sha256(core.__file__),
                                      "basic":chart.pipeline.sha256(basic.__file__)})
    folder = Path(root)/"outputs/integration/player_observations"/video.sha256[:16]/digest(identity)
    observations_path, metadata_path = folder/"observations.json", folder/"metadata.json"
    if observations_path.is_file() and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (metadata.get("identity") == identity
                and metadata.get("observations_sha256") == chart.pipeline.sha256(observations_path)):
            rows = json.loads(observations_path.read_text(encoding="utf-8"))
            if len(rows) == frame_count and all(r["frame"] == f for f,r in enumerate(rows)):
                progress(f"Restored real player observations for all {frame_count} playback frames.")
                return rows
    if not infer_missing:
        raise ValueError(f"Player observations cover {len(analysis.observations)}/{frame_count} playback frames. "
                         "Run the player detection cell to complete this frame scope.")
    model = Path(analysis.metadata["model"])
    if not model.is_file() or chart.pipeline.sha256(model) != identity["model_sha256"]:
        raise ValueError("The original analysis checkpoint is required to extend real player observations.")
    if chart.pipeline.sha256(video.path) != video.sha256:
        raise ValueError("Video changed since selection; select it again.")
    detector_type = basic.BasicDetector if mode == "basic_demo" else core.YOLODetector
    detector = detector_type(model, inference["confidence"], inference["image_size"], device)
    rows = list(analysis.observations)
    cap = cv2.VideoCapture(str(video.path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, len(rows))
    try:
        for f in range(len(rows), frame_count):
            ok, image = cap.read()
            if not ok or image.shape[:2] != (video.height, video.width):
                raise ValueError(f"Cannot decode original source frame {f} for player detection.")
            detections = detector.predict(image)
            players = [dict(xyxy=list(d.xyxy), confidence=d.confidence)
                       for d in detections if d.label == "player"]
            rows.append(dict(frame=f, time_seconds=f/video.fps, players=players,
                             ball_x=None, ball_y=None, confidence=None, interpolated=False,
                             hoop=None, observation_source="real_player_detection_only"))
            if (f+1)%100 == 0 or f == frame_count-1:
                progress(f"Player detection: {f+1}/{frame_count} frames (scoring outputs unchanged)")
    finally:
        cap.release()
    folder.mkdir(parents=True, exist_ok=True)
    chart.json_write(observations_path, rows)
    chart.json_write(metadata_path, dict(identity=identity, observations_sha256=chart.pipeline.sha256(observations_path),
        original_scoring_frames=analysis.metadata["frames"], reused_prefix_frames=len(analysis.observations),
        player_detection_frames=frame_count, ball_tracking_or_scoring_rerun=False))
    return rows


def map_contact(x, y, alignment):
    if not alignment.get("valid"):
        return None
    try:
        H = np.asarray(alignment["H"])
        point = chart.image_to_court(x,y,H)
        nearby = [chart.image_to_court(x+dx,y+dy,H) for dx,dy in ((3,0),(-3,0),(0,3),(0,-3))]
        c = chart.get_court_settings()
        if (np.isfinite(point).all() and 0<=point[0]<=c["width"] and 0<=point[1]<=c["length"]
                and max(np.linalg.norm(np.asarray(p)-point) for p in nearby)<=1):
            return [float(point[0]),float(point[1])]
    except (ValueError,np.linalg.LinAlgError):
        pass
    return None


def frame_ranges(frames):
    ranges=[]
    for f in sorted(set(frames)):
        if ranges and f==ranges[-1][1]+1:ranges[-1][1]=f
        else:ranges.append([f,f])
    return ranges


def mapping_coverage(data):
    timeline=data["timeline"]
    return dict(source_video_frames=data["frame_count"],
        player_observation_frames=data.get("player_observation_frames",data["analyzed_frames"]),
        player_detection_frames=sum(bool(t["player_boxes"]) for t in timeline),
        player_mapping_frames=sum(bool(t["players"]) for t in timeline),
        mapped_player_observations=sum(len(t["players"]) for t in timeline),
        valid_alignment_frames=sum(t["alignment"].get("valid",False) for t in timeline),
        unmapped_frame_ranges=frame_ranges(t["frame"] for t in timeline if not t["players"]),
        alignment_failure_ranges=frame_ranges(t["frame"] for t in timeline if not t["alignment"].get("valid",False)))


