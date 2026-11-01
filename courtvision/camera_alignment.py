"""Reviewed half-court anchors and conservative, bidirectional planar alignment."""
from dataclasses import dataclass
from pathlib import Path
import json
import uuid

import cv2
import numpy as np

from .court_utils import (get_court_settings, load_calibration, save_calibration,
                          validate_calibration)
from .shot_chart import read_frame, project_path, unique_directory


@dataclass
class Calibration:
    H: np.ndarray
    metadata: dict

    @property
    def reference_frame(self):
        return int(self.metadata["reference_frame"])

    @property
    def identifier(self):
        return self.metadata["calibration_id"]


def canonical_paint():
    c = get_court_settings()
    left, right = (c["width"]-c["paint_width"])/2, (c["width"]+c["paint_width"])/2
    return np.float32([[left, 0], [left, c["free_throw_y"]],
                       [right, c["free_throw_y"]], [right, 0]])


def geometry_report(calibration, checks=None, *, tolerance_m=.6):
    """Check independent, visually identified court marks, not the four fitted corners.

    Arc residuals measure distance to the known circle; point checks use court_xy.
    These are annotation/model consistency checks, not surveyed position accuracy.
    """
    checks = calibration.metadata.get("court_checks", []) if checks is None else checks
    c = get_court_settings()
    samples = []
    for check in checks:
        image_xy = np.asarray(check["image_xy"], dtype=float)
        resolution = calibration.metadata["image_resolution"]
        if (image_xy.shape != (2,) or not np.isfinite(image_xy).all() or np.any(image_xy < 0)
                or np.any(image_xy >= [resolution["width"], resolution["height"]])):
            raise ValueError("Independent checks must use finite original-resolution image pixels.")
        if min(np.linalg.norm(image_xy-p) for p in calibration.metadata["source_points"]) < 2:
            raise ValueError("A fitted calibration corner is not an independent geometry check.")
        xy = _project([check["image_xy"]], calibration.H)[0]
        kind = check["kind"]
        if kind == "point":
            error = np.linalg.norm(xy-np.asarray(check["court_xy"]))
        elif kind in {"free_throw_arc", "three_point_arc", "no_charge_arc"}:
            y = c["free_throw_y"] if kind == "free_throw_arc" else c["hoop_y"]
            radius = c[{"free_throw_arc":"free_throw_radius", "three_point_arc":"three_point_radius",
                        "no_charge_arc":"no_charge_radius"}[kind]]
            error = abs(np.linalg.norm(xy-[c["width"]/2,y])-radius)
            if xy[1] < y:
                error = max(error, y-xy[1])
        else:
            raise ValueError(f"Unknown independent court check: {kind}")
        samples.append(dict(label=check.get("label",kind), kind=kind,
                            image_xy=check["image_xy"], court_xy=xy.tolist(), error_m=float(error)))
    errors = [r["error_m"] for r in samples]
    supported = len({tuple(r["image_xy"]) for r in samples}) >= 3 and len({r["kind"] for r in samples}) >= 2
    passed = supported and max(errors) <= tolerance_m
    return dict(passed=bool(passed), samples=samples, tolerance_m=tolerance_m,
                maximum_error_m=max(errors) if errors else None,
                median_error_m=float(np.median(errors)) if errors else None,
                reason="" if passed else "Need at least three independent checks on two court features, all within tolerance.")


def geometry_checked_calibrations(root, video):
    """Return only saved anchors with independent geometric evidence; report others."""
    accepted, excluded = [], []
    for label,path in discover_calibrations(root, video):
        if not label.startswith("Verified:"):
            excluded.append(dict(path=path, reason="legacy_reference_needs_frame_and_geometry_review"))
            continue
        cal = load_reviewed_calibration(path, video)
        try:
            report = geometry_report(cal)
        except ValueError as exc:
            excluded.append(dict(path=path, reference_frame=cal.reference_frame, reason=str(exc)))
            continue
        if cal.metadata.get("geometry_reviewed") is True and report["passed"]:
            accepted.append(cal)
        else:
            excluded.append({**report, "path":path, "reference_frame":cal.reference_frame,
                             "reason":"independent_court_geometry_not_verified: "+report["reason"]})
    return sorted(accepted, key=lambda c:(c.reference_frame,c.identifier)), excluded


def court_polylines():
    c = get_court_settings();w,l = c["width"],c["length"]
    paint = canonical_paint()
    lines = [np.array([[0,0],[0,l],[w,l],[w,0],[0,0]]), np.vstack([paint,paint[0]])]
    for y,r in [(c["free_throw_y"],c["free_throw_radius"]), (c["hoop_y"],c["no_charge_radius"])]:
        theta = np.linspace(0,np.pi,100)
        lines.append(np.column_stack([w/2+r*np.cos(theta),y+r*np.sin(theta)]))
    theta = np.linspace(np.arccos((w/2-c["corner_offset"])/c["three_point_radius"]),
                        np.arccos((c["corner_offset"]-w/2)/c["three_point_radius"]),160)
    arc = np.column_stack([w/2+c["three_point_radius"]*np.cos(theta),c["hoop_y"]+c["three_point_radius"]*np.sin(theta)])
    lines.append(np.vstack([[w-c["corner_offset"],0],arc,[c["corner_offset"],0]]))
    return lines


def plot_court_overlay(video, frame, H, ax):
    """Back-project court lines into the original frame; image coordinates stay native."""
    image = read_frame(video,frame)
    ax.imshow(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
    inverse = np.linalg.inv(H)
    for line in court_polylines():
        try:
            points = _project(line,inverse)
            ax.plot(points[:,0],points[:,1],color="cyan",linewidth=1,alpha=.85)
        except ValueError:
            continue
    ax.set(xlim=(0,video.width),ylim=(video.height,0),xlabel="Original x (pixels)",ylabel="Original y (pixels)",
           title=f"Frame {frame}: cyan model / actual court lines")
    return ax


def cached_align_video(root, video, calibrations, frame_count, observations=(), *, mode="dynamic",
                       fixed_confirmed=False, progress=print):
    from .player_mapping import digest
    from .shot_chart import pipeline, json_write
    calibrations = sorted(calibrations,key=lambda c:(c.reference_frame,c.identifier))
    for cal in calibrations:
        validate_for_video(cal,video)
    identity = dict(video=video.record(), count=frame_count, observations=digest(observations),
                    calibrations=[dict(H=c.H.tolist(),metadata=c.metadata) for c in calibrations],
                    mode=mode, fixed_confirmed=fixed_confirmed, camera_source=pipeline.sha256(__file__))
    path = Path(root)/"outputs/integration/notebook_alignment"/video.sha256[:16]/(digest(identity)+".json")
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("identity") == identity and saved.get("alignment_sha256") == digest(saved["alignments"]):
            result = {int(k):v for k,v in saved["alignments"].items()}
            if set(result) == set(range(frame_count)):
                progress(f"Restored alignment for {frame_count} source frames.")
                return result
    result = align_video(video,calibrations,range(frame_count),observations,mode=mode,
                         fixed_confirmed=fixed_confirmed,progress=progress)
    rows = {str(k):v for k,v in result.items()}
    path.parent.mkdir(parents=True,exist_ok=True)
    json_write(path,dict(identity=identity,alignments=rows,alignment_sha256=digest(rows)))
    return result


def make_calibration(video, points, reference_frame, *, start_frame=0, end_frame=None,
                     court_view="half_court"):
    if court_view != "half_court":
        raise ValueError("Only one verified FIBA-style half court is supported. "
                         "Two baskets/full court or nonstandard geometry needs a separate mapping design.")
    end_frame = video.frames-1 if end_frame is None else end_frame
    if not all(isinstance(v, int) for v in (reference_frame, start_frame, end_frame)) or not 0 <= start_frame <= reference_frame <= end_frame < video.frames:
        raise ValueError("Use a reference frame inside the selected inclusive segment bounds.")
    source = np.asarray(points, dtype=np.float32)
    if (source.shape != (4, 2) or not np.isfinite(source).all()
            or np.any(source < 0) or np.any(source >= [video.width, video.height])):
        raise ValueError("Select four finite points in ORIGINAL-resolution pixels, in A/B/C/D order.")
    if not cv2.isContourConvex(source) or abs(cv2.contourArea(source)) < 100:
        raise ValueError("Points must form a nondegenerate convex paint quadrilateral in physical A/B/C/D order.")
    destination = canonical_paint()
    H = cv2.getPerspectiveTransform(source, destination)
    validate_calibration(H, source, destination)
    metadata = dict(
        calibration_id=uuid.uuid4().hex, source_video=str(video.path), video_sha256=video.sha256,
        image_resolution={"width": video.width, "height": video.height}, fps=video.fps,
        video_frames=video.frames, reference_frame=reference_frame,
        timestamp_seconds=reference_frame/video.fps, start_frame=start_frame, end_frame=end_frame,
        point_order=["A", "B", "C", "D"], source_points=source.tolist(),
        destination_points=destination.tolist(), court_settings=get_court_settings(),
        court_view="half_court", verified=False,
        camera_scope="Reference frame anchor; all other frames require alignment or explicit fixed-segment confirmation.",
        point_labels={"A": "canonical left baseline paint corner", "B": "canonical left free-throw paint corner",
                      "C": "canonical right free-throw paint corner", "D": "canonical right baseline paint corner"})
    return Calibration(H, metadata)


def validate_for_video(calibration, video, require_verified=True):
    m = calibration.metadata
    if (m.get("video_sha256") != video.sha256
            or m.get("image_resolution") != {"width": video.width, "height": video.height}
            or m.get("video_frames") != video.frames or abs(m.get("fps", 0)-video.fps) > 1e-6):
        raise ValueError("Calibration does not match this video's content, resolution, FPS and frame count.")
    if m.get("court_view") != "half_court":
        raise ValueError("Unsupported court geometry.")
    if require_verified and m.get("verified") is not True:
        raise ValueError("Review the landmark/court overlay and explicitly confirm calibration first.")
    if not 0 <= m["start_frame"] <= m["reference_frame"] <= m["end_frame"] < video.frames:
        raise ValueError("Calibration segment bounds are invalid.")
    validate_calibration(calibration.H, m["source_points"], m["destination_points"])
    if not np.allclose(m["destination_points"], canonical_paint(), atol=1e-5):
        raise ValueError("Calibration uses a different court coordinate system.")


def save_reviewed_calibration(root, video, calibration, *, confirmed=False):
    if not confirmed:
        raise ValueError("Explicit visual confirmation is required before saving calibration.")
    validate_for_video(calibration, video, require_verified=False)
    folder = unique_directory(Path(root) / "outputs/integration/calibrations" / video.sha256[:16], "anchor")
    matrix_path = folder / "homography.npy"
    image_path = folder / "reference.png"
    frame = read_frame(video, calibration.reference_frame)
    if not cv2.imwrite(str(image_path), frame):
        raise OSError("Could not save calibration reference frame.")
    metadata = {**calibration.metadata, "verified": True,
                "calibration_image": str(image_path.resolve()), "matrix_path": str(matrix_path.resolve())}
    saved = Calibration(calibration.H.copy(), metadata)
    save_calibration(matrix_path, saved.H, metadata)
    return saved


def load_reviewed_calibration(path, video):
    H, metadata = load_calibration(path)
    calibration = Calibration(H, metadata)
    validate_for_video(calibration, video)
    return calibration


def legacy_candidate(root, path, video, *, start_frame=0, end_frame=None):
    """Import as an UNCONFIRMED candidate; never overwrite or globally reuse a legacy H."""
    H, old = load_calibration(path)
    if project_path(root, old["source_video"]) != video.path:
        raise ValueError("Legacy calibration belongs to a different source video.")
    if old["image_resolution"] != {"width": video.width, "height": video.height}:
        raise ValueError("Legacy calibration resolution differs from selected video.")
    if not np.allclose(old["destination_points"], canonical_paint(), atol=1e-5):
        raise ValueError("Legacy calibration is not in the existing half-court coordinate system.")
    ref = round(float(old["timestamp_seconds"]) * video.fps)
    calibration = make_calibration(video, old["source_points"], ref,
                                   start_frame=start_frame, end_frame=end_frame)
    calibration.H = H.copy()
    calibration.metadata["legacy_source"] = str(Path(path).resolve())
    return calibration


def discover_calibrations(root, video):
    root = Path(root)
    candidates = []
    for path in (root / "outputs/integration/calibrations").rglob("homography.npy"):
        try:
            load_reviewed_calibration(path, video)
            candidates.append(("Verified: " + path.parent.name, str(path)))
        except (OSError, ValueError, KeyError):
            pass
    for path in (root / "data/court_mapping").glob("H_court*.npy"):
        try:
            legacy_candidate(root, path, video)
            candidates.append(("Legacy — review required: " + path.name, str(path)))
        except (OSError, ValueError, KeyError):
            pass
    return candidates


def select_landmarks(video, reference_frame):
    """OpenCV desktop picker; resized clicks are converted back to original pixels."""
    frame = read_frame(video, reference_frame)
    scale = min(1400/video.width, 850/video.height, 1.)
    width, height = round(video.width*scale), round(video.height*scale)
    preview = cv2.resize(frame, (width, height))
    points = []
    window = "CourtVision: A B C D | Enter confirm | R reset | Esc cancel"

    def clicked(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append([x*video.width/width, y*video.height/height])

    try:
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(window, clicked)
        while True:
            canvas = preview.copy()
            for label, (x, y) in zip("ABCD", points):
                p = (round(x*width/video.width), round(y*height/video.height))
                cv2.circle(canvas, p, 7, (0, 255, 255), -1)
                cv2.putText(canvas, label, p, cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.imshow(window, canvas)
            key = cv2.waitKey(30) & 0xff
            if key in (10, 13) and len(points) == 4:
                return points
            if key in (27, ord("q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                raise ValueError("Calibration selection cancelled.")
            if key == ord("r"):
                points.clear()
    except cv2.error as exc:
        raise RuntimeError("OpenCV desktop windows are unavailable. Enter A/B/C/D original pixel coordinates instead.") from exc
    finally:
        try:
            cv2.destroyWindow(window)
        except cv2.error:
            pass


def calibration_figure(video, calibration):
    import matplotlib.pyplot as plt
    from .court_utils import (draw_court_base, draw_paint_area, draw_three_point_line,
                              draw_basket_details, style_court)
    frame = read_frame(video, calibration.reference_frame)
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    axes[0].imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    points = np.array(calibration.metadata["source_points"])
    closed = np.vstack([points, points[0]])
    axes[0].plot(closed[:, 0], closed[:, 1], "y-o")
    for label, point in zip("ABCD", points):
        axes[0].annotate(label, point, color="red", fontsize=15)
    axes[0].set_title(f"Reference Frame {calibration.reference_frame}: verify physical paint corners")
    c = get_court_settings()
    for draw in (draw_court_base, draw_paint_area, draw_three_point_line, draw_basket_details, style_court):
        draw(axes[1], c)
    # Warped real pixels expose orientation/geometry errors that four-point residuals cannot.
    ppm = 40
    S = np.diag([ppm, ppm, 1.])
    warped = cv2.warpPerspective(frame, S @ calibration.H, (round(c["width"]*ppm), round(c["length"]*ppm)))
    valid = cv2.warpPerspective(np.ones(frame.shape[:2], dtype=np.uint8), S @ calibration.H,
                               (warped.shape[1], warped.shape[0]), flags=cv2.INTER_NEAREST)
    axes[1].imshow(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB), extent=(0, c["width"], 0, c["length"]),
                   origin="lower", alpha=np.where(valid > 0, .55, 0), zorder=3)
    for label, point in zip("ABCD", canonical_paint()):
        axes[1].annotate(label, point, color="yellow", fontsize=13, zorder=4)
    axes[1].set_title("Verify rectified court lines and A/B/C/D orientation")
    fig.tight_layout()
    return fig


def _project(points, H):
    points = np.asarray(points, dtype=np.float64)
    homogeneous = np.column_stack([points, np.ones(len(points))]) @ H.T
    denominator = homogeneous[:, 2]
    if np.any(np.abs(denominator) < 1e-8) or not np.isfinite(homogeneous).all():
        raise ValueError("Projection crosses the horizon.")
    return homogeneous[:, :2] / denominator[:, None]


def _mask(gray, H_small_to_court, video, observation=None):
    c = get_court_settings()
    mask = np.zeros(gray.shape, dtype=np.uint8)
    corners = _project([[0, 0], [0, c["length"]], [c["width"], c["length"]], [c["width"], 0]],
                       np.linalg.inv(H_small_to_court))
    h, w = gray.shape
    corners = np.clip(corners, [-2*w, -2*h], [3*w, 3*h]).astype(np.int32)
    cv2.fillPoly(mask, [corners], 255)
    if observation:
        sx, sy = w/video.width, h/video.height
        for player in observation["players"]:
            x1, y1, x2, y2 = player["xyxy"]
            cv2.rectangle(mask, (int(x1*sx)-12, int(y1*sy)-12),
                          (int(x2*sx)+12, int(y2*sy)+12), 0, -1)
        if observation["ball_x"] is not None:
            cv2.circle(mask, (round(observation["ball_x"]*sx), round(observation["ball_y"]*sy)), 12, 0, -1)
    return mask


def _fit_motion(source, destination, shape):
    if len(source) < 18:
        raise ValueError("insufficient_background_tracks")
    H, inlier_mask = cv2.findHomography(np.float32(source), np.float32(destination), cv2.RANSAC, 2.5)
    if (H is None or inlier_mask is None or not np.isfinite(H).all()
            or np.linalg.matrix_rank(H) != 3 or abs(H[2,2]) < 1e-10):
        raise ValueError("homography_fit_failed")
    inliers = inlier_mask.ravel().astype(bool)
    count = int(inliers.sum())
    if count < 18 or count / len(source) < .65:
        raise ValueError("insufficient_ransac_consensus")
    source, destination = np.asarray(source)[inliers], np.asarray(destination)[inliers]
    error = float(np.median(np.linalg.norm(_project(source, H)-destination, axis=1)))
    h, w = shape
    coverage = cv2.contourArea(cv2.convexHull(np.float32(source))) / (h*w)
    boundary = np.float32([[0,0], [w-1,0], [w-1,h-1], [0,h-1]])
    mapped = _project(boundary, H).astype(np.float32)
    area_ratio = cv2.contourArea(mapped, oriented=True) / cv2.contourArea(boundary, oriented=True)
    if (error > 2 or coverage < .005 or not cv2.isContourConvex(mapped)
            or not .65 < area_ratio < 1.5):
        raise ValueError("unstable_or_spatially_unsupported_alignment")
    return H/H[2,2], dict(inliers=count, error_px=error, feature_coverage=float(coverage))


def estimate_motion(previous, current, previous_mask, current_mask):
    points = cv2.goodFeaturesToTrack(previous, maxCorners=600, qualityLevel=.015,
                                     minDistance=7, mask=previous_mask)
    if points is None or len(points) < 18:
        raise ValueError("insufficient_court_features")
    following, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None,
                                                   winSize=(25,25), maxLevel=3)
    if following is None:
        raise ValueError("optical_flow_failed")
    backward, back_status, _ = cv2.calcOpticalFlowPyrLK(current, previous, following, None,
                                                       winSize=(25,25), maxLevel=3)
    if backward is None:
        raise ValueError("backward_optical_flow_failed")
    a, b = points.reshape(-1,2), following.reshape(-1,2)
    h, w = current.shape
    good = (status.ravel() > 0) & (back_status.ravel() > 0)
    good &= np.isfinite(b).all(axis=1)
    good &= np.linalg.norm(a-backward.reshape(-1,2), axis=1) < 1.25
    good &= (b[:,0] >= 0) & (b[:,0] < w) & (b[:,1] >= 0) & (b[:,1] < h)
    clipped = np.clip(np.nan_to_num(b), [0,0], [w-1,h-1]).astype(int)
    good &= current_mask[clipped[:,1], clipped[:,0]] > 0
    H, quality = _fit_motion(a[good], b[good], current.shape)
    corners = np.array([[0,0], [w-1,0], [w-1,h-1], [0,h-1]])
    if np.linalg.norm(_project(corners, H)-corners, axis=1).max() > .2*np.hypot(w,h):
        raise ValueError("camera_jump_or_cut")
    return H, quality


def _anchor_match(reference, current, reference_mask, current_mask):
    orb = cv2.ORB_create(nfeatures=2500, fastThreshold=10)
    ka, da = orb.detectAndCompute(reference, reference_mask)
    kb, db = orb.detectAndCompute(current, current_mask)
    if da is None or db is None or len(db) < 2:
        raise ValueError("anchor_revalidation_has_no_descriptors")
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [pair[0] for pair in matches if len(pair) == 2 and pair[0].distance < .7*pair[1].distance]
    # One destination feature must not support several reference features.
    unique = {m.trainIdx: m for m in sorted(good, key=lambda m: m.distance, reverse=True)}
    good = list(unique.values())
    return _fit_motion(np.array([ka[m.queryIdx].pt for m in good]),
                       np.array([kb[m.trainIdx].pt for m in good]), reference.shape)


def align_video(video, calibrations, target_frames, observations=(), *, mode="dynamic",
                fixed_confirmed=False, step=15, refresh_every=10, progress=print):
    """Align only requested location/diagnostic frames, using intermediate frames.

    Decode one image at a time. Each direction stops on failed evidence; another
    reviewed anchor/segment is needed to resume. No interpolation across failures.
    """
    if mode not in {"dynamic", "fixed"} or step < 1 or refresh_every < 1:
        raise ValueError("Select dynamic/fixed mode and positive tracking/validation intervals.")
    if mode == "fixed" and not fixed_confirmed:
        raise ValueError("Explicitly confirm the camera is stationary throughout each selected segment.")
    target_frames = list(target_frames)
    if any(not np.isfinite(f) or f != int(f) for f in target_frames):
        raise ValueError("Alignment targets must be finite integer frame indices.")
    targets = sorted(set(int(f) for f in target_frames))
    if any(f < 0 or f >= video.frames for f in targets):
        raise ValueError("Alignment target is outside the video.")
    for cal in calibrations:
        validate_for_video(cal, video)
    result = {f: dict(valid=False, status="unmapped", reason="no_calibration_for_segment") for f in targets}
    groups = {}
    for frame in targets:
        eligible = [c for c in calibrations if c.metadata["start_frame"] <= frame <= c.metadata["end_frame"]]
        if eligible:
            chosen = min(eligible, key=lambda c: abs(frame-c.reference_frame))
            groups.setdefault(chosen.identifier, (chosen, []))[1].append(frame)
    by_frame = {r["frame"]: r for r in observations}
    scale = min(960/video.width, 1.)
    width, height = round(video.width*scale), round(video.height*scale)
    S = np.diag([width/video.width, height/video.height, 1.])
    cap = cv2.VideoCapture(str(video.path))
    decoded = {}

    def gray_at(index):
        # Bounded decode blocks avoid repeated GOP seeks during backward alignment.
        if index not in decoded:
            start = (index // 32) * 32
            decoded.clear()
            if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != start:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            for number in range(start, min(start+32, video.frames)):
                ok, image = cap.read()
                if not ok or image.shape[:2] != (video.height, video.width):
                    break
                decoded[number] = cv2.cvtColor(cv2.resize(image, (width, height)), cv2.COLOR_BGR2GRAY)
        if index not in decoded:
            raise ValueError("frame_decode_or_resolution_failure")
        return decoded[index]

    try:
        for cal, requested in groups.values():
            ref = cal.reference_frame
            base = dict(calibration_id=cal.identifier, reference_frame=ref, inliers=None, error_px=None)
            if mode == "fixed":
                for frame in requested:
                    result[frame] = {**base, "valid": True, "status": "fixed_user_confirmed",
                                     "reason": "", "H": cal.H.tolist()}
                continue
            reference = gray_at(ref)
            ref_H = cal.H @ np.linalg.inv(S)
            ref_mask = _mask(reference, ref_H, video, by_frame.get(ref))
            if ref in requested:
                result[ref] = {**base, "valid": True, "status": "reviewed_reference", "reason": "", "H": cal.H.tolist()}
            for direction in (-1, 1):
                needed = [f for f in requested if (f-ref)*direction > 0]
                if not needed:
                    continue
                end = min(needed) if direction < 0 else max(needed)
                route = sorted(set(range(ref+direction*step, end, direction*step)) | set(needed), reverse=direction < 0)
                previous, previous_H, total = reference, ref_H, np.eye(3)
                previous_index = ref
                for number, frame in enumerate(route, 1):
                    try:
                        current = gray_at(frame)
                        previous_mask = _mask(previous, previous_H, video, by_frame.get(previous_index))
                        current_mask = _mask(current, previous_H, video, by_frame.get(frame))
                        motion, quality = estimate_motion(previous, current, previous_mask, current_mask)
                        total = motion @ total
                        if number % refresh_every == 0:
                            direct, direct_quality = _anchor_match(reference, current, ref_mask, current_mask)
                            probes = np.asarray(cal.metadata["source_points"]) * [S[0,0], S[1,1]]
                            if np.max(np.linalg.norm(_project(probes, total)-_project(probes, direct), axis=1)) > 4:
                                raise ValueError("accumulated_drift_failed_anchor_check")
                            total, quality = direct, direct_quality
                        current_H = ref_H @ np.linalg.inv(total)
                        H_original = current_H @ S
                        if frame in needed:
                            result[frame] = {**base, **quality, "valid": True, "status": "tracked",
                                             "reason": "", "H": H_original.tolist(),
                                             "player_mask_available": frame in by_frame,
                                             "quality_pixel_space": [width, height]}
                        previous, previous_H, previous_index = current, current_H, frame
                        if number % 20 == 0 or frame == end:
                            progress(f"Alignment anchor {ref} -> {frame}; {quality['inliers']} inliers")
                    except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
                        reason = str(exc).splitlines()[0]
                        for pending in needed:
                            if (pending-frame)*direction >= 0:
                                result[pending] = {**base, "valid": False, "status": "alignment_failed",
                                                   "reason": reason, "failed_at_frame": frame}
                        progress(f"Alignment stopped at {frame}: {reason}. Add a reviewed anchor for that segment.")
                        break
    finally:
        cap.release()
    return result


def alignment_figure(video, calibrations, alignments, frame):
    import matplotlib.pyplot as plt
    record = alignments.get(frame, {"valid": False, "reason": "frame_not_aligned"})
    image = read_frame(video, frame)
    scale = min(960/video.width, 1.)
    size = (round(video.width*scale), round(video.height*scale))
    image = cv2.resize(image, size)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"Frame {frame}: {record.get('status', 'invalid')}")
    if record.get("valid"):
        cal = next(c for c in calibrations if c.identifier == record["calibration_id"])
        reference = cv2.resize(read_frame(video, cal.reference_frame), size)
        S = np.diag([size[0]/video.width, size[1]/video.height, 1.])
        warp = S @ np.linalg.inv(cal.H) @ np.asarray(record["H"]) @ np.linalg.inv(S)
        aligned = cv2.warpPerspective(image, warp, size)
        blend = cv2.addWeighted(reference, .5, aligned, .5, 0)
        axes[1].imshow(cv2.cvtColor(blend, cv2.COLOR_BGR2RGB))
        axes[1].set_title(f"Reference/current overlay: look for doubled court lines\n"
                          f"Inliers={record.get('inliers')}, median error={record.get('error_px')} px")
    else:
        axes[1].text(.05, .5, "No projection\n" + record.get("reason", "invalid"), transform=axes[1].transAxes, wrap=True)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    return fig
