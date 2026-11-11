"""Notebook-only UI, source selection and export glue; no CV algorithms.

The backend owns detection, calibration, tracking and projection. This module
keeps desktop clicks and notebook state testable without a running widget UI.
"""
from collections import Counter
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import base64
import json
import uuid

import cv2
import jsonschema
import numpy as np
import pandas as pd

from courtvision.backend.service import CourtVisionService
from courtvision.backend.contracts import FRAME_RESULT_SCHEMA, encoded_image, integer
from courtvision.backend.video_inputs import BASELINE, RIGHTS_STATEMENT, require_inference_source
from courtvision.court_registration_v2.core import digest, read_json
from courtvision.court_registration_v2.video_tracking import NAMES
from courtvision.video_paths import get_project_root
from tools.run_backend_demo import ANCHOR, PERMISSION, render


ROOT = get_project_root()
WEIGHTS = ROOT / "notebooks/analytics/yolo11n.pt"
WEIGHTS_SHA256 = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
PLAYER_COLUMNS = [
    "frame_index", "timestamp_seconds", "detection_index", "player_id", "identity_status",
    "registration_valid", "registration_status", "detector_source", "confidence",
    "foot_x", "foot_y", "u", "v", "mapping_status", "reasons", "warnings",
    "sensitivity_radius_local",
]
FRAME_COLUMNS = [
    "frame_index", "timestamp_seconds", "registration_status", "registration_valid",
    "reinitialization_required", "reasons", "detections", "detector_status",
]


def write_new_json(path, value):
    """Never overwrite an existing artifact, including on repeated cell runs."""
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def choose_video():
    """Native single-file dialog for a local VS Code kernel; no shell/copy/upload."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError as exc:
        raise RuntimeError('The file picker needs a local desktop Python kernel with Tk.') from exc
    root = None
    try:
        root = tk.Tk()
        root.withdraw()
        root.attributes('-topmost', True)
        selected = filedialog.askopenfilename(parent=root, title='Choose your basketball video',
            filetypes=[('Basketball video (MP4 / MOV)', '*.mp4 *.MP4 *.mov *.MOV')])
        if not selected:
            return None
        path = Path(selected).expanduser().resolve()
        if path.suffix.casefold() not in {'.mp4', '.mov'} or not path.is_file():
            raise ValueError('Choose an existing local MP4 or MOV recording.')
        require_inference_source(selected)
        require_inference_source(path)
        return path
    except tk.TclError as exc:
        raise RuntimeError('The file picker needs a local desktop Python kernel with Tk. '
                           'For a remote frontend, use the backend upload/session API.') from exc
    finally:
        if root is not None:
            root.destroy()


def decode_image(payload):
    image = cv2.imdecode(np.frombuffer(base64.b64decode(payload["base64"]), np.uint8),
                        cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Backend preview image could not be decoded.")
    return image


class PickerState:
    """Only display-to-native click conversion; no homography or projection."""

    def __init__(self, width, height, display_width, display_height, points=None):
        self.width, self.height = width, height
        self.dw, self.dh = display_width, display_height
        self.xy = [list(points[n][k] for k in ("x", "y")) for n in NAMES] if points else []

    def click(self, x, y):
        if len(self.xy) >= 4 or not (0 <= x < self.dw and 0 <= y < self.dh):
            return False
        # Same pixel-centre convention as backend.contracts.encoded_image.
        point = [(x + .5) * self.width / self.dw - .5,
                 (y + .5) * self.height / self.dh - .5]
        if not (0 <= point[0] < self.width and 0 <= point[1] < self.height):
            return False
        self.xy.append(point)
        return True

    def undo(self):
        if self.xy:
            self.xy.pop()

    def reset(self):
        self.xy.clear()

    def named(self):
        if len(self.xy) != 4:
            raise ValueError("Exactly four visible corners are required; do not infer hidden corners.")
        return {n: dict(x=float(p[0]), y=float(p[1]), visibility="visible")
                for n, p in zip(NAMES, self.xy)}

    def view(self, displayed_image):
        canvas = cv2.copyMakeBorder(displayed_image, 0, 125, 0, 0,
                                    cv2.BORDER_CONSTANT, value=(20, 20, 20))
        for i, (x, y) in enumerate(self.xy):
            q = (round((x + .5) * self.dw / self.width - .5),
                 round((y + .5) * self.dh / self.height - .5))
            cv2.circle(canvas, q, 7, (20, 255, 255), 2)
            cv2.putText(canvas, str(i + 1), (q[0] + 9, q[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, .75, (20, 255, 255), 2)
        next_label = NAMES[len(self.xy)] if len(self.xy) < 4 else "All four placed: Enter accepts draft"
        for i, text in enumerate([
            "Next: " + next_label,
            "1 baseline.side_0   2 baseline.side_1   3 freethrow.side_0   4 freethrow.side_1",
            "Left click | U / Backspace: undo | R: reset | Enter: accept draft | Esc: cancel",
            "Physical venue sides, not screen left/right. Acceptance is NOT calibration confirmation.",
        ]):
            cv2.putText(canvas, text, (10, self.dh + 24 + i * 27),
                        cv2.FONT_HERSHEY_SIMPLEX, .45, (240, 240, 240), 1)
        return canvas


def pick_corners(native_bgr, initial=None):
    """Blocking local desktop window. Window size is fixed for reliable clicks."""
    height, width = native_bgr.shape[:2]
    display_width = max(32, min(1280, width, round(width * 650 / height)))
    payload = encoded_image(native_bgr, display_width)
    displayed = decode_image(payload)
    state = PickerState(width, height, payload["width"], payload["height"], initial)
    title = "CourtVision four corners - press R to replace all; Esc cancels"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state.click(x, y)

    try:
        # AUTOSIZE: do not resize the client area after registering pixel coordinates.
        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(title, on_mouse)
        while True:
            cv2.imshow(title, state.view(displayed))
            key = cv2.waitKeyEx(30)
            if key == 27:
                return None
            if key in (8, ord("u"), ord("U")):
                state.undo()
            elif key in (ord("r"), ord("R")):
                state.reset()
            elif key in (10, 13) and len(state.xy) == 4:
                return state.named()
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                return None
    except cv2.error as exc:
        raise RuntimeError("OpenCV picker needs a local Windows desktop. Use the project "
                           ".venv kernel, not a remote/headless kernel. No points were confirmed.") from exc
    finally:
        try:
            cv2.destroyWindow(title)
        except cv2.error:
            pass


def render_with_warnings(frame, result):
    """Reuse existing demo renderer; add text only, never modify result coordinates."""
    canvas = cv2.copyMakeBorder(render(frame, result), 0, 90, 0, 0,
                                cv2.BORDER_CONSTANT, value=(20, 20, 20))
    counts = Counter(p["mapping_status"] for p in result["players"])
    text = [
        f"mapped={counts['mapped']} extrapolated={counts['mapped_extrapolated']} "
        f"rejected={counts['rejected']} | detector={result['detection']['status']}",
        "Registration: " + (", ".join(result["registration"]["reasons"]) or "valid (not metric accuracy)"),
        "Outside-paint positions are extrapolated. Bbox footpoints approximate floor contact. IDs unavailable.",
    ]
    for i, line in enumerate(text):
        cv2.putText(canvas, line, (12, 562 + 27 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    .52, (235, 235, 235), 1)
    return canvas


def player_rows(result):
    rows = []
    for index, p in enumerate(result["players"]):
        xy, foot = p["court_xy"], p["footpoint"]
        rows.append(dict(frame_index=result["frame_index"], timestamp_seconds=result["timestamp_seconds"],
                         detection_index=index, player_id=p["player_id"], identity_status=p["identity_status"],
                         registration_valid=result["registration"]["valid"],
                         registration_status=result["registration"]["status"],
                         detector_source=result["detection"]["source"], confidence=p["confidence"],
                         foot_x=None if foot is None else foot[0], foot_y=None if foot is None else foot[1],
                         u=None if xy is None else xy[0], v=None if xy is None else xy[1],
                         mapping_status=p["mapping_status"], reasons="; ".join(p["reasons"]),
                         warnings="; ".join(p["uncertainty"]["warnings"]),
                         sensitivity_radius_local=p["uncertainty"]["sensitivity_radius_local"]))
    return rows


class WalkthroughRun:
    """Thin, fail-closed notebook state around the public service methods."""

    def __init__(self, video_path, mode, *, rights_confirmed=False, declared_by=None):
        if mode not in {"A", "B"}:
            raise ValueError("Choose Mode A or B.")
        if not video_path:
            raise ValueError('Choose your video first.')
        require_inference_source(video_path)
        selected = Path(video_path).expanduser().resolve()
        if mode == "A" and selected != BASELINE.resolve():
            raise ValueError("Mode A is restricted to the verified IMG_3110 fixture.")
        if mode == "B" and rights_confirmed is not True:
            raise ValueError(RIGHTS_STATEMENT + ' Tick the declaration before opening your video.')
        if not WEIGHTS.is_file() or digest(WEIGHTS) != WEIGHTS_SHA256:
            raise ValueError("Verified local YOLO11n weights are missing or changed. No download attempted.")
        self.output = ROOT / "outputs/backend_walkthrough" / (
            datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:10])
        self.output.mkdir(parents=True, exist_ok=False)
        self.path, self.mode = selected, mode
        self.service = CourtVisionService(self.output / "service", player_weights=WEIGHTS)
        self.closed = False
        try:
            self.session = self.service.create_session(str(selected),
                rights_confirmed=rights_confirmed if mode == 'B' else False, declared_by=declared_by)
            if not self.session["detector_configured"]:
                raise RuntimeError("Real person detector unavailable: " + getattr(self.service.detector, "detail", ""))
        except Exception:
            self.service.close()
            self.closed = True
            raise
        self.sid = self.session["session_id"]
        self.reference_index = None
        self.points, self.orientation = {}, {}
        self.locked_orientation = None
        self.preview_result = None
        self.preview_signature = self.confirmed_signature = None
        self.attempt = None
        self.exports = {}
        write_new_json(self.output / "session.json", self.session)
        write_new_json(self.output / "inputs.json", dict(mode=mode, source=dict(path=str(selected), **self.session['video']),
                       weights=str(WEIGHTS), weights_sha256=WEIGHTS_SHA256,
                       admission=self.session['admission'],
                       purpose="Interactive backend inference only; no training"))

    def _idle(self):
        if self.closed:
            raise RuntimeError("This run is closed. Open a new selection in section 2.")
        status = self.service.get_session(self.sid)["processing"]["status"]
        if status in {"queued", "processing"}:
            raise RuntimeError("Processing is active. Wait before changing reference/calibration.")

    def signature(self):
        return json.dumps([self.reference_index, self.points, self.orientation], sort_keys=True, allow_nan=False)

    def invalidate_confirmation(self):
        self.service.reset_calibration(self.sid)
        self.preview_result = None
        self.preview_signature = self.confirmed_signature = None

    def reference(self, index, use_fixture=False):
        self._idle()
        integer(index, "reference frame", 0, self.session["video"]["total_frames"] - 1)
        self.invalidate_confirmation()
        self.reference_index, self.points = index, {}
        self.orientation = deepcopy(self.locked_orientation or {})
        image = self.service.get_frame(self.sid, index, max_width=None)
        if use_fixture:
            if self.mode != "A" or index != 0:
                raise ValueError("Court A fixture is only for Mode A, IMG_3110 frame 0.")
            seed, permission = read_json(ANCHOR), read_json(PERMISSION)
            record = next(r for r in permission["reviewed_images"] if r["frame_index"] == 0
                          and r["recording_id"] == "IMG_3110.MOV")
            if (seed["review_status"] != "reviewed" or not seed["reviewer"].strip()
                or seed["orientation"]["confirmed"] is not True
                or seed["orientation"]["visible_end"] != "end_0"
                or digest(ANCHOR) != record["annotation_sha256"]
                or seed["image"]["source"]["video_sha256"] != self.session["video"]["video_sha256"]
                or [seed["image"]["width"], seed["image"]["height"]] !=
                   [image["image"]["original_width"], image["image"]["original_height"]]):
                raise ValueError("Reviewed fixture identity/orientation/hash/grid check failed.")
            for name in NAMES:
                f = seed["features"]["end_0." + name]
                if f["state"] != "visible" or f["confirmed"] is not True or len(f["pixels"]) != 1:
                    raise ValueError("Fixture corner is not visible and confirmed: " + name)
                x, y = f["pixels"][0]
                self.points[name] = dict(x=x, y=y, visibility="visible")
            self.orientation = dict(visible_end="end_0", end_anchor=seed["orientation"]["end_0_anchor"],
                                    side_0_anchor=seed["orientation"]["side_0_anchor"],
                                    side_1_anchor="background wall/greenery side; opposite confirmed side_0 venue anchor")
        return image

    def set_draft(self, points, orientation):
        self._idle()
        self.invalidate_confirmation()
        if self.reference_index is None:
            raise ValueError("Load a reference frame first.")
        if self.locked_orientation is not None and orientation != self.locked_orientation:
            raise ValueError("Preserve physical anchors during reinitialization; a different end needs a new session.")
        self.points, self.orientation = deepcopy(points), deepcopy(orientation)

    def preview(self):
        self._idle()
        self.invalidate_confirmation()
        result = self.service.preview_calibration(self.sid, self.reference_index, self.points, self.orientation)
        self.attempt = self.output / ("calibration_" + uuid.uuid4().hex[:12])
        self.attempt.mkdir()
        (self.attempt / "preview.jpg").write_bytes(base64.b64decode(result["overlay_image"]["base64"]))
        write_new_json(self.attempt / "request.json", dict(frame_index=self.reference_index,
                       four_points=self.points, orientation=self.orientation))
        write_new_json(self.attempt / "preview.json", {k: v for k, v in result.items() if k != "overlay_image"})
        self.preview_result, self.preview_signature = result, self.signature()
        return result

    def confirm(self, reviewer, orientation_confirmed):
        self._idle()
        if self.preview_result is None or self.signature() != self.preview_signature:
            raise ValueError("Preview is missing/stale. Preview the current draft before confirming.")
        result = self.service.confirm_calibration(self.sid, preview_id=self.preview_result["preview_id"],
                         reviewer=reviewer, orientation_confirmed=orientation_confirmed)
        self.service.save_calibration(self.sid)
        self.confirmed_signature = self.signature()
        self.locked_orientation = deepcopy(self.orientation)
        write_new_json(self.attempt / ("confirmation_" + uuid.uuid4().hex[:8] + ".json"), result)
        return result

    def process(self, end_frame, allow_long=False):
        self._idle()
        if self.confirmed_signature is None or self.signature() != self.confirmed_signature:
            raise ValueError("Explicit confirmation of the current preview is required before processing.")
        integer(end_frame, "end frame", self.reference_index, self.session["video"]["total_frames"] - 1)
        count = end_frame - self.reference_index + 1
        if count > 600 and not allow_long:
            raise ValueError(f"Requested {count} frames. Explicitly enable the long-run acknowledgement or shorten the range.")
        # No external boxes: the service executes the configured real local detector.
        return self.service.process_video(self.sid, end_frame=end_frame, background=True)

    def export(self, csv=False):
        self._idle()
        self.service._guard(self.service._session(self.sid), strong=True)
        run = self.service.get_session(self.sid)["processing"]
        if run["status"] == "not_started":
            raise ValueError("No processing run to export.")
        if run["run_id"] in self.exports:
            bundle = self.exports[run["run_id"]]
            if csv:
                self.export_csv(bundle)
            return bundle
        destination = self.output / (run["run_id"] + "_export_" + uuid.uuid4().hex[:8])
        destination.mkdir(exist_ok=False)
        cap = cv2.VideoCapture(str(self.path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, run["requested_range"][0])
        writer = None
        frame_rows, people = [], []
        mapped, detection, reasons = Counter(), Counter(), Counter()
        snapshots = []
        validator = jsonschema.Draft202012Validator(FRAME_RESULT_SCHEMA)
        try:
            with (destination / "frame_results.jsonl").open("x", encoding="utf-8") as stream:
                for offset in range(run["processed_frames"]):
                    index = run["requested_range"][0] + offset
                    result = self.service.get_frame_results(self.sid, index)
                    validator.validate(result)
                    stream.write(json.dumps(result, allow_nan=False) + "\n")
                    ok, frame = cap.read()
                    if not ok:
                        raise RuntimeError(f"Export decode failed at frame {index}; backend JSON is preserved.")
                    shown = render_with_warnings(frame, result)
                    if writer is None:
                        writer = cv2.VideoWriter(str(destination / "source_and_court.mp4"),
                            cv2.VideoWriter_fourcc(*"mp4v"), self.session["video"]["fps"],
                            (shown.shape[1], shown.shape[0]))
                        if not writer.isOpened():
                            raise RuntimeError("MP4 encoder unavailable; backend JSON remains available.")
                    writer.write(shown)
                    detection.update([result["detection"]["status"]])
                    mapped.update(p["mapping_status"] for p in result["players"])
                    for p in result["players"]:
                        reasons.update(p["reasons"])
                    people.extend(player_rows(result))
                    frame_rows.append(dict(frame_index=index, timestamp_seconds=result["timestamp_seconds"],
                        registration_status=result["registration"]["status"], registration_valid=result["registration"]["valid"],
                        reinitialization_required=result["registration"]["reinitialization_required"],
                        reasons="; ".join(result["registration"]["reasons"]), detections=len(result["players"]),
                        detector_status=result["detection"]["status"]))
                    if index in {0, 60, 118, 150, run["requested_range"][0], run["last_processed_frame"]}:
                        cv2.imwrite(str(destination / f"frame_{index:06d}.jpg"), shown)
                        write_new_json(destination / f"frame_{index:06d}.json", result)
                        snapshots.append(shown)
        finally:
            cap.release()
            if writer is not None:
                writer.release()
        if snapshots:
            cv2.imwrite(str(destination / "contact_sheet.jpg"), np.vstack(snapshots))
        summary = dict(run=run, source=self.session["video"], mode=self.mode,
            detector_weights=str(WEIGHTS), detector_weights_sha256=WEIGHTS_SHA256,
            player_observations=sum(mapped.values()), mapping_statuses=dict(mapped),
            rejection_reasons=dict(reasons), detection_frame_statuses=dict(detection),
            schema_validated_frames=len(frame_rows), stable_player_ids=False,
            units="unitless", physical_accuracy_verified=False)
        write_new_json(destination / "summary.json", summary)
        bundle = dict(directory=destination, summary=summary,
                      frames=pd.DataFrame(frame_rows, columns=FRAME_COLUMNS),
                      players=pd.DataFrame(people, columns=PLAYER_COLUMNS),
                      video=destination / "source_and_court.mp4")
        self.exports[run["run_id"]] = bundle
        if csv:
            self.export_csv(bundle)
        return bundle

    @staticmethod
    def export_csv(bundle):
        for name in ("frames", "players"):
            path = bundle["directory"] / f"{name}.csv"
            if not path.exists():
                bundle[name].to_csv(path, index=False, na_rep="")  # missing coordinates stay blank, never zero

    def close(self):
        if not self.closed:
            self.service.close()
            self.closed = True
