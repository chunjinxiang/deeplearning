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
from courtvision.backend.contracts import FRAME_RESULT_SCHEMA, encoded_image, integer, SESSION_LOCAL_ORIENTATION
from courtvision.backend.video_inputs import BASELINE, require_inference_source
from tools.backend_range_controls import FrameRangeControls, selected_range
from courtvision.backend.rendering import render_frame, DISPLAY_TEMPLATE
from courtvision.backend.playback import prepare_playback
from courtvision.court_registration_v2.core import digest, read_json
from courtvision.court_registration_v2.video_tracking import NAMES
from courtvision.video_paths import get_project_root
from tools.run_backend_demo import ANCHOR, PERMISSION
from tools.calibration_picker import (PickerState, pick_corners, calibration_preview,
    GUIDE_NAMES, LABELS, display_size)


ROOT = get_project_root()
WEIGHTS = ROOT / "notebooks/analytics/yolo11n.pt"
WEIGHTS_SHA256 = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
PLAYER_COLUMNS = [
    "frame_index", "timestamp_seconds", "detection_index", "player_id", "identity_status",
    "registration_valid", "registration_status", "detector_source", "confidence",
    "foot_x", "foot_y", "u", "v", "mapping_status", "reasons", "warnings",
    "sensitivity_radius_local", "association_id", "association_status", "association_reliable",
    "estimated_u", "estimated_v", "estimate_status", "estimate_reasons",
    "x1", "y1", "x2", "y2", "track_label",
]
FRAME_COLUMNS = [
    "frame_index", "timestamp_seconds", "registration_status", "registration_valid",
    "reinitialization_required", "reasons", "detections", "detector_status",
    "detector_post_nms", "preserved_observations", "valid_boxes", "mapped", "rejected",
    "extrapolated", "associated", "estimates", "contact_suppressed", "source_boxes", "display_positions", "court_markers", "outside_display", "lost_tracks",
]
TRACK_COLUMNS = ["frame_index", "id", "label", "status", "observed",
    "last_observed_frame", "seconds_since_observation"]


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


def choose_shot_json():
    """Read bounded JSON data from a native picker; never load executable models."""
    import tkinter as tk
    from tkinter import filedialog
    from courtvision.backend.shot_events import MAX_IMPORT_BYTES
    root=None
    try:
        root=tk.Tk();root.withdraw();root.attributes('-topmost',True)
        filename=filedialog.askopenfilename(parent=root,title='Import teammate shot events JSON',
                                           filetypes=[('Shot event JSON','*.json')])
        if not filename:return None
        path=Path(filename).resolve()
        if path.suffix.casefold()!='.json' or not path.is_file() or path.stat().st_size>MAX_IMPORT_BYTES:
            raise ValueError('Choose a JSON file no larger than 8 MiB.')
        with path.open('rb') as stream:data=stream.read(MAX_IMPORT_BYTES+1)
        if len(data)>MAX_IMPORT_BYTES:raise ValueError('Shot JSON exceeds 8 MiB.')
        return json.loads(data)
    except tk.TclError as exc:
        raise RuntimeError('JSON selection needs a local desktop kernel; the frontend can use the shot import API.') from exc
    finally:
        if root is not None:root.destroy()


def user_error(exc):
    """Short recovery instructions; raw contracts remain available in diagnostics."""
    messages = {
        'invalid_calibration': 'The four corners do not make a usable paint outline. Open "Choose or correct corners", select A, B, C or D, and click its correct position. Trace around the paint; do not cross the edges. If a corner is hidden or the paint is too small, choose a clearer frame.',
        'invalid_orientation': 'Use the guided A/B/C/D corner picker for this video, then preview again.',
        'corner_identity_confirmation_required': 'Compare with the saved corner guide, then tick the box confirming that A/B/C/D are the same physical corners. For another basket, open a new session.',
        'orientation_conflict': 'Keep the same basket and A/B/C/D corner identities. Open a new session for a different basket.',
        'stale_preview': 'Your preview changed. Click Preview calibration again, check it, and confirm.',
        'confirmation_required': 'Check the preview, tick the confirmation box, then click Confirm calibration.',
        'calibration_not_confirmed': 'Preview the four corners and explicitly confirm before running.',
        'source_restricted': 'This is a protected or excluded project recording. Choose another authorized video; a rights declaration cannot override the restriction.',
        'source_changed': 'The video file changed. Open it as a new session and select its corners again.',
        'session_busy': 'Processing is still running. Refresh its progress and wait before changing corners.',
        'frame_not_processed': 'There is no current result for this frame. Run and collect the confirmed segment first.',
        'frame_decode_failed': 'This frame could not be read. Choose another readable reference or a valid recording.',
    }
    return messages.get(getattr(exc, 'code', None), str(exc))


def render_with_warnings(frame, result, *, debug=False, shot_events=None):
    return render_frame(frame, result, debug=debug, shot_events=shot_events)


def player_rows(result):
    rows = []
    for index, p in enumerate(result["players"]):
        xy, foot = p["court_xy"], p["footpoint"]
        association=p.get('association',{});estimate=p.get('position_estimate',{})
        estimated=estimate.get('court_xy')
        box=p['xyxy'] or [None]*4
        rows.append(dict(frame_index=result["frame_index"], timestamp_seconds=result["timestamp_seconds"],
                         detection_index=index, player_id=p["player_id"], identity_status=p["identity_status"],
                         registration_valid=result["registration"]["valid"],
                         registration_status=result["registration"]["status"],
                         detector_source=result["detection"]["source"], confidence=p["confidence"],
                         foot_x=None if foot is None else foot[0], foot_y=None if foot is None else foot[1],
                         u=None if xy is None else xy[0], v=None if xy is None else xy[1],
                         mapping_status=p["mapping_status"], reasons="; ".join(p["reasons"]),
                         warnings="; ".join(p["uncertainty"]["warnings"]),
                         sensitivity_radius_local=p["uncertainty"]["sensitivity_radius_local"],
                         association_id=association.get('id'), association_status=association.get('status'),
                         association_reliable=association.get('reliable',False),
                         estimated_u=None if estimated is None else estimated[0],
                         estimated_v=None if estimated is None else estimated[1],
                         estimate_status=estimate.get('status'),estimate_reasons='; '.join(estimate.get('reasons',[])),
                         x1=box[0],y1=box[1],x2=box[2],y2=box[3],track_label=association.get('label')))
    return rows


class WalkthroughRun:
    """Thin, fail-closed notebook state around the public service methods."""

    def __init__(self, video_path, mode, *, rights_confirmed=False, declared_by=None, output_root=None):
        if mode not in {"A", "B"}:
            raise ValueError("Choose Mode A or B.")
        if not video_path:
            raise ValueError('Choose your video first.')
        require_inference_source(video_path)
        selected = Path(video_path).expanduser().resolve()
        if mode == "A" and selected != BASELINE.resolve():
            raise ValueError("Mode A is restricted to the verified IMG_3110 fixture.")
        if not WEIGHTS.is_file() or digest(WEIGHTS) != WEIGHTS_SHA256:
            raise ValueError("Verified local YOLO11n weights are missing or changed. No download attempted.")
        self.output = Path(output_root or ROOT / "outputs/backend_walkthrough") / (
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

    def set_draft(self, points, orientation=None):
        self._idle()
        self.invalidate_confirmation()
        if self.reference_index is None:
            raise ValueError("Load a reference frame first.")
        if orientation is None:
            orientation = deepcopy(self.locked_orientation or
                (SESSION_LOCAL_ORIENTATION if self.mode == 'B' else self.orientation))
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

    def identity_guide(self):
        reference = self.service.get_session(self.sid).get('orientation_reference')
        if reference is None:
            return None
        frame = decode_image(self.service.get_frame(self.sid, reference['frame_index'], max_width=None)['image'])
        dw, dh = display_size(frame)
        return PickerState(frame.shape[1], frame.shape[0], dw, dh, reference['points']).annotated(frame)

    def confirm(self, reviewer=None, orientation_confirmed=False, *, same_corners_confirmed=False):
        self._idle()
        if self.preview_result is None or self.signature() != self.preview_signature:
            raise ValueError("Preview is missing/stale. Preview the current draft before confirming.")
        result = self.service.confirm_calibration(self.sid, preview_id=self.preview_result["preview_id"],
                         reviewer=reviewer, orientation_confirmed=orientation_confirmed,
                         same_corners_confirmed=same_corners_confirmed)
        self.service.save_calibration(self.sid)
        self.confirmed_signature = self.signature()
        self.locked_orientation = deepcopy(self.orientation)
        write_new_json(self.attempt / ("confirmation_" + uuid.uuid4().hex[:8] + ".json"), result)
        return result

    def process(self, end_frame, allow_long=False):
        self._idle()
        if self.confirmed_signature is None or self.signature() != self.confirmed_signature:
            raise ValueError("Explicit confirmation of the current preview is required before processing.")
        count = selected_range(self.session['video'], self.reference_index, end_frame)['selected_frames']
        if count > 600 and not allow_long:
            raise ValueError(f"Requested {count} frames. Explicitly enable the long-run acknowledgement or shorten the range.")
        # No external boxes: the service executes the configured real local detector.
        return self.service.process_video(self.sid, end_frame=end_frame, background=True)

    def export(self, csv=False, *, shot_bundle=None):
        self._idle()
        self.service._guard(self.service._session(self.sid), strong=True)
        run = self.service.get_session(self.sid)["processing"]
        if run["status"] == "not_started":
            raise ValueError("No processing run to export.")
        if shot_bundle is not None and (shot_bundle['run_id']!=run['run_id'] or shot_bundle['source_sha256']!=self.session['video']['video_sha256']):
            raise ValueError('Shot results belong to another source or run.')
        key=run['run_id']+(':'+shot_bundle['analysis_id'] if shot_bundle else '')
        if key in self.exports:
            bundle = self.exports[key]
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
        snapshots = [];track_rows=[]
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
                    shown = render_frame(frame,result,shot_events=shot_bundle['events'] if shot_bundle else None)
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
                    track_rows.extend(dict(frame_index=index,**t) for t in result.get('tracks',[]))
                    frame_rows.append(dict(frame_index=index, timestamp_seconds=result["timestamp_seconds"],
                        registration_status=result["registration"]["status"], registration_valid=result["registration"]["valid"],
                        reinitialization_required=result["registration"]["reinitialization_required"],
                        reasons="; ".join(result["registration"]["reasons"]), detections=len(result["players"]),
                        detector_status=result["detection"]["status"],**result.get('counts',{})))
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
        write_new_json(destination/'tracks.json',track_rows)
        pd.DataFrame(track_rows,columns=TRACK_COLUMNS).to_csv(destination/'tracks.csv',index=False)
        if shot_bundle is not None:
            write_new_json(destination/'shot_events.json',shot_bundle)
            pd.DataFrame(shot_bundle['events'],columns=['shot_id','release_frame','release_timestamp',
                'outcome_frame','outcome_timestamp','outcome','confidence','outcome_source','shooter_track_id',
                'release_court_xy','association_status','mapping_status','evidence']).to_csv(destination/'shot_events.csv',index=False)
        playback=prepare_playback(destination / 'source_and_court.mp4',len(frame_rows),
            self.session['video']['fps'],(1500,650)) if frame_rows else None
        summary = dict(run=run, source=self.session["video"], mode=self.mode,
            detector_weights=str(WEIGHTS), detector_weights_sha256=WEIGHTS_SHA256,
            player_observations=sum(mapped.values()), mapping_statuses=dict(mapped),
            rejection_reasons=dict(reasons), detection_frame_statuses=dict(detection),
            schema_validated_frames=len(frame_rows), stable_player_ids=False, local_track_ids=True,
            association_scope='conservative run-local IDs with short-gap recovery; not global identity',
            display_template=DISPLAY_TEMPLATE, playback=playback,
            shot_counts=dict(Counter(e['outcome'] for e in shot_bundle['events'])) if shot_bundle else None,
            units="unitless", physical_accuracy_verified=False)
        write_new_json(destination / "summary.json", summary)
        bundle = dict(directory=destination, summary=summary,
                      frames=pd.DataFrame(frame_rows, columns=FRAME_COLUMNS),
                      players=pd.DataFrame(people, columns=PLAYER_COLUMNS),
                      video=Path(playback['video']) if playback else destination / 'source_and_court.mp4',
                      playback=playback,shots=shot_bundle)
        self.exports[key] = bundle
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
