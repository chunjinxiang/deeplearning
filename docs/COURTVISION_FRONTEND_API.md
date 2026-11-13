# CourtVision frontend/backend handoff — API 1.0

The frontend selects a video, obtains a frame, supplies four **named native-pixel** paint corners, reviews the projected overlay, and explicitly confirms it. The backend owns calibration, frame decoding, guarded court tracking, detection, and player projection. No computer-vision implementation is needed in React/Vue.

## Run locally

From the project root, using the existing CourtVision Python environment:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-backend.txt
$env:COURTVISION_PLAYER_WEIGHTS = (Resolve-Path 'notebooks/analytics/yolo11n.pt').Path
.venv\Scripts\python.exe -m uvicorn courtvision.backend.http_api:create_app --factory --host 127.0.0.1 --port 8000 --workers 1
```

Only configure weights that already exist and contain a person/player class. Omit `COURTVISION_PLAYER_WEIGHTS` to run registration without a detector or to supply external detections. Weights are **never downloaded**. The tested checkpoint is the local COCO-person YOLO11n, not a basketball-role or player-identity model. An existing `courtvision.core.YOLODetector` can instead be wrapped by `ExistingDetectorAdapter` in Python.

The implementation was tested without changing `.venv`: HTTP dependencies are installed in `outputs/backend_mvp_20261110/runtime`. In this checkout, the already-prepared server command is:

```powershell
$env:COURTVISION_PLAYER_WEIGHTS = (Resolve-Path 'notebooks/analytics/yolo11n.pt').Path
outputs\backend_mvp_20261110\runtime\Scripts\python.exe -B -m uvicorn courtvision.backend.http_api:create_app --factory --host 127.0.0.1 --port 8000 --workers 1
```

This isolated runtime shares the existing numerical libraries through a `.pth` file; recreate/install requirements when moving to another machine. Swagger UI: `http://127.0.0.1:8000/docs`; OpenAPI: `/openapi.json`. CORS permits localhost/127.0.0.1 ports 3000 and 5173. This is a **local single-worker prototype** with in-memory sessions, not an authenticated public service. Use one worker; multiple workers do not share sessions. A public deployment needs authentication, durable job/session storage, quotas, and upload lifecycle management.

## Architecture and reuse

```text
Frontend / Python caller
  -> CourtVisionService (sessions, source hashes, confirmation, JSONL results)
  -> FrameProcessor (consecutive timestamped frames)
     -> shared RegistrationTracker (same rules as successful baseline)
     -> local / existing / external detector adapter
     -> bottom-center footpoint -> valid homography -> unitless coordinates
```

`courtvision/court_registration_v2/video_tracking.py` contains the extracted original tracker. The research runner imports it too; there are no competing tracker implementations. Its LK forward/backward checks, patch correlation, floor support, RANSAC and reserved-point checks, camera-cut checks, geometric rejection thresholds, and failure latch are unchanged. Detector boxes exclude moving person regions where available. Missing detections are explicitly reported; no static-camera fallback is substituted.

Existing `video_paths`, `shot_chart.inspect_video/read_frame`, `court_registration_v2.core.fit_homography`, and `core.Detection.floor_contact` are reused. Legacy integration notebooks, metric mapping modules, teammate scoring, training gates, and reviewed annotations are not changed. The new causal temporal adapter reuses the existing identity module's shirt descriptor and IoU helpers. The batch identity routine is not invoked: its backfill would change already published frames.

## Public Python interface

```python
from courtvision.backend import CourtVisionService, BackendError

service = CourtVisionService(player_weights="notebooks/analytics/yolo11n.pt")
session = service.create_session("IMG_3110.MOV")
sid = session["session_id"]
image = service.get_frame(sid, 0, max_width=1280)
preview = service.preview_calibration(sid, frame_index, four_points)  # guided session-local convention
service.confirm_calibration(sid, preview_id=preview["preview_id"],
                            orientation_confirmed=True)
saved = service.save_calibration(sid)
run = service.process_video(sid, end_frame=150)  # synchronous; background=True also available
result = service.get_frame_results(sid, 150)
service.close()  # waits for the current job
```

All operations return JSON-compatible dictionaries. `get_session(sid)` supplies progress. `BackendError.response()` provides the same error body as HTTP. `load_calibration(sid, calibration_id)` returns a **new preview** and requires confirmation again. The saved record may be loaded into a new session after restarting the server.

## HTTP endpoints

| Method / route | Action |
|---|---|
| `GET /health` | Service readiness, not registration validity |
| `POST /videos?filename=game.MOV` | Raw binary upload; returns `video_source` token |
| `POST /sessions` | Select a local filename or upload token; inspect metadata/hash |
| `GET /sessions/{sid}` | Video metadata, calibration state, job progress |
| `GET /sessions/{sid}/frames/{frame}` | JPEG/base64 frame plus native/display dimensions |
| `POST /sessions/{sid}/calibration/preview` | Validate corners and return paint overlay |
| `POST /sessions/{sid}/calibration/reset` | Clear calibration/current results; retain physical anchors |
| `POST /sessions/{sid}/calibration/confirm` | Activate exactly the current preview |
| `POST /sessions/{sid}/process` | Queue processing; HTTP 202 |
| `GET /sessions/{sid}/results/{frame}` | Current run's per-frame registration/player result |
| `POST /sessions/{sid}/calibrations` | Save immutable confirmed calibration |
| `POST /sessions/{sid}/calibrations/{id}/load` | Validate source identity; return new preview |
| `GET /schemas/frame-result` | Versioned JSON Schema for results |

### Video input and frame display

Select one project video:

```json
{"video_source": "IMG_3110.MOV"}
```

Bare filenames resolve in `data/videos`, independently of the shell working directory. HTTP paths are confined to the configured video root and backend upload directory. The Python service also accepts explicit absolute paths for authorized local inputs. Existing project scope exclusions are respected.

The fixed IMG_3110 baseline above uses its existing reviewed evidence. User-provided inference sources can be opened without a separate rights checkbox:

```json
{"video_source": "uploads/<unique>_game.mp4"}
```

In Python, use `service.create_session(absolute_path)`. An optional `declared_by` string is stored as a `session_label` when no rights attestation was supplied. Default admission is `kind="user_provided"`, `rights_attestation="not_provided"`, with timestamp, source SHA256, `scope="inference_only"` and `grants_dataset_eligibility=false`. It contains no fabricated `affirmed`, `statement`, declarant or historical evidence. The record persists in `admission.json`.

For compatibility, a caller that actually obtains an explicit affirmation may still send `rights_confirmed: true` and an optional `declared_by`; that creates the existing `user_declaration` record. Never infer this flag from selecting/uploading/opening a file. False/omitted does not claim verified legal permission or a denial of rights.

Ordinary new videos need no research registry entry or reviewed annotation. Existing quarantine, explicit exclusion and protected held-out identities remain blocked by name and SHA256 before decoding, including renamed/reuploaded copies. Optional attestation cannot override those checks. Admission does not grant dataset eligibility or alter research provenance. An unverified training license alone is not an inference whitelist rule.

Alternatively `POST /videos?filename=game.mp4` with the file itself as the request body and `Content-Type: application/octet-stream`. The response includes `video_source: "uploads/<unique>_game.mp4"`; submit that token to `/sessions`. Uploads stream to disk with an 8 GiB default limit (bounded by both `create_app` and the service limit). Upload receipt does not prove video validity; session creation checks actual first-frame decoding, native resolution, positive FPS/frame count, size and stable source identity. Native dimensions are limited to 8192 per side and 8192 x 4320 total pixels. Later decode/tracking failures stop processing. Failed/interrupted/restricted uploads have their partial files removed. No pre-existing video is overwritten or deleted.

Initialize the frontend with **no corner coordinates** for each new video. Users select a suitable reference, click four guided corners A-B-C-D around the paint perimeter, inspect the preview and explicitly confirm. No basket-end dropdown or physical-anchor text fields are required for user inference. Readability alone does not establish suitable geometry or successful mapping.

Session metadata includes `video_sha256`, `width`, `height`, `fps`, `total_frames`, `filename`, `duration_seconds`, `duration_is_estimate: true` and `frame_count_source: "container_metadata"`. Duration is total frames / reported FPS; it is an estimate of video time, not processing runtime or a verified variable-frame-rate timeline. Missing/nonfinite/nonpositive metadata and fractional frame counts are rejected with `invalid_video_metadata`; the notebook disables selection instead of inventing counts. Indexed MP4/MOV admission reads one frame and does not scan all decoded frames. Existing source hashing still reads file bytes. Corruption or inaccurate counts discovered during later decoding stop the run. Frame responses include `timestamp_seconds`, `source_sha256` and `image`:

```json
{
  "mime_type": "image/jpeg", "base64": "...",
  "width": 1280, "height": 720,
  "original_width": 3840, "original_height": 2160,
  "display_to_original": {"scale_x": 3.0, "scale_y": 3.0, "offset_x": 0, "offset_y": 0}
}
```

Display `data:image/jpeg;base64,<base64>`. The backend does not add padding. If CSS uses `object-fit: contain`, first remove the CSS letterbox offsets and convert the click to the encoded image grid. Coordinates refer to **pixel centers**:

```javascript
// e.offsetX/Y here must be relative to the whole canvas, not a nested element.
// contentLeft/Top and contentWidth/Height describe the rendered IMAGE rectangle.
const encodedX = (e.offsetX - contentLeft) * image.width / contentWidth - 0.5;
const encodedY = (e.offsetY - contentTop) * image.height / contentHeight - 0.5;
const nativeX = (encodedX + 0.5) * image.original_width / image.width - 0.5;
const nativeY = (encodedY + 0.5) * image.original_height / image.height - 0.5;
```

Reject clicks in CSS padding or outside `[0,width-1] × [0,height-1]`. Keep floating-point coordinates. Do not scale twice or submit screen/window coordinates. To draw a returned native point on the CSS image rectangle, use `contentLeft + (nativeX + 0.5) * contentWidth / original_width` (and similarly for y).

### Four named corners, preview, confirmation

Example **synthetic 320×240 fixture**; these are not coordinates to reuse on another video:

```json
{
  "frame_index": 0,
  "four_points": {
    "paint_baseline.side_0": {"x": 80, "y": 65, "visibility": "visible"},
    "paint_baseline.side_1": {"x": 240, "y": 65, "visibility": "visible"},
    "paint_freethrow.side_0": {"x": 80, "y": 170, "visibility": "visible"},
    "paint_freethrow.side_1": {"x": 240, "y": 170, "visibility": "visible"}
  }
}
```

Omitting `orientation` selects `{"kind":"session_local","convention":"paint_perimeter_v1"}`; that record can also be supplied explicitly. It describes the clicking convention, not invented venue provenance. The existing four semantic names and unitless coordinate contract are unchanged:

| Guided click | Physical instruction | Internal name | Local coordinate |
|---|---|---|---|
| A | Either paint corner on the basket baseline | `paint_baseline.side_0` | (0, 0) |
| B | Follow that same long side to the free-throw line | `paint_freethrow.side_0` | (0, 1) |
| C | Cross the free-throw line to the opposite corner | `paint_freethrow.side_1` | (1, 1) |
| D | Follow the other long side back to the basket baseline | `paint_baseline.side_1` | (1, 0) |

Dictionary order is irrelevant. The internal ordered matrix rows remain A,D,B,C. The user's first A defines the physical starting corner within the session; it can appear on either screen side. A-B defines `side_0`. Later frames retain those physical identities even when the camera turns. The diagram's screen arrangement is not a rule for the source image.

Existing legacy orientation records containing `visible_end`, `end_anchor`, `side_0_anchor` and `side_1_anchor` are still accepted and validated. Mode A supplies its reviewed record unchanged. Research annotation formats and their validation are not relaxed.

All four corners must be visible and independently selectable. Use consistent boundary edges; select a clearer frame if a corner is hidden. The backend checks bounds, uniqueness, convex/nondegenerate perimeter ordering, spatial support and homography validity. These checks **cannot prove the selected lines are the actual court landmarks**, or establish physical corner identity automatically.

The preview response contains `preview_id`, `overlay_image`, native `overlay_polylines`, `geometry`, `orientation`, `coordinate_system`, and `confirmation_required: true`. Its outline is only the locally calibrated paint, not an invented FIBA/NBA full court. Four fitted residuals are not independent accuracy evidence.

Confirm with:

```json
{"preview_id":"p_<returned identifier>","orientation_confirmed":true}
```

`reviewer` is optional (omitted/null/blank means no label); a supplied legacy label is preserved. Saved inference confirmations record `confirmation_actor={kind: "session_user", session_id: ...}` separately from historical research review. No identity or review provenance is invented. `orientation_confirmed: true` remains mandatory, including reinitialization.

Changing a preview invalidates the previous preview token. Loading or creating a new preview disables processing until confirmed. Physical orientation must stay identical within a session; a genuinely different basket end needs a new session.

The first confirmed frame and its labeled points are retained as `orientation_reference` in session/preview responses and saved to the session's `orientation_reference.json`. Show that saved labeled frame beside the new reference (fetch its `frame_index` with the existing frame endpoint). Do not prefill its coordinates on the new frame. For subsequent session-local confirmations, the operator must compare the guide and additionally send `same_corners_confirmed: true`; otherwise confirmation returns `corner_identity_confirmation_required`. The reference remains unchanged across resets and later confirmations. A user must start a new session if the same physical corners cannot be identified.

```json
{"preview_id":"p_<new preview>","orientation_confirmed":true,"same_corners_confirmed":true}
```

Even a rejected new calibration draft clears the previous calibration and current result access. On reference/point edits, call `POST /sessions/{sid}/calibration/reset` (Python: `reset_calibration(sid)`) and clear rendered player dots. Saved exports remain available separately.

### Processing and progress

```json
{"end_frame":150}
```

`end_frame` is inclusive. Omit it to process through the video's last frame. Processing starts at the **confirmed reference frame**, which can be any suitable frame. An earlier prefix is explicitly reported as unprocessed; backward tracking is not implemented. No silent frame cap. The demo CLI's 150-frame cap is only a deliberate short integration fixture.

The notebook always sends an explicit end: its default is `min(reference_frame + 150, total_frames - 1)`. Opening a video starts no job. It enforces `0 <= start <= end < total_frames` and requires acknowledgment for more than 600 frames. Start is the shared calibrated reference control; changing it revokes confirmation. The video panel and range bounds refresh on each new source. Frontends should use the same bounded selection rather than omit `end_frame` inadvertently.

Progress is `processed_frames / (requested_range[1] - requested_range[0] + 1)`; multiply by 100 for percentage. Display the absolute selected indices and total video frames separately. Processed video time is approximately `processed_frames / fps`. A stopped run can finish below 100%; do not relabel it as successful completion. These calculations do not estimate wall-clock completion time.

Poll `GET /sessions/{sid}` for `processing.status`, `requested_range`, `processed_frames`, `last_processed_frame`, accepted/rejected counts, `error`, and `run_id`. HTTP processing runs in a single background queue. Results are streamed to JSONL, with a per-frame offset index; video images are not accumulated in memory. Uploaded external detection dictionaries are held in memory, so prefer the detector adapter for long recordings. Source hashing can take time before the job is accepted. Changing calibration while processing returns `session_busy`.

Run states: `not_started`, `queued`, `processing`, `completed`, `reinitialization_required`, `failed`. `completed` means the requested inclusive range was processed, not that every detection mapped successfully. A shorter previous run is never reused to satisfy a longer request. A new run starts from the confirmed anchor and produces new artifacts.

On registration rejection, the failing frame is saved with **null homographies and null player coordinates**; processing stops. Pick a suitable new frame, preview fresh named points, confirm, and start a new run. Do not retain previous player dots as current positions. Previously saved run artifacts remain on disk; the session's result endpoint always refers to its current run.

### External detections and per-frame results

The optional processing body accepts native-pixel boxes keyed by absolute frame index:

```json
{"end_frame":0,"external_detections":{"0":[
  {"xyxy":[140,85,180,117.5],"confidence":0.9,"player_id":"track_7"}
]},"detection_source":"external"}
```

Use `detection_source: "fixture"` for artificial demonstration boxes. `player_id` can be omitted/null. IDs are passed through, never generated from detection order. An explicit empty list means the detector observed no people; a missing frame key means detections are unavailable for that frame. Supplying external detections disables local inference for that run. Native `xyxy` boxes must be finite, in bounds and nondegenerate; confidence is in `[0,1]`.

Example result excerpt for that synthetic calibration:

```json
{
  "schema_version":"1.0", "frame_index":0, "timestamp_seconds":0.0,
  "registration":{"status":"initialized","valid":true,"reinitialization_required":false},
  "detection":{"status":"available","source":"external"},
  "players":[{
    "player_id":"track_7", "identity_status":"externally_supplied", "confidence":0.9,
    "xyxy":[140,85,180,117.5], "footpoint":[160,117.5], "court_xy":[0.5,0.5],
    "mapping_status":"mapped", "reasons":[], "source":"external",
    "uncertainty":{"method":"bounding_box_bottom_center","calibrated_probability":false}
  }]
}
```

This is an excerpt; complete results also include source/run/calibration IDs, coordinate metadata, both homographies, ordered paint corners, tracker quality evidence and uncertainty details. Full examples are in `outputs/backend_mvp_20261110/demo/frame_000000.json`; the authoritative schema is `/schemas/frame-result`.

Registration states are `initialized`, `accepted`, `rejected`, `reinitialization_required`. Quality residuals and FB errors are in the **tracking grid** (up to 1280 pixels wide), while boxes, footpoints and projected corners are native pixels. Matrices in frame results map native pixels ↔ local coordinates. Quality evidence is not a calibrated confidence probability.

Detection states: `available`, `detector_unavailable`, `detector_error`. Unavailable/failed detectors return no fabricated players and warn that person exclusion was unavailable. Generic person detection can include spectators; mapping checks are not a semantic player classifier.

Mapping states: `mapped` (inside paint), `mapped_extrapolated` (outside paint but within restricted floor support), `rejected` (`court_xy: null`). Rejections include `invalid_detection`, `low_detection_confidence`, `footpoint_clipped`, `registration_unavailable`, `invalid_homography`, `unstable_projection`, `outside_local_support`. The bbox bottom-center estimates floor contact; jumping, occlusion or poor boxes can shift it. A ±2 native-pixel perturbation sensitivity is reported; excessive sensitivity is rejected. This is not a statistical uncertainty estimate.

## Coordinate system and persistence

`local_paint_unit_v1` has no metric units:

| Physical landmark | `(u,v)` |
|---|---|
| `paint_baseline.side_0` | `(0,0)` |
| `paint_baseline.side_1` | `(1,0)` |
| `paint_freethrow.side_0` | `(0,1)` |
| `paint_freethrow.side_1` | `(1,1)` |

`u` increases from physical side_0 to side_1; `v` increases from baseline toward free throw. This is a local projective reference, **not measured court proportions, metres, distance, speed, or a calibrated full-court location**. The optional display adapter below uses an explicitly illustrative half-court template. Mapping support is `u∈[-0.45,1.45], v∈[0,1.8]`; outside-paint results are explicitly extrapolated. Do not clamp them into the paint or hide their warning. Inference makes no NBA/FIBA dimension assumption. The optional template proportions do not establish actual venue dimensions.

Storage defaults to `outputs/backend_sessions`; override with `COURTVISION_BACKEND_STORAGE`. Each confirmed calibration records named native points, source SHA-256, FPS, native grid, total frames, reference index and decoded-frame hash, physical anchors, optional reviewer label, session confirmation actor, timestamps and coordinate metadata. Saving creates an immutable calibration-ID JSON. Loading requires exact source identity/grid and matching recomputed geometry, then a fresh preview/confirmation. Similar filenames and old frame counts cannot satisfy these checks. Historical outputs remain inspectable on disk, but sessions/jobs are not restored after process restart.

Errors use `{"schema_version":"1.0","error":{"code":"...","message":"...","details":{}}}`. HTTP 400: invalid video/calibration/orientation/frame/request; 403: disallowed source path; 404: unknown session/calibration; 409: source mismatch/change, stale preview, confirmation needed, session busy, or frame not processed; 413: upload size limit; 422: request schema failure. Processing-time errors appear in the job's `error` field. UI should display the reason and request correction/reinitialization, not invent coordinates.

## Handoff sequence and verification

1. Add a video selector or upload control and call `/sessions`.
2. Fetch a frame, provide the guided four named corners (no mandatory physical-anchor text fields); use native coordinate conversion above.
3. Call preview; show returned overlay and explicit confirmation control; no name is required.
4. Confirm, start processing, poll progress, fetch results for video playback.
5. Use the optional estimate contract below, retaining raw coordinates for diagnostics; distinguish extrapolation, uncertain contact and unavailable association. On failure, stop current mapping and offer a new calibration frame.
6. Offer save/load calibration; loading always shows a new confirmation preview.

Backend-only demo (choose a new output folder on each run):

```powershell
.venv\Scripts\python.exe -B tools\run_backend_demo.py --video IMG_3110.MOV --end-frame 150 --weights notebooks\analytics\yolo11n.pt --output outputs\backend_demo_new
```

The existing reviewed Court A anchor is an explicitly labeled fixture, not automatic calibration. No later annotation is used during tracking. Outputs: `court_players_demo.mp4`, `contact_sheet.jpg`, frame overlays, calibration preview, native frame results JSONL, request examples, saved calibration, schema and summary. The original baseline's independent frame-60/150 accuracy remains separate from these integration results.

Tests (optional API dependencies plus existing `jsonschema`/`httpx` required for HTTP coverage):

```powershell
outputs\backend_mvp_20261110\runtime\Scripts\python.exe -B -m unittest tests.test_backend_mvp tests.court_registration_v2.test_research_registration -v
```

Without HTTP dependencies, the two HTTP tests are explicitly skipped; the core service remains usable. New test videos are generated synthetic fixtures. Tests exercise named-order independence, native scaling, visibility/geometry validation, confirmation, hash-safe persistence, tracking failure/reinitialization, detection adapters, invalid projections and HTTP round trips.

For a future camera source, `FrameProcessor(confirmed_calibration, detector).process_frame(frame_index, timestamp_seconds, native_bgr_frame)` exposes the same core logic. A source adapter must establish source identity/calibration, then deliver consecutive indices, strictly increasing timestamps and fixed native dimensions. A dropped index, changed resolution, or registration failure latches reinitialization. **Live acquisition, latency and recovery have not been validated.**


## Optional temporal estimates (2026-11-13)

API/schema version remains **1.0** with additive optional fields. Existing `player_id`, `identity_status`, `xyxy`, `footpoint`, `court_xy`, `mapping_status`, `reasons`, `uncertainty`, detector output and registration matrices retain their exact meanings and values. `court_xy` is always the original bbox-bottom-center projection. Do not replace it with an estimate. Old saved frames without these fields remain valid.

`CourtVisionService` applies `courtvision.backend.temporal.TemporalPositions.update(result, native_bgr_frame)` after the unchanged FrameProcessor. A future streaming adapter can instantiate one TemporalPositions per run and call it in consecutive timestamp order. Never call it during slider seeking; retrieve persisted results instead.

| New field | Meaning |
|---|---|
| `temporal.version` | `local_temporal_v2`; optional extension version (v1 saved results remain readable) |
| `temporal.causal`, `state_reset` | No future frames/backfill; reports segment resets |
| `players[].association.id` | Nullable calibration-scoped continuity-segment ID, e.g. `c_?:T1`; distinct from legacy `player_id` |
| `association.status` | `associated`, `tentative`, `ambiguous`, `insufficient_birth_confidence`, or `unavailable` |
| `association.reliable` | Three consecutive unambiguous geometric/appearance matches passed; not ground-truth identity proof |
| `association.score` | Nullable heuristic match score, not a probability |
| `position_estimate.court_xy` | Nullable estimated **unitless local paint** `(u,v)`, never display-template coordinates |
| `position_estimate.status` | `estimated`, `suppressed`, `unavailable` |
| `position_estimate.confidence` | `heuristic`, `low`, `unavailable`; not a calibrated probability |
| `position_estimate.measured_floor_contact` | Always false |
| `position_estimate.reasons` | Unverified contact, extrapolation, uncertain contact, ambiguous association, warmup or original rejection reasons |
| `position_estimate.extrapolated` | Retains raw observation's extrapolation flag |
| `position_estimate.trail` | Up to 12 recent `{frame_index, court_xy}` estimates from this uninterrupted segment; empty on suppression/failure |

Conservative matching uses accepted camera registration for previous-box display displacement, existing shirt HSV/IoU helpers, size/motion gates and a mutual competitor margin. It never trusts frame-local d0/d1 as identities or backfills published frames. Version 2 retains unmatched identity/motion evidence for at most 0.3 seconds, emits no hidden player location, and requires stricter appearance/overlap checks plus a second successful observation before reusing an ID. After three matches, a causal One Euro filter (minimum cutoff 2 Hz, beta .8, derivative cutoff 1 Hz) smooths in local coordinates. These are engineering defaults, not learned or physically calibrated parameters.

An abrupt raw step over .075 paint units suppresses the estimated position. If the box bottom remains above the previous projected floor level, contact stays uncertain until three observations return near that level. Time alone never proves landing. This heuristic also suppresses some fast genuine motion; it cannot detect every jump or occlusion. No pose model was added and no floor-contact correction is claimed. Discard temporal state on registration failure, changed calibration, frame/timestamp discontinuity, expired gaps or ambiguous association. Any missing observation clears smoothing/trails; retained short-gap identity evidence is separate. Rejected raw positions always have a null estimate and empty trail. No synthetic detection or predicted position fills a gap.

Consumer behavior: show filled estimates only when association is reliable, raw mapping is accepted and estimate is non-null. A suppressed estimate must stay absent even when raw `court_xy` exists. An optional clearly labeled hollow raw marker may be shown during association warmup/ambiguity. Never label that as stable identity. No trails across gaps, suppression or calibration changes. Identity across long gaps/exits is not supported. Brief occlusion recovery is heuristic and can abstain; it is not guaranteed reidentification.

## Shared rendering and local playback

```python
from courtvision.backend.rendering import render_frame, DISPLAY_TEMPLATE
from courtvision.backend.playback import prepare_playback, open_external
panel = render_frame(native_bgr_frame, saved_frame_result, debug=False, trails=True)
# panel: 1500 x 650 BGR. Source frame and result index must match.
# After writing an original mp4v export:
playback = prepare_playback(original_mp4, frame_count, fps, (1500, 650))
# Only following an explicit user click:
open_external(playback['video'])
```

The original drawing functions are `draw_court_base`, `draw_paint_area`, `draw_three_point_line`, `draw_basket_details` and `style_court` in `courtvision/court_utils.py`. `video_rendering.CourtCanvas` previously rasterized them using metric inputs. The new `backend.rendering.CourtTemplate` reuses **only the drawing functions** with a separate template transform `x=5.05+4.9*u`, `y=5.8*v`. A/B appear on the template's left by convention, regardless of source-screen side. This is an **illustrative half-court layout with unverified physical geometry**, not a surveyed full-court map. Numbers define drawing proportions only. No historical matrices/camera alignment are used. No inference coordinates are clipped or converted into metres. Off-template points are omitted with a count, not clamped.

Rendering is stateless; trails/estimates are already in the result. `debug=True` adds raw footpoints, raw map crosses, confidence and calibration edges. The clean default shows readable segment labels, estimated markers, extrapolation rings and contact/rejection counts. It does not render rejected or contact-suppressed observations as successful positions.

Playback detects an existing PATH or imageio-ffmpeg executable and verifies libx264 support. It preserves the original MP4, creates a separate H.264/yuv420p/faststart MP4, and decodes **every frame**, checking count, resolution, FPS and timestamp grid. Missing/failed encoding retains the original plus an explicit external-player fallback. No downloads occur. Notebook embedding is limited to 20 MiB; larger clips use the external option. Audio is omitted. Codec verification is separate from VS Code webview playback, which has not been automated.

Current evidence and the exact demonstration paths: [experience implementation report](../outputs/backend_experience_20261113/IMPLEMENTATION_REPORT.md).


## Multi-player stage accounting and short occlusions (2026-11-13)

All post-NMS person detections remain in `players[]`, including rejected mappings. There is no top-one selection. Each observation has its own raw box, footpoint, mapping, association and estimate. A rejected or contact-suppressed observation never discards another player. Detector parameters and raw projection rules are unchanged.

Optional `counts` reports `detector_post_nms`, `preserved_observations`, `valid_boxes`, `mapped`, `rejected`, `extrapolated`, `associated`, `estimates`, `contact_suppressed`, `source_boxes`, `display_positions`, `court_markers`, `outside_display`, `lost_tracks`. `detector_pre_nms` is null because the adapter does not expose proposals; these are not visible-person recall counts. `display_positions` counts supported unsuppressed coordinates; `court_markers` counts those inside the illustrative image and `outside_display` counts omissions, without clipping coordinates. A duplicate detector observation can remain in raw outputs without receiving a new confident identity. Mapping acceptance is not semantic proof that a person is a basketball player.

`association.label` is `Player N` when reliable. ID strings remain calibration-scoped `c_?:TN`; preserve them rather than parsing labels. `reacquiring` is a new unreliable status: no public ID/estimate on the first return after a gap. Independent image-motion prediction supports association only. A gap of at most 0.3 s requires tighter appearance (.3), overlap (.1) and competitor-margin (.18) checks and a second unambiguous observation to restore the old ID. Normal consecutive association retains prior gates. Ambiguous crossings terminate affected identities; expired tracks are not recycled. Smoothing and trails restart after a gap even when identity returns.

Optional frame `tracks[]` contains nullable `id`/`label`, `status` (`tentative`, `confirmed`, `lost`), `observed`, `last_observed_frame` and `seconds_since_observation`. **Lost track records have no current coordinates. Do not draw them as players.** Reset displayed tracks on a new run/calibration/cut. The renderer shows every valid source box, every supported map marker, consistent labels/colors, and separate detection/ID/mapping counts. Contact suppression remains distinct from raw projection rejection.

## Replaceable ShotOutcomeProvider

Shot inference is opt-in and runs after a finished mapping segment. It cannot rewrite player results. Python:

```python
from courtvision.backend.shots import ShotOutcomeProvider, ShotContext

class TeammateProvider:
    def analyze(self, context: ShotContext) -> dict:
        # context.video, start_frame, end_frame; context.get_result(frame)
        # Return actual model evidence; [] if no observed attempt.
        return {"events": [], "diagnostics": {"provider": "team_model_v1"}}

answer = service.analyze_shots(sid, provider=TeammateProvider())
answer = service.get_shots(sid)
# HTTP server injection, no detector/tracker rewrite:
app = create_app(service, shot_provider=TeammateProvider())
```

`POST /sessions/{sid}/shots` accepts `{"hoop_reference": null}` or a confirmed native-pixel hoop reference; `GET /sessions/{sid}/shots` returns the latest analysis for the current run. `GET /schemas/shot-event` now publishes Shot Event 1.1; `?version=1.0` retrieves the original baseline contract. The service normalizes both providers and imports into 1.1 while retaining 1.0 field names and abstentions. The local endpoint is synchronous; a frontend should show a busy state and avoid calibration edits while it runs. Every analysis gets a unique immutable JSON file under service storage `shots/`; metadata binds it to source SHA256, run and inclusive source-frame range. Resetting calibration clears current shot access along with current player results. Invalid provider output returns `invalid_shot_events` without modifying raw frames.

The default `LocalShotBaseline` reuses `BallTracker`, `AttemptDetector`, `ReboundReviewAnalyzer`, `basic_detector.track_hoops` / `BallCropRecovery`, and `shot_chart.associate_shooter` without modifying teammate-owned files. The optional ball pass uses the already-loaded local YOLO11n sports-ball class (.25 confidence, 1280 input). The person predictor/options are unchanged. Existing crop recovery's two-player crop budget limits **additional ball searches**, never the player output list.

COCO has no hoop class. The default provider therefore needs a user-selected, explicitly confirmed rim reference produced by `basic_detector.make_hoop_reference(video, box, reference_frame, start_frame=?, end_frame=?)`; it must match the actual processed range, source hash and native grid. Default mode is tracked, not an assumed static hoop. The notebook reuses the existing rim selector. If necessary, **Improve rim tracking** selects a rigid textured backboard patch, avoiding ball/net; tracking thresholds are not relaxed. Missing references produce `events: []`, unavailable diagnostics and unknown coverage. This is not a claim of zero attempts or zero makes. A future teammate provider with its own hoop evidence need not use the manual reference.

### Legacy Shot Event Contract 1.0

| Field | Contract |
|---|---|
| `schema_version`, `shot_id` | `1.0`; unique nonempty event ID within analysis |
| `release_frame`, `release_timestamp` | Nullable observed release estimate; timestamp = source frame / FPS |
| `outcome_frame`, `outcome_timestamp` | Decision frame in processed range, including UNKNOWN decisions |
| `outcome` | `made`, `missed`, `unknown` |
| `confidence` | Nullable probability/score supplied by provider; baseline uses null (uncalibrated) |
| `evidence` | Provider evidence and failure reasons; baseline includes trajectory candidate and shooter checks |
| `outcome_source` | Versioned producer name; default `local_trajectory_baseline_v1` |
| `shooter_track_id` | Nullable reliable release-time track ID, never default Player 1 |
| `release_court_xy` | Nullable local paint coordinates from the accepted **release-frame estimate**, never outcome-time coordinates |
| `association_status` | `associated_estimate` or `unassociated` |
| `mapping_status` | `mapped`, `mapped_extrapolated`, `unavailable` |

The default provider uses observed ball departure and flight consistency to associate a shooter. Multiple possible balls, long observation gaps, moving/airborne contact or ambiguous people cause abstention. Release-time location requires the existing stable pre-departure-foot evidence plus a valid, non-suppressed release-frame estimate. Release and chart location may remain null even when an outcome exists. External provider output is validated against source range, timestamps and saved reliable release identity/estimate. Finite JSON and unique event IDs are required. Providers remain responsible for evidence quality; schema validation is not accuracy validation.

Interpolate-supported outcomes are downgraded to UNKNOWN; missing balls/hoops are not misses. Undetected attempts produce no invented events. This is an image-trajectory baseline, not proof of a 3D basket. No manual outcomes, label files, model downloads or training are inputs.

`render_frame(..., shot_events=answer['events'])` shows only events whose outcome frame has occurred. Made circles, missed crosses and unknown diamonds use only non-null associated release coordinates. Unassociated events remain in the event table/counters. All positions remain unitless; the tan half court remains an illustrative unverified template. Notebook shot analysis writes a **new** H.264 export and shot JSON/CSV, preserving the player-only export. Track JSON/CSV and observation CSV retain separate raw/estimated coordinates and boxes.

Real evidence: [multi-player/shot implementation report](../outputs/backend_multi_shots_20261113/IMPLEMENTATION_REPORT.md). The real four-player clip passed mapping; the tested shot baseline produced an UNKNOWN event and an empty-event failure case. Reliable real MADE and MISSED predictions have not both been demonstrated.


## Shot Event integration and standalone chart (contract 1.1)

Frame/player API contracts remain 1.0; **shot events are independently versioned 1.1**. See [Shot Event integration guide](COURTVISION_SHOT_EVENT_INTEGRATION.md) for the complete contract, adapter example, release-time rules, notebook instructions and tests.

| Method / route | Result |
|---|---|
| `GET /schemas/shot-event?version=1.1` | Normalized event schema; explicit `1.0` remains available |
| `GET /schemas/shot-import` | JSON import envelope and accepted event schema |
| `POST /sessions/{sid}/shots` | Existing provider/baseline analysis; replaces active analysis, retains immutable earlier files |
| `POST /sessions/{sid}/shots/import` | Validates and atomically merges predictions by `shot_id` within current run |
| `GET /sessions/{sid}/shots` | Current normalized events, source/run identity, evidence and summary |
| `GET /sessions/{sid}/shots/summary` | Overall/per-player counts and percentages, including unresolved events |
| `POST /sessions/{sid}/shots/render` | Generates independent PNG/SVG and JSON/CSV; optional `analysis_id` guards stale requests |
| `GET /sessions/{sid}/shots/artifacts` | Current artifact manifest with relative download URLs, MIME types, sizes and SHA256 |
| `GET /sessions/{sid}/shots/artifacts/{artifact_id}/{filename}` | Download allowlisted file bound to this session/run |

Import requires `schema_version`, actual `source_sha256`, current `run_id`, and `events`; optional `session_id` must also match. Events minimally need `shot_id`, `outcome`, `outcome_source`, and a release or outcome frame/timestamp. Full normalized records add source identity, nullable times, attempt confidence, association/mapping reasons, position provenance and consistent player label/color. Existing names `confidence`, `release_timestamp`, `outcome_timestamp`, `release_court_xy` remain unchanged; timestamps are seconds. See the schemas for all fields.

Identical IDs/predictions are retries, not new attempts. Conflicting predictions under an existing ID return HTTP 409 without importing any part of the batch. Different IDs are considered different events; providers must supply stable IDs for the same physical attempt. The source, run and source-frame grid are verified. Provider output remains **predictions**, never reviewed annotations or dataset eligibility. Import does not rerun or modify player processing.

Location resolution uses the saved reliable identity at release and a valid, non-suppressed release-time estimate (accepted raw projection only if no estimate exists). Outcome-time locations are never substituted. Explicit provider abstentions remain null. Supplied coordinates must use compatible unitless paint coordinates and match accepted release evidence; incompatible coordinate systems are rejected and unvalidated finite positions become null with a reason. Unassociated Made/Missed events still count globally. Unknown is excluded from `made / (made + missed)`; zero denominator returns null, displayed as N/A.

Standalone artifacts: `shot_chart.png`, `shot_chart.svg`, `shot_chart_data.json`, `shot_events_resolved.json`, `shot_events.csv`, `shot_summary.json`, `shot_summary.csv`. Charts use player colors and outcome shapes, with statistics above the original tan/white half court. The template is illustrative, never verified physical geometry. No shot marker is invented when evidence is unavailable. Artifact downloads need the running session; files persist locally after service closure.

The notebook exposes import, preview/current baseline events, chart generation, PNG opening and artifact links in section 8. Its optional synthetic demo creates its own fixture video/service and visibly marks every chart. Normal imports default to `data_kind=model_predictions`; `synthetic_demo` documents are rejected in ordinary sessions. The data-kind field declares provenance; it cannot prove a provider is truthful. Never relabel synthetic fixtures as model predictions.

Shot operations are synchronous and limited to 5,000 events per run / 8 MiB JSON per import. Show a busy state and refresh after completion. Return `not_run`/empty events before analysis and `not_rendered` before chart creation. A run/calibration change invalidates the current events/chart. New event imports invalidate the current chart; identical retries retain it. Earlier generated files remain immutable and downloadable within the same current run.
