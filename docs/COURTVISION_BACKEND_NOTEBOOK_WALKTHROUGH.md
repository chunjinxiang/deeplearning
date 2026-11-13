# CourtVision Backend Integration Walkthrough

Current entrypoint: [13 — CourtVision Backend Integration Walkthrough](../notebooks/backend/13_CourtVision_Backend_Integration_Walkthrough.ipynb). The naming refinement preserves executable cells and saved outputs. Older filenames below belong to dated change records; see the [rename manifest](COURTVISION_NOTEBOOK_RENAME_MANIFEST.csv) and [naming review](COURTVISION_FINAL_NAMING_REVIEW.md).

Updated 2026-11-13 (direct video opening, visible metadata/ranges, multi-player display and optional shots). The notebook uses the existing CourtVisionService, LocalYoloDetector, RegistrationTracker and player mapping functions.

## What changed in this usability update

Before: four clicked points could still fail preview because empty basket/side description fields were mandatory. The picker showed only numbers, with no zoom or individual-point correction.

After: guided A-B-C-D clicks establish a session-local convention with no technical orientation form. A highlighted paint diagram, labeled edges, precise zoom, undo/reset and point correction support preview and explicit confirmation. Reinitialization uses the first confirmed labeled frame and requires acknowledgment of the same physical corners. The 12 notebook sections now give actions, success states and recovery instructions, with developer JSON in collapsed optional panels.


## Current experience update (2026-11-13)

Choose Video ? Select Reference ? Click A/B/C/D ? Preview ? **Confirm without a name** ? Run ? Watch. The working picker and original physical-corner guide are unchanged. Explicit confirmation and same-corner acknowledgment on reinitialization remain required. An optional backend legacy confirmation label is supported, but the notebook has no name field.

Section 9 shows the source on the left and the original tan-and-white basketball half-court design on the right. It is labeled **illustrative template, dimensions unverified**. Local coordinates stay unitless; no distances, metres or speeds are inferred. Extrapolated coordinates are never clipped into the paint.

Filled colored markers are causal temporal estimates on conservatively associated continuous segments; Player 1/2/3/4 labels are supported run-scoped identities, not permanent identities. Short trails reset on gaps, uncertainty and reinitialization. Hollow markers indicate raw observations while identity is pending. A ring marks extrapolation. During possible jumping/box-change episodes, the estimated marker disappears and the source label says contact uncertain. Rejected observations never become successful mapped markers. Raw outputs are retained separately in JSON and CSV.

**Play result video** embeds the verified H.264 copy when a local encoder is available and the file is at most 20 MiB. If VS Code remains black, click **Open in external player**; the actual full MP4 path is shown. The original mp4v export is preserved. If encoding is unavailable, external playback and JPG/contact sheets remain available. No codec/model download occurs. Section 10 uses the same stored frame results, with optional developer overlays.

See the [implementation report](../outputs/backend_experience_20261113/IMPLEMENTATION_REPORT.md) for exact changed files, diagnosis of frame 118, before/after images and jitter measurements, new demo/contact sheet paths, and real validation results. Temporal smoothing is not evidence of improved physical position accuracy; the jump heuristic may abstain on fast motion and may miss other airborne episodes. No floor-contact ground truth was invented.

## Why Mode B was restricted

The previous `video_catalog()` required every input to match historical source-specific research clearance evidence. Only three Court A recordings passed. `WalkthroughRun` applied that allowlist to both modes, so an ordinary authorized user video could never reach calibration. This confused eligibility for a reviewed research dataset with permission for a user inference session.

Mode A still uses the exact reviewed IMG_3110 baseline and annotation. Mode B opens the selected source without a separate rights checkbox and validates its identity. Admission explicitly records that no rights attestation was provided; it does not invent permission or historical review. It reads project restriction metadata to enforce exclusions, quarantine and held-out protection, but requires no historical registry membership or annotation. Research `train`/`validation` roles and unverified training-license status do not themselves authorize or prohibit ordinary inference. Explicit restrictions still take precedence. Training/evaluation gates and all historical records are unchanged.

## Open in local VS Code

Open `notebooks/backend/13_CourtVision_Backend_Integration_Walkthrough.ipynb`, select `.venv/Scripts/python.exe`, and Run All. This builds controls only; it does not select files, affirm rights, confirm calibration, start inference or train a model. No HTTP server is needed.

## Mode A: Run verified baseline

1. Choose **A - Run verified baseline**, then **Open verified baseline**.
2. Load reference frame **0**. The source SHA256, reviewed annotation hash, native grid, corner confirmations and physical orientation are checked before using the fixture.
3. Press **Preview calibration**, inspect the overlay, tick the confirmation box, then press **Confirm calibration**.
4. Set end frame **150** and press **Run selected range**. Inspect or export the results in sections 8-11.

Mode A is fixed to `data/videos/IMG_3110.MOV` with SHA256 `9d5cefded6059f305db22fc9f94e9ac706e7778f3e2efd6a6db5fa1c9dde12c2`. It cannot be redirected to another recording. A different reference requires fresh points.

## Mode B: User-Provided Video

1. Choose **B - User-Provided Video**, click **Choose your video** and select an authorized MP4/MOV. The selection opens immediately, without a rights checkbox or another Open click. Files can remain outside `data/videos`; no dataset registration is needed.
2. Select a frame with all four paint corners visible and click **Load reference frame**. There are no prefilled coordinates, basket-end dropdowns or mandatory orientation descriptions.
3. Click **Choose or correct corners**. Follow the highlighted diagram around the paint perimeter:

| Step | Click | Instruction |
|---|---|---|
| 1 | A - Basket start | Either paint corner where a long side meets the basket baseline |
| 2 | B - Free throw, same side | Follow that SAME long boundary away from the basket to the free-throw line |
| 3 | C - Free throw, other side | Cross the free-throw line to the opposite paint corner |
| 4 | D - Basket, other side | Follow the OTHER long boundary back to the basket baseline |

The basket baseline is the boundary at the basket end of the paint. The free-throw line is at its other end. The diagram shows both, including a basket symbol and arrows. Perspective can make these lines look slanted or compressed. Click actual paint intersections, not arcs or the hoop; use consistent stripe edges, including the free-throw edge away from the basket. Choose another reference if a corner is hidden.

4. Use **Use draft / Enter** after four points. This only accepts a draft. Click **Preview calibration** in the notebook and compare the actual labeled frame with the matching top-down diagram. All four point labels and the complete basket, free-throw and side boundaries are shown. A geometrically valid shape is not proof of correct court-line identity.
5. Tick the corner/edge confirmation box and click **Confirm calibration**. Then choose the last frame and **Run selected range**. The existing local YOLO detector and court tracker run on the actual selected video.
6. Inspect the map, video and frame controls. Save CSV tables if needed. Close the notebook service when finished.

### Correct a point or zoom precisely

Click the A-D row in the picker (or press A-D / 1-4), then click that point's replacement. The other three points stay unchanged. You can reopen the picker from the preview without restarting the notebook. A selected correction must be placed before accepting the draft.

- **Undo / U / Backspace:** restore the last point change, including a reset.
- **Reset / R:** clear the draft's points, preserving session identity rules.
- **Wheel at the cursor:** zoom while keeping that native point under the cursor; limits are 1x-16x.
- **Zoom +/-:** zoom about the viewport centre.
- **Middle-drag / arrow keys:** pan while zoomed. **Fit / F:** return to the full frame.
- **Cancel / Esc:** discard picker edits and retain the previous notebook draft; confirmation is still invalidated.
- **Saved guide / G:** view the session's original labeled corners while reinitializing. This view is read-only and cannot supply new points. G returns to the current frame.

All points use original-video pixel centres. Zoom/pan affect only display transforms; switching to Fit does not move stored points. The picker window uses a fixed client size to keep mouse conversion consistent.

### Session-local orientation, without invented descriptions

Previously, blank research-oriented text fields caused `invalid_orientation` even after four valid clicks. The backend now accepts an omitted orientation for guided inference and records `{"kind":"session_local","convention":"paint_perimeter_v1"}`. It does not fabricate a basket, wall or venue description.

The initial A is the user's chosen physical baseline corner. A-B defines the first long side; D-C is the opposite side. A can start on either screen side. The diagram is a local convention, not a screen-left/right assignment. The unchanged internal name/coordinate mapping is:

| UI point | Internal name | Local (u, v) |
|---|---|---|
| A | `paint_baseline.side_0` | (0, 0) |
| B | `paint_freethrow.side_0` | (0, 1) |
| C | `paint_freethrow.side_1` | (1, 1) |
| D | `paint_baseline.side_1` | (1, 0) |

The internal matrix order remains A,D,B,C. No homography, tracker or projection algorithm was rewritten. Mode A retains its reviewed legacy orientation, and reviewed research annotation formats remain unchanged.

Opening records source SHA256, timestamp, `scope="inference_only"`, `grants_dataset_eligibility=false`, and `rights_attestation="not_provided"`. A blank optional session label stays null. The notebook never sends a fabricated `rights_confirmed: true`. Existing API callers may still supply a real optional attestation; see the API handoff.

## Video information, range and progress

Immediately after opening, a persistent panel shows filename, total frame count, valid indices `0..total_frames-1`, reported FPS, approximate video duration and native resolution. The same panel appears near the reference and processing controls.

**Start / Reference Frame** is one shared control in sections 3 and 7. It is the calibrated starting frame, not an independent skip offset. Changing it invalidates confirmation; load that frame, choose its corners, preview and confirm again. **End Frame (inclusive)** is bounded by Start and the actual reported last index. The default selects up to 151 frames, including one-frame/short recordings. A video with hundreds of thousands of frames opens with the same short default and no processing.

The live summary shows selected absolute start/end, selected frame count, approximate selected video time and total video frames. More than 600 selected frames produces a large-job warning and requires the existing acknowledgment; changing the range clears it. Bounds and initial values reset when switching sources. Submission validates the range again; invalid direct requests return clear errors.

Progress shows processed/selected frames, percentage, selected absolute indices and processed video seconds. Total video length is shown separately. These durations describe video time (`frames/FPS`); processing time depends on the machine and workload. A stopped segment retains its actual partial progress.

Missing or invalid count/FPS/resolution fails with `invalid_video_metadata`. Indexed MP4/MOV opening uses container metadata plus first-frame validation, without a full decoded-video scan. Source hashing is still required. Metadata-derived duration is approximate, especially for variable frame rates. Later corruption or incorrect container counts can still cause a clear decode failure; no result is invented for an undecodable frame.

## Input validation and restrictions

The shared admission layer validates file existence, a supported extension, nonempty size up to **8 GiB**, SHA256 identity, a decodable first frame, positive FPS/frame count and agreement between decoded pixels and native resolution. Native dimensions are limited to 8192 per side and 8192 x 4320 total pixels. Source identity is checked again before calibration, processing and notebook export. Decoder failures later in a segment stop processing.

The desktop picker offers MP4/MOV; the existing backend's other supported extensions remain available to API/Python callers when the decoder supports them. An extension alone is not proof of valid media.

Known excluded/quarantined/protected held-out names are rejected before payload access. Stored source SHA256 identities reject identical bytes under renamed or uploaded filenames before decoding. This uses existing metadata, never builds an index by opening protected media. In this project, test2 is quarantined, test3 is held out and test4 is explicitly excluded. A declaration cannot override those restrictions. Hash protection covers byte-identical copies, not arbitrary re-encoding or edited derivatives. Missing restriction metadata fails closed.

No registry rows, annotations, datasets, checkpoints, readiness gates or training permissions are changed. Uploading or selecting a video does not add it to a training dataset.

## Upload/session workflow for a future frontend

See [the API handoff](COURTVISION_FRONTEND_API.md) for all endpoints and named-point payloads.

1. Send the raw file as `application/octet-stream` to `POST /videos?filename=game.mp4`.
2. Send the returned token to `POST /sessions`:

```json
{
  "video_source": "uploads/<returned-token>_game.mp4"
}
```

3. Fetch the chosen frame and collect A-B-C-D with the unchanged named point keys. Omit `orientation` for the session-local guided convention. Preview, explicitly confirm, then process.
4. On reinitialization, show the saved `orientation_reference` frame/points. Collect fresh coordinates for those SAME physical corners. Confirmation additionally requires `same_corners_confirmed: true` after the user compares the guide.
5. Call `POST /sessions/{sid}/calibration/reset` when starting a new reference/draft and clear displayed player positions. A rejected preview also revokes earlier calibration and results.

The Python equivalent is `service.create_session(absolute_path)` (optional `declared_by` is a session label). HTTP filesystem paths remain confined to configured roots or uploads. Upload receipt is unvalidated storage; session creation performs media validation. Rejected/oversized/interrupted uploads remove their partial files. The API remains a local single-worker prototype; deployment/authentication is outside this change.

## Failure and reinitialization

A tracking failure stops the segment with null homographies and null player coordinates. Rejected projections retain null coordinates (blank CSV cells). Extrapolated points retain their warnings and may lie outside [0,1]; they are never clipped.

Collect/export the stopped segment first. Load a clear later frame and select four fresh points. The session retains the **first confirmed labeled frame** and its A/B/C/D identities as a read-only guide, shown in section 4 and available through G in the picker. Compare with this guide; preview and explicitly confirm both the corner/edge checklist and **A/B/C/D are the same physical corners**. The backend rejects subsequent session-local confirmation without that acknowledgment. The original guide is never replaced by later calibrations, and original points are never copied onto a new reference.

If you cannot identify those same physical corners, or switch baskets, open a new session. Identity is user-verified; geometry cannot recognize a court corner across a cut. No continuity across a registration failure or camera cut is claimed. Draft changes clear calibration/current results; earlier exports stay separate.

Interrupting notebook polling does not cancel the worker. Use **Refresh / collect run** and wait before editing. Restart Kernel and Run All recreates all controls; no processing or confirmation runs automatically. Raw JSON, pixel coordinates and developer metadata are available in collapsed optional panels. Each of the 12 sections explains its action, success state and recovery path.

## Previous calibration validation (2026-11-11; preserved evidence)

- **58 backend tests passed, zero skips**, including existing admission/policy protections and new no-text calibration, either-side initialization, exact semantic mapping, cursor-anchored zoom, native/display round trips, single-point correction, undo/reset/cancel, read-only saved guide, geometry rejection, confirmation, saved calibration loading and reinitialization identity acknowledgment.
- **6 existing research policy/gate tests passed**. Exclusions remain active for annotation/propagation/training/evaluation, and unverified research usage still blocks training readiness. No training was run.
- A fresh project ipykernel executed the actual 12-section notebook from `notebooks/backend`, including its button callbacks. No orientation text widgets exist in the normal interface.
- **Mode A:** frames 0-150, 151 valid registrations, 171 person observations: 151 extrapolated and 20 rejected/null. All 151 frames matched historical registration records, detector records and player observations exactly; maximum coordinate difference **0.0**. All exported video frames decoded.
- **Mode B:** a permitted, newly encoded eight-frame derivative of the reviewed Court A recording, outside the dataset, started empty and calibrated with no orientation descriptions. Real YOLO/tracking produced eight extrapolated observations across eight valid frames. Every result carried the selected source hash and 1920 x 1080 native grid. Reinitialization from frame 4 processed four additional frames after explicit same-corner acknowledgment while retaining the original frame-0 guide.
- **Native desktop check:** the real OpenCV/Win32 window received targeted Windows mouse messages for four clicks, correction, undo/reset, zoom, Fit, draft acceptance and partial-draft cancellation. The corrected zoomed B point matched the expected original-pixel coordinate `(150.6666667, 110.6666667)`; A/C/D were unchanged. Captured native-window screenshots were visually inspected.
- **Zero unexpected notebook UI errors and zero training calls.** Historical metadata, model weights and detector/tracker/mapping/policy code were unchanged. Protected media was not opened. Generated fixtures were used for geometry, camera-cut and restriction tests.

Desktop testing levels are distinct: unit/notebook integration tests simulate callbacks and the file dialog; the native test uses a real window with OS-injected messages; **no human physical mouse interaction is claimed**. The user previously verified video selection and the original picker manually. The real-YOLO fixture is a derivative of the authorized baseline, not evidence of accuracy on a new venue.

Evidence: [validation folder](../outputs/backend_calibration_ux_20261111/).

- [Combined validation summary](../outputs/backend_calibration_ux_20261111/validation_summary.json)
- [Backend test log](../outputs/backend_calibration_ux_20261111/unit_tests.txt)
- [Research gate tests](../outputs/backend_calibration_ux_20261111/research_gate_tests.txt)
- [Integration results and exact artifact folders](../outputs/backend_calibration_ux_20261111/integration_results.json)
- [Executed notebook](../outputs/backend_calibration_ux_20261111/Walkthrough.executed.ipynb)
- [Native picker result](../outputs/backend_calibration_ux_20261111/native_picker_results.json)
- [Native step 1](../outputs/backend_calibration_ux_20261111/native_step1.png), [zoom/correction](../outputs/backend_calibration_ux_20261111/native_zoom_correction.png), [reset](../outputs/backend_calibration_ux_20261111/native_reset_empty.png)
- [Preservation hashes](../outputs/backend_calibration_ux_20261111/preservation_final.json)
- Reproducible harnesses: `outputs/backend_calibration_ux_20261111/validate_notebook.py` and `native_picker_check.py`.

HTTP tests reuse the existing isolated dependencies in `outputs/backend_inference_validation_deps`; no environment packages were installed for this update. Repeat backend tests with:

```powershell
$env:PYTHONPATH = (Resolve-Path outputs/backend_inference_validation_deps).Path
.venv/Scripts/python.exe -X utf8 -B -m unittest discover -s tests -p "test_backend*.py" -v
```

Running the interactive source notebook builds controls without automatically confirming calibration or starting processing. Its saved widget outputs are preserved; they are not a substitute for running a new session.

## Remaining limits

Successful admission does not guarantee mapping. Four corners must be visible, the paint must support a usable planar homography, and video quality/camera motion must allow tracking to pass validation. The reference preview checks geometry, not semantic correctness; users must inspect it. Corruption after the first frame is discovered when that frame is requested or processed.

Coordinates are unitless local paint coordinates, not measured full-court positions, distances or speeds. Bounding-box footpoints approximate floor contact; spectators, jumping and occlusion can mislead detections. Conservative run-local IDs and temporal estimates are available, including cautious short-occlusion recovery. Reliable identity across long occlusions/exits and independently verified player-position accuracy are unavailable. Contact uncertainty can suppress a marker. H.264 is generated when a suitable local encoder exists; VS Code webview support remains environment dependent. The external-player button and JPG panels remain available. The native pickers require a local desktop kernel, and source hashing adds startup time for large files.

## Historical changed files in the 2026-11-11 calibration update

- `notebooks/backend/CourtVision_Backend_MVP_Walkthrough.ipynb`
- `tools/backend_walkthrough.py`
- `tools/calibration_picker.py` (new UI-only module)
- `courtvision/backend/contracts.py`
- `courtvision/backend/service.py`
- `courtvision/backend/http_api.py`
- `tests/test_backend_calibration_ux.py` (new)
- `tests/test_backend_walkthrough.py`
- `docs/COURTVISION_BACKEND_NOTEBOOK_WALKTHROUGH.md`
- `docs/COURTVISION_FRONTEND_API.md`

`video_inputs.py`, `workflow_policy.py`, all historical research annotations/data/checkpoints, and detector/tracker/mapping algorithms are unchanged. No teammate frontend files changed. Generated tests/results stay in ignored outputs; previous validation results were preserved. No commits or pushes.


## Multi-player and optional shots update (2026-11-13)

The normal workflow is unchanged. Section 8 now reports detections, reliable identities, raw accepted/rejected maps and actual displayed markers separately. Multiple players are processed independently. Every valid detection box stays visible even when its map is unavailable. Player labels/colors persist when association checks pass; brief occlusions retain identity evidence for up to .3 s but draw no hidden positions. Reacquisition requires additional checks and resets smoothing/trails. `Obs N` is frame-local and has no persistent-identity claim. A camera cut requires the existing manual reinitialization workflow.

Optional: after collecting player results, expand **Optional Shot Outcome Baseline** in section 8. **Choose rim for shots**, drag a tight box around the actual rim, check the preview, tick confirmation and run. If hoop tracking fails, **Improve rim tracking** can select a larger rigid textured backboard patch; avoid the ball and net, then reconfirm. This configuration applies only to optional shot inference; person mapping does not need it.

The baseline displays MADE/MISSED/UNKNOWN counts and an event table. Only supported release-time shooter locations receive shot-chart markers. A missing or ambiguous shooter stays null, even if an outcome was detected. No event is not a miss. Existing ball/hoop/scoring code is reused and can be replaced through `ShotOutcomeProvider`; no teammate module is edited.

A new export preserves the original player-only video and adds shot JSON/CSV, source-synchronized outcome counters and supported chart markers. Track JSON/CSV includes lost states without invented coordinates; observation CSV includes all boxes, raw footpoints/coordinates and separate estimates. H.264 and external playback remain available. Full output paths are shown.

[Current implementation report, exact changed files and limitations](../outputs/backend_multi_shots_20261113/IMPLEMENTATION_REPORT.md) includes the real four-player demo, before/after views, stage counts, identity behavior, real UNKNOWN prediction, unsuccessful shot case and regression evidence. The temporary baseline has not demonstrated reliable real MADE and MISSED predictions; synthetic classifier tests are reported separately. The native selectors were exercised with simulated callbacks in automated notebook tests, not new human mouse testing.
