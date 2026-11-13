# CourtVision Backend Integration Walkthrough

Open [13 - CourtVision Backend Integration Walkthrough](../notebooks/backend/13_CourtVision_Backend_Integration_Walkthrough.ipynb) in local VS Code with `.venv/Scripts/python.exe`. **Restart Kernel and Run All** creates the controls. It does not open a video, confirm calibration, start inference or train a model. No HTTP server is needed.

The notebook reuses `CourtVisionService`, `LocalYoloDetector`, `RegistrationTracker` and existing mapping/rendering functions. See the [Frontend API](COURTVISION_FRONTEND_API.md) for upload/session integration and [Shot Event guide](COURTVISION_SHOT_EVENT_INTEGRATION.md) for teammate outcomes.

## 1. Choose the video

**Mode A - Run verified baseline:** press **Open verified baseline**, then load frame **0**. This fixed example uses `data/videos/IMG_3110.MOV` and its reviewed, source-bound annotation. It cannot be redirected to another recording. Preview and explicitly confirm even when using the fixture; another reference frame needs fresh points.

**Mode B - User-Provided Video:** press **Choose your video** and select an authorized MP4/MOV. It opens directly, without an extra rights checkbox or second Open click. An optional session label can be set before selection. Files can remain outside `data/videos/`; they do not need a research registry entry or historical annotation.

Opening validates source identity, format/size, reliable metadata and initial decodability. Known protected, quarantined and excluded files remain blocked, including renamed copies and reuploads identified by content. Missing or unreliable metadata fails clearly; later corruption is discovered when that frame is requested. The session records source provenance with `rights_attestation="not_provided"` when no attestation was supplied. It does not invent permission or grant dataset/training eligibility.

## 2. Choose a reference and range

The information panel shows filename, total frames, valid indices, FPS, approximate duration and native resolution. It remains visible beside the range controls.

**Start / Reference Frame** is the calibrated starting frame. **End Frame (inclusive)** is the last requested frame. The same controls appear near processing; there is no separate start offset that skips calibration/tracking.

The default selects up to **151 frames**, clamped to the source length. The summary shows start/end, selected frame count, approximate selected video duration and total video length separately. All requests must satisfy `0 <= start <= end < total_frames`. More than **600 selected frames** requires the existing large-job acknowledgment; changing the range clears it. Opening a long video never starts whole-video processing.

Changing the reference invalidates confirmation. Load that actual frame and calibrate again. Select a clear frame with all four paint corners visible.

## 3. Place the four paint corners

Click **Choose or correct corners** and follow the highlighted perimeter diagram. New videos have no prefilled coordinates.

| Click | Physical feature |
|---|---|
| A - Basket start | Either paint corner where a long side meets the basket baseline |
| B - Free throw, same side | Follow that same long side away from the basket to the free-throw line |
| C - Free throw, other side | Cross the free-throw line to the opposite paint corner |
| D - Basket, other side | Follow the other long side back to the basket baseline |

A may start on either screen side. Follow physical paint intersections and consistent stripe edges, including the free-throw edge away from the basket. Do not substitute the hoop, arcs or another sport's lines. If a corner is hidden, choose another reference.

| Picker action | Control |
|---|---|
| Correct one point | Select its A-D row or press A-D / 1-4, then place its replacement |
| Precise zoom | Mouse wheel at cursor; zoom buttons about viewport centre; 1x-16x |
| Pan / fit | Middle drag or arrow keys; F / Fit |
| Undo / reset | U / Backspace; R / Reset |
| Accept draft | Use draft / Enter, after four points |
| Cancel edits | Esc; previous draft retained but confirmation remains invalidated |
| Inspect saved corner identities on reinitialization | G / Saved guide; read-only |

Clicks are stored on the original pixel grid; zoom and pan affect only the display. A draft is not a confirmed calibration.

## 4. Preview and explicitly confirm

Press **Preview calibration**. Compare every label and basket/free-throw/side edge against the source and top-down diagram. Tick the corner/edge confirmation box, then press **Confirm calibration**. No name or technical orientation text is required.

Guided Mode B records the actual session-local convention `paint_perimeter_v1` rather than fabricating venue descriptions. A-B and D-C identify the two physical long sides. Internal names/order and homography mathematics are unchanged. A valid quadrilateral or tiny fit residual does not prove the correct lines were clicked.

On reinitialization, place fresh points and compare A/B/C/D with the first confirmed guide. Explicitly acknowledge the same physical corners. Loading saved calibration also requires a fresh preview/confirmation. Never copy numerical points from a different video or camera view.

## 5. Process and inspect

Press **Check person detector** if needed, then **Run selected range**. The existing local YOLO detector processes the selected source. Progress reports processed/selected frames, absolute range, percentage and processed video seconds. Video seconds are not a wall-clock ETA.

Section 8 distinguishes detections, reliable identities, raw mapped/rejected observations and visible markers. Each person is processed independently. Extrapolated positions are outside the four-corner support and remain unclipped. Rejected positions stay null. Contact uncertainty can suppress an estimated marker while preserving its source detection.

Player labels/colors represent conservative run-local association. Hollow dots are raw observations while identity is pending; filled markers are causal estimates. Trails reset across discontinuities. Lost tracks do not receive hidden coordinates, and one player's failure does not remove another person's result.

If tracking fails or the camera cuts, inspect the reason and reinitialize explicitly. No stale position or identity fallback certifies success.

## 6. Shots, charts and exports

After collecting player results, **Import shot events JSON** accepts data-only model output. Use **Save model handoff template** for the expected source/run fields, then **Use / preview current events** and **Generate 2D Shot Chart**. The [Shot Event contract](COURTVISION_SHOT_EVENT_INTEGRATION.md) defines timing, identity, nullable locations, statistics and duplicate/conflict handling. Imported outcomes do not establish model accuracy.

The separate **Optional Shot Outcome Baseline** needs a tight rim rectangle, preview and explicit confirmation. **Improve rim tracking** can select rigid backboard texture. Person mapping does not require this optional hoop setup. UNKNOWN or unassociated events remain explicit; no detected event is not a miss. Supported chart locations come from release evidence, never a later outcome-time player position.

**Play result video** embeds a verified H.264 copy when an encoder is available and the file is at most 20 MiB. For large files or an unsupported VS Code webview, use **Open in external player**. Original exports, contact sheets, source/frame JSON and readable CSVs remain available. The standalone shot chart has its own PNG/SVG/data/statistics artifacts. Section 10 inspects the saved results on the same source-frame grid. Close the notebook service when finished.

## Limits and evidence

Four visible corners, suitable planar geometry and sufficient tracking support remain necessary. Footpoints approximate floor contact; jumping, occlusion and nearby people can confuse detections/identities. Local coordinates are not measured full-court positions, distances or speeds. A full-court renderer does not prove accurate coverage of both baskets.

Recorded real tests and their limits are summarized in [experiments and evaluation](COURTVISION_EXPERIMENTS_AND_EVALUATION.md). The optional real-shot baseline has not demonstrated reliable Made/Missed classification. Historical reports under `outputs/` retain their original names and UI descriptions; use this guide for the current workflow. Reading results requires no training or protected-media processing.
