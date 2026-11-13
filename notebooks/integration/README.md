# CourtVision: cell-by-cell computer vision demo

This is the earlier integration prototype (reading steps 10-11). See the [numbered research journey](../README.md) and [current backend walkthrough](../backend/13_CourtVision_Backend_Integration_Walkthrough.ipynb) for step 13.

Open `11_Video_to_2D_Shot_Chart_Prototype.ipynb` and run its 15 numbered Python cells. There are no dashboard widgets, browser viewer, upload controls or session objects. The MP4 uses ordinary `IPython.display.Video` playback.

## Run in VS Code

1. Open the repository and select `.venv\Scripts\python.exe` as the notebook kernel. If needed, install the existing `requirements.txt`; `ipywidgets` is no longer required. No notebook cell installs packages or trains a model.
2. Restart the kernel and run Q1.
3. Copy your basketball video into the project's `data/videos/` folder. In Q2, set only `VIDEO_NAME`, for example `VIDEO_NAME = "video_test_5.mp4"`. `VIDEO_PATH` is resolved automatically from the actual project root; Q2 lists available files and missing-file errors show that list. The default is `IMG_3111.MOV`. Metadata supplies FPS, native resolution and total frame count. `MAX_TEST_FRAMES=None` selects the **entire video**; use a positive integer only for an explicit development prefix. Do not set independent limits in later cells. All processing begins at original frame 0.
4. Run Q3-Q6 in order. Q3 loads the model and reports reference readiness as advice. **Q4 player detection/identity and Q5 native-pixel foot positions run without any court calibration or hoop references.** Q6 draws the court model. Change `MODEL_PATH` and `DETECTOR_MODE` in Q3 for a compatible existing checkpoint. This is inference, not training. Ground Truth CSV files are not required.
5. Use Q7-Q8 for setup when needed. With no saved court anchor and no entered points, Q7 shows the native frame and instructions; Q8 reports the missing setup without inventing references. Enter/review A/B/C/D points and independent geometry checks for Q9-Q10; enter/review a rim/support template for Q11 Basic mode. Court and hoop setup are independent, so either can be saved first. Exact video identity, resolution, FPS and frame bounds are checked. Old calibration files remain on disk but are excluded unless they have independent geometric evidence.
6. Run Q9-Q10 after court setup. Both cells enforce reviewed court geometry for the entire selected range; Q10 also requires Q9 output from the current anchors. Hoops are not required for these cells. Inspect dynamic camera alignment, failure ranges, sample player projections and coverage. Individual tracking failures stay unmapped. Coverage means at least one accepted player observation per source frame, not geometric accuracy or complete detection of every player.
7. Run Q11-Q13 to analyze the selected prefix with the unchanged team pipeline, associate the shooter, optionally import reviewed outcomes and display the cumulative chart. `SCORING_FRAME_COUNT` defaults to `FRAME_COUNT`; Q4's player-only observations cannot substitute for scoring. `RUN_TEAM_ANALYSIS=True` reuses an exact compatible cache or runs inference. False permits cache reuse only and raises if no complete matching result exists. Basic Mode selects saved tracked or verified fixed-camera hoop references covering every scoring frame; Custom Mode needs the teammate's ball/hoop/player checkpoint. Reference bounds are never automatically extended. Actual frame count, automatic event count and Made/Missed/Unknown counts are printed separately from reviews.
8. Run Q14-Q15 to render the same selected source range and inspect the PNG/CSV/JSON paths. Large MP4s are linked externally; smaller files use ordinary inline playback. A five-second summary is counted separately. For full processing after a test, restore `MAX_TEST_FRAMES=None` and rerun from Q2. IMG_3111 contains 44,311 frames, but current court references cover only 0-1850 and tracked hoop references only 0-1799. Q3 reports these gaps; Q4-Q5 can still process the full video. Missing court coverage blocks Q9-Q10 and missing hoop coverage blocks Q11 Basic mode. Reference bounds and frame counts are never silently changed. After updating Python modules, restart the kernel and run from Q1.

Each stage prints its selected scope, progress/elapsed time and completion or failure. A run manifest under `outputs/integration/workflow_runs/` binds the video hash and exact frame count. Completed compatible caches may be reused; interrupted stages restart. A working-disk reserve is checked before stages, frame decoding is incremental, and observation tables still grow with duration. The reserve is not an output-size or RAM guarantee. Decode/storage failures stop the run; unfinished or short outputs cannot be published as complete.

Video selection uses `courtvision.video_paths.resolve_video_path()`. Bare filenames always select `data/videos/`; explicit project-relative and absolute paths remain available to existing Python callers. It never searches Downloads or substitutes a same-named recording elsewhere. MOV/MP4/AVI/MKV and supported MPEG-family formats are accepted case-insensitively, subject to decoder and metadata validation. MPEG program/transport streams get an additional frame-count scan; inconsistent counts require remuxing/conversion to indexed MP4/MOV. See [video management and validation](../../docs/video_file_management.md) for compatibility details and exact tests. The standalone diagnostics notebook has its own filename selection but is not needed to run the main notebook.

## Notebook sections

| Cell | Visible result |
|---|---|
| Q1 | Imports, project paths and required-file checks |
| Q2 | Video metadata and original-resolution sample frames |
| Q3 | Loaded checkpoint, player classes and compatible saved analysis |
| Q4 | Real player detection boxes and persistent video-scoped IDs |
| Q5 | Bottom-center coordinates and source-frame foot dots |
| Q6 | Original 15 m by 14 m court with coordinate axes and A/B/C/D |
| Q7 | Saved/new calibration, optional CVAT mask guide, point correspondences |
| Q8 | Homography matrix, fitted-corner error, independent checks and back-projected lines |
| Q9 | Dynamic alignment, early/middle/late overlays and failed ranges |
| Q10 | Mapped players, side-by-side comparisons and coverage |
| Q11 | Team shot events and separately identified reviewed records |
| Q12 | Release/shooter evidence, stage-specific failures and mapped shooting coordinates |
| Q13 | Cumulative Made/Missed/Unknown chart with A/R attribution |
| Q14 | Silent synchronized MP4 and standard inline video player |
| Q15 | Mapped player/shot CSVs, images, diagnostics and output paths |

## Calibrate a new video

Use the actual basketball paint corners in Q7: A = canonical left baseline, B = left free-throw, C = right free-throw, D = right baseline. Image coordinates are native pixels, top-left origin; court coordinates are metres, baseline y=0. Screen-left is not necessarily court-left. Do not mix multi-sport line colours or use a matrix from another timestamp/view.

Set `NEW_IMAGE_POINTS` to four `[x, y]` pairs, `REFERENCE_FRAME` inside the selected segment, and `NEW_COURT_CHECKS` to at least three independently observed court marks on two features. Arc checks accept `kind="free_throw_arc"`, `"three_point_arc"` or `"no_charge_arc"` with `image_xy=[x,y]`; point checks also need `court_xy=[x,y]`. These must not be the four fitted corners. Optional `CVAT_MASK_PATH` accepts the original mask PNG or a ZIP with one SegmentationClass PNG; set `CVAT_REFERENCE_FRAME` to its actual frame. Multiple masks require explicitly selecting the correct PNG. No image mask is silently treated as a calibration.

Run Q7-Q8 to preview, then set `CONFIRM_NEW_CALIBRATION=True` at the top of Q8 and rerun Q8 only after visually confirming the physical lines and court orientation. Failed independent checks stop mapping. The 0.6 m limit is a coarse annotation/model-consistency gate, not a measured player-location accuracy bound. Saved anchors bind to video content, FPS, resolution and frame scope. To add more anchors, repeat with new actual reference frames, save each reviewed result, then set `NEW_IMAGE_POINTS=None` to reload them together.

The default `REFERENCE_FRAME=0`, `COURT_SEGMENT_START=0`, `COURT_SEGMENT_END=None` initialize dynamic alignment over the selected range. They do not certify a fixed camera. There is no reliable automatic court-landmark initialization in this project. Camera cuts, drift and hidden landmarks may require additional reviewed anchors/segments. Only the existing one-half-court coordinate model is supported; a full game alternating between two baskets needs additional mapping design.

In Basic mode, also set `NEW_HOOP_RIM_BOX` to a tight native-pixel rim rectangle and `NEW_HOOP_TRACKING_BOX` to textured rigid support, avoiding the ball. `HOOP_REFERENCE_FRAME=0` and the selected segment are defaults; use other frames/bounds when needed. Inspect Q7's overlay, set `CONFIRM_NEW_HOOP_REFERENCE=True` in Q8, then save. The fallback always uses tracked mode. Set both new inputs back to `None` after saving. Template loss stops scoring and requires a new reviewed reference. The COCO model has no hoop class; Custom mode can initialize from a compatible ball/hoop/player checkpoint, but its reliability on an unseen scene is not established by this validation.

The existing bidirectional LK/RANSAC implementation and its drift/cut rejection thresholds are preserved. Failed alignment remains unmapped. Foot locations use the original bounding-box bottom-center convention; jumping, occlusion, duplicate boxes and image-edge truncation remain limitations. Excluded detections and reasons are exported, not replaced with fabricated positions.

## Reviewed outcomes and exports

`USE_REVIEWED_LABELS=True` explicitly loads separately saved, video-bound reviews. Set it False for automatic results only; or set `REVIEW_JSON_PATH` to a compatible review document. A = automatic model prediction; R = reviewed video outcome. Green circle = Made, red X = Missed, gray diamond = Unknown/pending. Outcomes become visible at their decision frames; locations appear at release. Manual labels never modify `shots.json` or scoring rules. Missing events or locations remain empty/unknown.

Each export goes to a new directory under `outputs/integration/notebook_exports/` and includes:

- `video_and_court.mp4`: original video and synchronized court, followed by the retained five-second static chart summary. It is silent and precomputed.
- `shot_chart.png`, `final_summary.png`: cumulative chart with R/A labels.
- `mapped_players.csv`: every detected ground contact, accepted court coordinates or an exclusion reason, confidence, frame/time and alignment provenance. `player_id` is persistent within the video; `player_index` is only the frame-local detection index. Ambiguous IDs remain blank (`?` in plots).
- `mapped_shots.csv`, `reviewed_shots.json`: automatic and reviewed fields remain separate, including excluded/out-of-scope records.
- `summary.json`, `alignment_diagnostics.csv`, `geometry_checks.json`: explicit source-frame and static-summary counts, mapping/alignment coverage and calibration evidence.

## Backend reuse and front-end removal

Removed `courtvision/demo_ui.py`, `integration_ui.py`, `demo_viewer.html` and the old mixed `demo_viewer.py`. Its useful rendering/provenance logic moved to `video_rendering.py`, and player observations/projection moved to `player_mapping.py`. Verified prediction discovery moved to `shot_chart.py`. `camera_alignment.py` adds independent geometry diagnostics and cache access while retaining the existing dynamic alignment algorithm. UI-only tests and the direct ipywidgets requirement were removed; backend rendering, cache, review-provenance and scoring tests remain.

The original `06_Shooting_Analytics_and_Court_Calibration.ipynb` and `court_utils.py` supply the court drawing, CVAT/manual calibration concepts, A/B/C/D perspective transform and bottom-center player mapping. No file named `CourtVision_Shooting_Analytics_Cleaned.ipynb` exists in this checkout. The original analytics notebooks, datasets, test videos, annotations, model checkpoints, existing calibration files and previous outputs are preserved. Teammate ball tracking, detection/scoring rules and configuration files are unchanged.

`10_Integration_Diagnostics.ipynb` now contains ordinary Python diagnostics for saved team outputs, source Frame 54 and camera alignment. It is separate from the 15-step integration prototype.

## Validation evidence

The reference prerequisites were subsequently separated by stage: Q4-Q5 run without references, Q9-Q10 require reviewed court anchors, and Q11 Basic mode requires reviewed hoops. See [stage prerequisite validation](../../docs/stage_prerequisites_validation.md) for the actual complete `video_test_5.mp4` run and preserved IMG_3111 regression. Earlier preflight stops at Q4 described below are historical.

The new-video workflow defaults to the complete file with `MAX_TEST_FRAMES=None`. **133 tests passed**. Fresh-kernel Q1-Q15 validation preserved **6/8 mappings on IMG_3111 frames 0-1799** and processed/rendered a separate complete 180-frame source-derived clip. The clip needed reviewed court/hoop setup; additional court anchors recovered its one shot mapping, while four drift-rejected frames remain unmapped. Default selection of all **44,311 IMG_3111 frames** correctly stops before inference for missing reference coverage. The full recording was not analyzed. See [new-video workflow validation](../../docs/new_video_workflow_validation.md) for the automatic/manual boundary, exact counts, cache checks and evidence paths. The results below describe earlier validations.

Shooter association and player identity were subsequently validated on the same actual **IMG_3111 frames 0–1799**: automatic mappings improved from **3/8 to 6/8**, with P1 (blue shirt) and P2 (red shirt) stable across detection-order changes. Both P2 attempts now map. Events 006/007 retain null shooter/coordinates because observed departure evidence is insufficient. No Homography failures caused these two exclusions. Q12 prints and exports the per-event diagnostic table, separately from reviewed labels. **119 tests passed**, and Q1–Q13 reproduced the result in a fresh kernel. See [the shooter identity report](../../docs/shooter_identity_validation.md) for exact coordinates, evidence, before/after comparison and limitations. The notebook now defaults to the complete selected video; longer ranges still require matching reviewed references. See [new-video validation](../../docs/new_video_workflow_validation.md).

The Q11 frame-range fix was verified on actual IMG_3111 frames **0–1799**: **1800 analyzed frames, 8 automatic events, 1 Made / 2 Missed / 5 Unknown**, with seven additional real attempts beyond the old prefix. Two verified tracked hoop references cover the selected range. See [the exact run report](../../docs/q11_frame_range_validation.md) for event frames, crossing gaps, cache checks, separate reviewed counts and remaining limitations. The earlier demonstrations below are historical results.

Evidence and executed notebook copies are under `outputs/integration/notebook_rebuild_validation/`. They use actual IMG_3110/IMG_3111 frames and verified detection caches, not synthetic Made/Missed outcomes. Controlled unit fixtures test software behavior only.

The original IMG_3110 prefix anchors selected white multi-sport intersections instead of the yellow basketball paint corners. Their fitted-corner residual was near zero despite visibly wrong geometry. On independently identified yellow arc points, the old frame-0 anchor had a maximum 3.009 m residual; corrected paint corners reduce it to 0.253 m. These are court-model consistency residuals, not ground-truth player errors. The historical legacy calibration references approximately 324 seconds, while the tested prefix begins at frame 0; it is not applied as a fixed matrix to that different view. The standard 15-by-14-m model remains approximate for this real court.

All 15 main cells executed successfully in fresh Jupyter kernels for both videos, first at 60 frames, then at 300; IMG_3111 additionally completed the full 1851-frame demonstration. All four diagnostic cells also executed without widgets. **101 backend tests passed**, including geometry rejection, native-pixel foot mapping, clipped-foot exclusion, reviewed-label provenance and H.264 export. Decoded MP4 source panels were compared with the corresponding actual video frames, and early/middle/late/summary images were visually inspected.

| Real-video scope | Valid alignments | Frames with accepted mapped players | Mapped observations | Shot chart |
|---|---:|---:|---:|---|
| IMG_3110, 0-299 | 290/300 | 253/300 | 254 | No saved predicted shot events; no invented labels |
| IMG_3111, 0-299 | 300/300 | 300/300 | 489 | One reviewed Made; original model event remains unknown |
| IMG_3111, 0-1850 | 1851/1851 | 1851/1851 | 3594 | One reviewed Made and one reviewed Missed, both marked R |

IMG_3110 frames 31-40 retain the unchanged accumulated-drift rejection. Frames 263-299 contain no accepted in-court player contact; distant/out-of-court or low-confidence detections remain excluded. The initial short test stopped at frame 40; a measured and visually checked frame-60 anchor recovered the short 60-frame segment, while the expanded run still conservatively rejects the stated ten-frame range. No rejection threshold was relaxed.

IMG_3111 excludes 23 image-edge-truncated ground contacts that the earlier viewer accepted, explaining the reduction from 3617 to 3594 mapped observations while retaining at least one mapped player in every source frame. Remaining estimates can still be affected by jumps, occlusion, duplicate detections and approximate physical court dimensions. Independent reference-check residuals reach about 0.426 m; they are not a claim of surveyed player accuracy. Those historical demonstrations scored only the existing 300-frame cache, with zero automatic Made/Missed predictions; their longer player-mapping and reviewed-label coverage did not establish longer automatic scoring coverage.

The final IMG_3110 MP4 has 450 frames (about 15 seconds); IMG_3111 has 2001 frames (66.696 seconds). Each includes 150 static summary frames, excluded from mapping coverage. The latter visibly retains both R-labelled outcomes together. `final_video_validation.json` identifies the exact exports, frame coverage and decoding checks; `IMG3110_mapping_comparison.png` shows the same real detected contact before/after the corrected homography. Saved original calibrations and previous exports were not overwritten.

Run the backend checks with:

```powershell
.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```
