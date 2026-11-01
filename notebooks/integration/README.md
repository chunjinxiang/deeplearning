# CourtVision: cell-by-cell computer vision demo

Open `CourtVision_Video_to_2D_Shot_Chart.ipynb` and run its 15 numbered Python cells. There are no dashboard widgets, browser viewer, upload controls or session objects. The MP4 uses ordinary `IPython.display.Video` playback.

## Run in VS Code

1. Open the repository and select `.venv\Scripts\python.exe` as the notebook kernel. If needed, install the existing `requirements.txt`; `ipywidgets` is no longer required. No notebook cell installs packages or trains a model.
2. Restart the kernel and run Q1.
3. In Q2, set `VIDEO_PATH` and `FRAME_COUNT`. Begin with 60 frames. The default video is `Path.home() / "Downloads/basketball_video/IMG_3111.MOV"`. For the second video use `project_root / "data/court_mapping/IMG_3110.MOV"`. All processing begins at original frame 0.
4. Run Q3-Q6 to load the existing model, inspect real detection boxes and bottom-center ground estimates, and draw the original court. Change `MODEL_PATH` in Q3 to use another existing person/player checkpoint. This is inference, not training.
5. Run Q7-Q8 and inspect the A/B/C/D points, rectified image, original-frame court-line overlay and independent geometry errors. Exact video identity, resolution, FPS and frame bounds are checked. Old calibration files remain on disk but are excluded unless they have independent geometric evidence.
6. Run Q9-Q10 to inspect dynamic camera alignment, failure ranges, sample player projections and coverage. Coverage means at least one accepted player observation per source frame, not geometric accuracy or complete detection of every player.
7. Run Q11-Q13 to read the unchanged team predictions, associate the shooter, optionally import reviewed outcomes and display the cumulative chart. `RUN_TEAM_ANALYSIS=False` reuses verified outputs. Set it to True only when you want the existing team pipeline to run. Basic Mode needs compatible saved hoop references for the scoring scope; Custom Mode needs the teammate's ball/hoop/player checkpoint.
8. Run Q14-Q15 to render and display the MP4, then inspect the PNG/CSV/JSON paths. For a longer segment, increase `FRAME_COUNT` and rerun from Q2 after checking the short segment. For the complete previously reviewed IMG_3111 demo use 1851 frames. Changing video requires restarting the kernel and running from Q1 to avoid stale notebook variables.

## Notebook sections

| Cell | Visible result |
|---|---|
| Q1 | Imports, project paths and required-file checks |
| Q2 | Video metadata and original-resolution sample frames |
| Q3 | Loaded checkpoint, player classes and compatible saved analysis |
| Q4 | Real player detection boxes |
| Q5 | Bottom-center coordinates and source-frame foot dots |
| Q6 | Original 15 m by 14 m court with coordinate axes and A/B/C/D |
| Q7 | Saved/new calibration, optional CVAT mask guide, point correspondences |
| Q8 | Homography matrix, fitted-corner error, independent checks and back-projected lines |
| Q9 | Dynamic alignment, early/middle/late overlays and failed ranges |
| Q10 | Mapped players, side-by-side comparisons and coverage |
| Q11 | Team shot events and separately identified reviewed records |
| Q12 | Release/shooter association and mapped shooting coordinates |
| Q13 | Cumulative Made/Missed/Unknown chart with A/R attribution |
| Q14 | Silent synchronized MP4 and standard inline video player |
| Q15 | Mapped player/shot CSVs, images, diagnostics and output paths |

## Calibrate a new video

Use the actual basketball paint corners in Q7: A = canonical left baseline, B = left free-throw, C = right free-throw, D = right baseline. Image coordinates are native pixels, top-left origin; court coordinates are metres, baseline y=0. Screen-left is not necessarily court-left. Do not mix multi-sport line colours or use a matrix from another timestamp/view.

Set `NEW_IMAGE_POINTS` to four `[x, y]` pairs, `REFERENCE_FRAME` inside the selected segment, and `NEW_COURT_CHECKS` to at least three independently observed court marks on two features. Arc checks accept `kind="free_throw_arc"`, `"three_point_arc"` or `"no_charge_arc"` with `image_xy=[x,y]`; point checks also need `court_xy=[x,y]`. These must not be the four fitted corners. Optional `CVAT_MASK_PATH` accepts the original mask PNG or a ZIP with one SegmentationClass PNG; set `CVAT_REFERENCE_FRAME` to its actual frame. Multiple masks require explicitly selecting the correct PNG. No image mask is silently treated as a calibration.

Run Q7-Q8 to preview, then set `CONFIRM_NEW_CALIBRATION=True` at the top of Q8 and rerun Q8 only after visually confirming the physical lines and court orientation. Failed independent checks stop mapping. The 0.6 m limit is a coarse annotation/model-consistency gate, not a measured player-location accuracy bound. Saved anchors bind to video content, FPS, resolution and frame scope. To add more anchors, repeat with new actual reference frames, save each reviewed result, then set `NEW_IMAGE_POINTS=None` to reload them together.

The existing bidirectional LK/RANSAC implementation and its drift/cut rejection thresholds are preserved. Failed alignment remains unmapped. Foot locations use the original bounding-box bottom-center convention; jumping, occlusion, duplicate boxes and image-edge truncation remain limitations. Excluded detections and reasons are exported, not replaced with fabricated positions.

## Reviewed outcomes and exports

`USE_REVIEWED_LABELS=True` explicitly loads separately saved, video-bound reviews. Set it False for automatic results only; or set `REVIEW_JSON_PATH` to a compatible review document. A = automatic model prediction; R = reviewed video outcome. Green circle = Made, red X = Missed, gray diamond = Unknown/pending. Outcomes become visible at their decision frames; locations appear at release. Manual labels never modify `shots.json` or scoring rules. Missing events or locations remain empty/unknown.

Each export goes to a new directory under `outputs/integration/notebook_exports/` and includes:

- `video_and_court.mp4`: original video and synchronized court, followed by the retained five-second static chart summary. It is silent and precomputed.
- `shot_chart.png`, `final_summary.png`: cumulative chart with R/A labels.
- `mapped_players.csv`: every detected ground contact, accepted court coordinates or an exclusion reason, confidence, frame/time and alignment provenance. Player indices are frame-local.
- `mapped_shots.csv`, `reviewed_shots.json`: automatic and reviewed fields remain separate, including excluded/out-of-scope records.
- `summary.json`, `alignment_diagnostics.csv`, `geometry_checks.json`: explicit source-frame and static-summary counts, mapping/alignment coverage and calibration evidence.

## Backend reuse and front-end removal

Removed `courtvision/demo_ui.py`, `integration_ui.py`, `demo_viewer.html` and the old mixed `demo_viewer.py`. Its useful rendering/provenance logic moved to `video_rendering.py`, and player observations/projection moved to `player_mapping.py`. Verified prediction discovery moved to `shot_chart.py`. `camera_alignment.py` adds independent geometry diagnostics and cache access while retaining the existing dynamic alignment algorithm. UI-only tests and the direct ipywidgets requirement were removed; backend rendering, cache, review-provenance and scoring tests remain.

The original `CourtVision_Shooting_Analytics.ipynb` and `court_utils.py` supply the court drawing, CVAT/manual calibration concepts, A/B/C/D perspective transform and bottom-center player mapping. No file named `CourtVision_Shooting_Analytics_Cleaned.ipynb` exists in this checkout. The original analytics notebooks, datasets, test videos, annotations, model checkpoints, existing calibration files and previous outputs are preserved. Teammate ball tracking, detection/scoring rules and configuration files are unchanged.

`CourtVision_Integration_Diagnostics.ipynb` now contains ordinary Python diagnostics for saved team outputs, source Frame 54 and camera alignment. It is separate from the 15-step final demo.

## Validation evidence

Evidence and executed notebook copies are under `outputs/integration/notebook_rebuild_validation/`. They use actual IMG_3110/IMG_3111 frames and verified detection caches, not synthetic Made/Missed outcomes. Controlled unit fixtures test software behavior only.

The original IMG_3110 prefix anchors selected white multi-sport intersections instead of the yellow basketball paint corners. Their fitted-corner residual was near zero despite visibly wrong geometry. On independently identified yellow arc points, the old frame-0 anchor had a maximum 3.009 m residual; corrected paint corners reduce it to 0.253 m. These are court-model consistency residuals, not ground-truth player errors. The historical legacy calibration references approximately 324 seconds, while the tested prefix begins at frame 0; it is not applied as a fixed matrix to that different view. The standard 15-by-14-m model remains approximate for this real court.

All 15 main cells executed successfully in fresh Jupyter kernels for both videos, first at 60 frames, then at 300; IMG_3111 additionally completed the full 1851-frame demonstration. All four diagnostic cells also executed without widgets. **101 backend tests passed**, including geometry rejection, native-pixel foot mapping, clipped-foot exclusion, reviewed-label provenance and H.264 export. Decoded MP4 source panels were compared with the corresponding actual video frames, and early/middle/late/summary images were visually inspected.

| Real-video scope | Valid alignments | Frames with accepted mapped players | Mapped observations | Shot chart |
|---|---:|---:|---:|---|
| IMG_3110, 0-299 | 290/300 | 253/300 | 254 | No saved predicted shot events; no invented labels |
| IMG_3111, 0-299 | 300/300 | 300/300 | 489 | One reviewed Made; original model event remains unknown |
| IMG_3111, 0-1850 | 1851/1851 | 1851/1851 | 3594 | One reviewed Made and one reviewed Missed, both marked R |

IMG_3110 frames 31-40 retain the unchanged accumulated-drift rejection. Frames 263-299 contain no accepted in-court player contact; distant/out-of-court or low-confidence detections remain excluded. The initial short test stopped at frame 40; a measured and visually checked frame-60 anchor recovered the short 60-frame segment, while the expanded run still conservatively rejects the stated ten-frame range. No rejection threshold was relaxed.

IMG_3111 excludes 23 image-edge-truncated ground contacts that the earlier viewer accepted, explaining the reduction from 3617 to 3594 mapped observations while retaining at least one mapped player in every source frame. Remaining estimates can still be affected by jumps, occlusion, duplicate detections and approximate physical court dimensions. Independent reference-check residuals reach about 0.426 m; they are not a claim of surveyed player accuracy. Scoring still covers only the existing 300-frame cache: zero automatic Made/Missed predictions.

The final IMG_3110 MP4 has 450 frames (about 15 seconds); IMG_3111 has 2001 frames (66.696 seconds). Each includes 150 static summary frames, excluded from mapping coverage. The latter visibly retains both R-labelled outcomes together. `final_video_validation.json` identifies the exact exports, frame coverage and decoding checks; `IMG3110_mapping_comparison.png` shows the same real detected contact before/after the corrected homography. Saved original calibrations and previous exports were not overwritten.

Run the backend checks with:

```powershell
.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```
