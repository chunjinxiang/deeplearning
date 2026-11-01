# CourtVision final video + 2D court demo

Open `CourtVision_Video_to_2D_Shot_Chart.ipynb`. The final notebook has one dashboard: **Select Video -> Run Analysis -> View Results**. Analysis is precomputed, not live inference. The old step-by-step workflow is preserved in `CourtVision_Integration_Diagnostics.ipynb`.

## Run in VS Code

1. Open the repository folder. Select `.venv\Scripts\python.exe` as the notebook kernel. Install required packages if needed: `.venv\Scripts\python.exe -m pip install -r requirements.txt` (includes `ipywidgets` and `imageio-ffmpeg`).
2. Open the final notebook, trust it if VS Code asks, and run its single code cell. Initialization creates controls; it does not run inference.
3. Choose a local video or paste its path and press **Use path**. For the existing validation use `C:\Users\limxi\Downloads\basketball_video\IMG_3111.MOV`. Upload is available for smaller videos; local paths avoid buffering large MOV files in the widget.
4. Matching saved outputs, checkpoint/config selection, confirmed hoop references, reviewed court anchors and separate video-review labels reload automatically. Video content hash, dimensions, FPS, scope and cache integrity are checked. A missing checkpoint does not block viewing previously verified outputs, but is required for new analysis.
5. Click **Run Analysis** to reuse verified analysis. For a new video, expand the initial model/hoop/court setup as needed. Basic Demo uses the existing COCO adapter and manual hoop; Custom requires the teammate's compatible checkpoint. Neither mode changes the team's tracking/scoring rules. Scoring starts at frame 0; its limit is **Scoring frames** under **Analysis / playback scope**. **Playback frames** also sets the required player-observation scope: Run Analysis fills missing player detections with the existing detector and keeps these in a separately validated cache, without extending ball tracking or scoring.
6. Click **View Results**. The left video and right court share one frame clock. Play, pause, step, seek and change speed. Blue dots are real detected player foot estimates, numbered within the current frame (not persistent identities). Cumulative shots appear at release, remain gray until the result frame, then become green circles (Made) or red X markers (Missed). A = automatic prediction, R = separate reviewed outcome. Mapping gaps show an explicit status.
7. Click **Export MP4 + PNG + CSV** for `video_and_court.mp4`, `shot_chart.png`, `mapped_shots.csv`, `reviewed_shots.json` and `summary.json`. The H.264 MP4 is silent and uses the same frame-indexed timeline, followed by a five-second static cumulative shot-chart summary. The final card preserves the green Made circle, red Missed X and R/A attribution; `final_summary.png` is also saved. Summary frames are excluded from source-video mapping coverage. Original video, checkpoints, predictions and calibrations are not overwritten. A new export folder is printed.

If notebook security prevents the embedded viewer from rendering, open the printed standalone `viewer.html` in Edge/Chrome. It contains its own video proxy and timeline and needs no web server. Browser rendering is tested with headless Edge; the user's exact VS Code frontend and desktop calibration dialogs still need local confirmation.

## Optional video review

Open **Optional video review** in the player. Set the release frame, identify the shooter and select a ground contact within one second of release, then set the frame where the result is visible. Choose Made/Missed/Unknown and explicitly confirm that you reviewed the actual video. Link an existing unknown prediction to prevent duplicate chart markers; choose New / missed event for an omitted shot. Uncertain locations can remain unlocated.

Download `reviews.json`, import it with the notebook's **Import reviewed shots**, and rebuild View Results or Export. Browser-only edits are not automatically written into Python. Imports replace the current review document with a new version, leaving earlier saved versions intact. Reviewed outcomes and model outcomes have separate CSV columns; the source predictions are never edited. Removing a review restores the original prediction's display. Reviews bind to the exact video content and cannot be imported into another recording.

Court mapping uses the existing half-court geometry and dynamic homography with its original rejection checks. New videos need reviewed paint-corner anchors; old unverified legacy matrices are not silently promoted. Saved reviewed anchors reload on later selections. Failed alignment creates a visible gap; there is no invented identity transform or carried-forward player position. Manual landmark positions and player box-bottom locations are estimates, especially for jumping or occluded players.

## Local real-video validation

The existing IMG_3111 Basic Demo scoring cache remains unchanged: frames 0-299, one unknown event (`IMG_3111_001`), and **zero automatic Made/Missed outcomes**. Real player observations have been extended through frame 1850 using the same checkpoint, inference configuration and existing detector. The first 300 observation records are reused exactly; missing frames receive actual source-frame detections. This player-only pass does not rerun ball tracking, shot detection or scoring and does not create predictions for later shots.

Two real source-video shots were visually reviewed separately for the demonstration: a Made at release frame 50 (result visible by 98), linked to the unknown model event; and a Missed at approximately release frame 1807 (result visible by 1842), outside the saved analysis scope. The latter descends outside the right of the rim/net. The review JSON identifies these as `Codex visual review (manual label)`, stores source pixels/frames and explains the evidence. These labels are not automatic predictions, not exhaustive game annotations and not an accuracy evaluation.

The saved playback scope extends to frame 1850 so both reviewed markers can be shown. All 1851 source frames now have real player observations. Existing court geometry is reused through measured floor registration and visually checked reference overlays; every other frame still requires the existing dynamic alignment checks. Additional reviewed reference frames address early camera movement. The alignment rejection thresholds remain unchanged. The decoder reads bounded blocks to avoid repeatedly seeking within the same video GOP; this changes I/O only.

The completed run maps **1851/1851 source frames (100%)**, with **3617 mapped player observations** and **1851/1851 valid alignments**; both unmapped-frame and failed-alignment ranges are empty. There are 88 frames with one mapped observation, 1760 with two and 3 with three. Visual inspection of frames 512, 790 and 1180 found overlapping duplicate person boxes from the existing detector. Those observations are retained without changing detector rules; counts are observations, not unique players. Occlusion, box-bottom foot estimates and manually selected court landmarks still limit accuracy.

The MP4 appends 150 static summary frames at the source FPS (approximately five seconds), making 2001 exported frames. `summary.json` distinguishes source/playback frames, player-observation coverage, valid alignment coverage, mapped-player coverage, unmapped frame ranges, summary duration and total exported frames. The extra summary is not inferred video and does not increase the mapping denominator. Coverage means at least one observed player is successfully mapped in a source frame, not perfect detection of every player or survey-accurate foot positions.

The cumulative chart covers recorded events, not every real shot: later scoring is deliberately unchanged, and the two green/red examples remain reviewed outcomes. Validation artifacts for this extension are under `outputs/integration/full_segment_validation/`; `bundle.json` and `export.json` identify the current viewer and export. Previous validation remains under `outputs/integration/viewer_validation/`.

Validation passed all **102 repository tests**. Real embedded-browser checks exercised eight timestamps across frames 0-1848, synchronized player positions, play/pause and 2x playback. Decoding and visual inspection of the exported MP4 confirmed later mapped players and both R-labelled outcomes on the final card. The file has 2001 frames and lasts 66.696011 seconds; its 150-frame static tail lasts 4.999701 seconds at the source FPS. Reloading the dashboard restored all 1851 mapped frames without inference, alignment recomputation or scoring. The original 300 observation records and teammate modules/configurations passed unchanged-content checks.

## Validation commands

```powershell
.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_demo_viewer.py -v
.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

Tests cover review provenance, video binding, duplicate review links, missing calibration, causal cumulative rendering, actual H.264 export, incompatible-cache exclusion and initialization without inference. Controlled test fixtures do not establish real prediction quality. Browser validation additionally exercises the real IMG_3111 media, player observations, seek/play/pause/speed, review entry/download, and Made/Missed markers.

---

## Historical implementation notes

The following notes preserve earlier detector/diagnostic work. References below to numbered notebook sections, model-only outcomes or missing saved outputs describe earlier milestones. The final dashboard and explicitly separate review workflow above supersede those user-flow instructions.

# CourtVision video-to-2D integration

Open `CourtVision_Video_to_2D_Shot_Chart.ipynb` in VS Code and select the project Python environment. Run its cells top to bottom to initialize the controls; inference requires the explicit **Run Analysis** button. No existing notebook, calibration, dataset, checkpoint or teammate implementation is overwritten.

## Requirements and available models

Install the existing project dependencies and the optional UI dependency in the notebook's environment:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt ipywidgets
```

The checkpoint field accepts any local/project-relative path; it is not tied to a specific recording. The existing frozen manifest names `best_custom.pt` with `configs/scoring_candidate_v1.json`. `configs/pipeline.json` is the existing baseline alternative. The integration does not modify either config or add the practice candidate's separate experimental filters.

A repository-wide search, including ignored asset directories, notebook/config references and ZIP contents, found no compatible basketball detector and no complete `analyze_video()` output bundle. The only YOLO checkpoint is `notebooks/analytics/yolo11n.pt`: generic COCO classes (`person`, `sports ball`, no `hoop`), incompatible with **Custom Model mode**, which requires `ball`/`hoop`/`player`. **Basic Demo mode** explicitly adapts person/sports ball detections and obtains hoop geometry manually; it does not claim a COCO hoop class. The four `.pth` files under `models/court_keypoints/` and `models/court_segmentation/` are different tasks, not replacement detectors. References to `best.pt`, `best_custom.pt` and `outputs/detector_adaptation_audit_v1/best_custom_v2.pt` point to absent local files; historical Colab/teammate-machine paths do not supply the weights.

Provide the team's existing detector through the checkpoint field when available. The original `YOLODetector` checks its class aliases before inference. No model is downloaded as a substitute, no manual shot labels are used, and no project model is retrained. Model-free video selection, calibration and camera diagnostics remain usable; Basic Demo can instead run real COCO inference with a separately reviewed hoop reference; successful shot detection still depends on sufficient ball observations.

## Workflow

1. Select a video using the local picker or path field. Upload is available for small files; its widget buffers bytes, so use paths for large MOV recordings. Metadata and Frame 0 appear after content hashing.
2. Choose **A: Teammate Custom Model** or **B: Basic Demo**, then model/config/device and validate. In Basic Mode, use the existing `notebooks/analytics/yolo11n.pt`. In Section 3a, draw a tight rim box on a reference frame, inspect the yellow rim/cyan rigid-backboard patch, and confirm. Adjust the backboard patch for other viewing directions. Declare inclusive bounds covering every processed frame; `[0,299]` matches the initial 300-frame limit. Track modest camera motion, or explicitly confirm a stationary segment. Add/load further references as needed. Run a short prefix first; both modes begin at Frame 0. Basic Mode reports inference progress every 30 frames.
3. Load a matching saved calibration or choose a reference frame. Select the physical paint corners A/B/C/D shown in the notebook's canonical-coordinate table. OpenCV desktop clicks are scaled back to original pixels; a coordinate-text fallback is available.
4. Review the actual rectified court overlay and explicitly confirm before saving a new anchor. Legacy IMG_3110/IMG_3111 calibrations require review and exact source-path/resolution agreement; new anchors additionally bind to video SHA256/FPS/frame count. Declare segment bounds and add more anchors for camera changes. Full-court or nonstandard geometry is explicitly unsupported.
5. Align camera motion. Court-plane features are tracked forward and backward from each anchor using Shi-Tomasi, bidirectional LK and RANSAC. Features refresh every step; periodic direct ORB matches against the anchor check drift. Player/ball observations mask moving objects where available. Failures stop that direction; nothing past a failure receives a fabricated matrix. Fixed mode requires explicit confirmation of stationary camera geometry throughout the declared segment.
6. Inspect shooter associations and the alignment overlay. Ambiguous or missing associations remain unknown. Optional manual confirmation records only a location, never an outcome. After a manual location change, rerun alignment and chart generation.
7. Generate the chart and inspect the full shot table. Made = green circle; missed = red cross; unknown prediction = neutral diamond only when location is valid. Export results to a new folder.
8. Select another video to reset predictions, hoop references, court anchors and manual locations. The interface can be reused without editing source code.

Each section contains callable fallbacks using `ShotChartSession`. Without weights, a short real-video alignment check is possible after confirming an anchor:

```python
app.align(diagnostic_frames=[reference_frame - 15, reference_frame, reference_frame + 15])
```

Use indices within the video and selected calibration segment. The inference frame limit does not bound the distance from a calibration anchor: a reference at 324 seconds still requires tracking the intervening frames to reach Frame 0. Long videos and backward seeks can be slow. The upstream pipeline retains observation/detection records in memory, but this integration does not load all decoded video frames into RAM.

## Reused interfaces and output contract

`courtvision.pipeline.analyze_video(video, model, config, output_dir, session_id, video_id, camera_id, ..., max_frames=...)` returns `(shots, observations, metadata)`. Its `AttemptDetector`, `BallTracker`, `HoopTracker`, `ShotAnalyzer`/`ReboundReviewAnalyzer`, and configured retry behavior remain unchanged. The learned video-classifier module is not called by that public pipeline and is not silently integrated here.

The adapter reads actual event fields `shot_id`, `start_frame`, `end_frame`, `release_frame`, `attempt_evidence`, `partial_arc`, `outcome`, `outcome_source`. Observations use `frame`, `time_seconds`, `ball_x`, `ball_y`, `confidence`, `interpolated`, `hoop`, and `players=[{"xyxy": [...], "confidence": ...}]`. There are no persistent player IDs in these outputs. Local box-continuity identities are used only within each event's association window.

Cache validation checks exact video/model SHA256, configuration, resolution, FPS, contiguous observations starting at zero and matching partial/full scope. Integration-created caches additionally bind output hashes and pipeline source hashes. Legacy caches do not record the code revision, so that extra check is unavailable for them. Ground-truth manifests are never substituted for predictions. Outputs are written under Git-ignored `outputs/integration/`:

| Artifact | Contents |
|---|---|
| `runs/<unique>/pipeline/` | Existing pipeline JSON/CSV outputs and integration provenance |
| `basic_runs/<unique>/pipeline/` | Basic predictions, diagnostics, per-frame hoop evidence, integrity hashes |
| `hoops/<video-hash>/<unique>/` | Reusable video-bound manual rim/texture boxes and reference preview |
| `calibrations/<video-hash>/<unique>/` | New homography `.npy`, metadata `.json`, reference image |
| `exports/<unique>/shot_chart.png` | Estimated shooter locations on the existing half court |
| `mapped_shots.csv` | All predictions, including excluded shots and reasons |
| `alignment.json` | Valid matrices or explicit failures for requested frames |
| `run_summary.json` | Counts, exclusions, input identity, upstream metadata and limitations |
| `annotated_frame.png` | Optional real video frame with recorded foot locations |

CSV columns are defined in `courtvision.shot_chart.CSV_FIELDS`: shot/source identity; event frame/time (`end_frame`, the scorer's decision frame); estimated release and its quality; raw and normalized prediction; location frame/time and local shooter status; evidence ratio/count; original foot pixels; court metres; mapping/exclusion status; calibration ID; alignment inliers/error; and projection sensitivity. `outcome_confidence` is blank because the geometric scorer provides no calibrated probability. Association evidence ratios are not outcome confidences or accuracy estimates.

## Validation and limitations

Run the integration tests, then the repository suite:

```powershell
.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_basic_detector.py -v
.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_shot_chart_integration.py -v
.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

The integration tests cover the actual `analyze_video()` call with a controlled detector, output/cache schemas, model errors, homography persistence, bidirectional alignment including Frame 0, failure rejection, temporal shooter ambiguity, manual confirmation, empty shots and made/missed/unknown rendering. Controlled data remain in temporary test directories and are not real predictions. Notebook initialization is also executed through a real Jupyter kernel without triggering inference; desktop dialogs and VS Code's frontend rendering require user verification.

The previous custom-model integration validation passed 22 integration tests / 70 total tests. Historical evidence remains under `outputs/integration/validation/`. Current Basic Demo tests and real-video evidence are recorded below and under `outputs/integration/basic_validation/`. Controlled tests use mock detections and never establish basketball accuracy. The desktop drag dialogs and VS Code frontend still need interactive user review.

## Basic Demo adapter and limitations

`basic_detector.py` subclasses the existing thin YOLO adapter only in the explicit Basic mode: it keeps person/sports ball classes and maps their names to player/ball. Mode A's `YOLODetector`, ALIASES and required classes are unchanged. No checkpoint is altered, downloaded or trained.

A tight manual rim box supplies hoop geometry. A separately previewed rigid-backboard texture patch is matched directly to its reference with similarity, ambiguity and motion checks. This supports modest translation, not arbitrary zoom, camera cuts or persistent occlusion. The optional patch picker supports other backboard orientations. The elevated hoop is not moved with a court-floor homography, which would introduce parallax error. Fixed references require explicit stationary-segment confirmation. An uncovered/failed frame stops before scoring, preventing the original HoopTracker from holding a stale box. Add another confirmed segment rather than declaring a moving segment fixed.

Converted detections use the original `frame,label,confidence,x1,y1,x2,y2` cache CSV and video/model SHA256 sidecar. The legacy cache API requires the source container's total frame count; the adapter additionally records `processed_frames`, inclusive coverage and `complete_video`, and caps replay to the exact processed prefix. Output metadata uses the actual processed frame count. Partial caches cannot be reused for full inference. Basic cache reuse also verifies the exact hoop references, configuration, device, adapter/pipeline source hashes and output artifact hashes. A Basic result cannot be reused in Custom Mode.

The unchanged `BallRetry` generates any configured legacy retries using the Basic class adapter at the original retry resolution. `analyze_video(..., cached_only=True)` replays base and retry observations through its original BallTracker, HoopTracker, AttemptDetector and scorer. Both existing baseline and rebound-review configs are supported; the separate hoop-crop experiment is rejected rather than silently changed. Original scoring thresholds, model settings and configuration files remain untouched.

Basic outputs retain the normal pipeline schemas and `outcome_source=geometric_prediction`. Metadata and shot JSON identify `detector_mode=basic_demo`; manual hoop confidence 1 is an anchor weight, not a learned confidence. `basic_diagnostics.json` records base detections, actual ball/people frames, observed versus interpolated tracked balls, retries, events and a zero-event reason. `hoop_tracks.json` records each frame's hoop source and match evidence. The existing chart and mapped CSV formats are reused, with full Basic provenance in exported `run_summary.json`.

COCO sports ball is not basketball-specific and can miss small/occluded balls. Original ball association speed limits and image-space scoring remain sensitive to resolution and camera motion. Dynamic court mapping cannot repair missing shot evidence. Shooter association may remain unknown, and foot pixels/release timing are estimates. No arbitrary-camera or accuracy guarantee, webcam, new shooting classifier or training is included.

An abrupt hoop jump/size change between references is rejected before scoring. Review incorrectly selected boxes; for actual camera cuts, use a separate video clip because the unchanged scorer cannot reset its event state through this cache interface. Additional references support continuous views with modest motion and local tracking failures, not guaranteed scoring across cuts.

## Actual Basic Demo validation (2026-11-01)

**82 repository tests passed, including 12 new Basic adapter tests and the existing 22 integration tests.** A real Jupyter kernel executed all 11 notebook code cells and emitted 9 widget views without triggering inference. Tests cover local COCO aliases versus strict Custom validation, original-pixel ROI conversion, reference persistence/identity, forward/backward hoop tracking including Frame 0, cut/coverage/discontinuity rejection, original pipeline/cache/retry execution, cache integrity and scope, mapping/export, and honest zero-event reporting. Nonempty made-shot association/mapping is exercised with explicitly mocked detections; existing tests cover made/missed/unknown scoring and chart rendering.

Real inference used the existing `yolo11n.pt` and **IMG_3110.MOV frames 0-299**, containing a visually inspected actual shot attempt. Source identity: 3840 x 2160, 30.001842 FPS, 17,916 total frames, SHA256 `9d5cefded6059f305db22fc9f94e9ac706e7778f3e2efd6a6db5fa1c9dde12c2`. No human outcome label or synthetic ball/player observation was used.

| Existing config | Frames with person detections | Frames with sports-ball detections | Accepted observed ball frames | Predicted events |
|---|---:|---:|---:|---:|
| `scoring_candidate_v1.json`, 960 px + configured 1280 px retry | 298/300 | 86/300 | 32/300 | **0** |
| `pipeline.json`, 1280 px baseline | 300/300 | 96/300 | 39/300 | **0** |

The rebound-review run performed 9 real generic ball-retry inferences before cached scoring replay. The pipeline's `retry_new_inference_frames=0` describes replay only; `basic_demo.adapter_retry_inference_frames=9` records the adapter's real work. Ball detections were inspected visually. In frames 105-150, accepted observed points were only `[113,129,137]` for rebound review and `[112,137,149,150]` for baseline. These sparse tracks did not satisfy the unchanged attempt/rim rules; multiple gaps exceed the existing 6-frame interpolation allowance. No Make/Miss or shooter coordinate was fabricated.

A first rim/net template failed at frame 136 and stopped before scoring. Tracking was corrected to use a reviewed rigid backboard patch, preserving that failed run. Both final runs then had valid manual/template hoop locations for all 300 processed frames. The exact output cache reload passed. Actual Custom validation still rejected generic COCO weights for missing ball/hoop classes; no compatible teammate checkpoint was available for a real Custom inference run.

The initial single court anchor correctly rejected drift at frame 135 (rebound observations) / 255 (baseline observations). Independent visually reviewed court anchors at frames 0, 150 and 299 then produced valid results for **9/9 requested diagnostic frames** in both runs. This is sparse alignment validation, not a claim of verified homography at all 300 frames or measured metric accuracy. At frame 137, alignment had 433 inliers and about 0.0265 px median residual at tracking resolution.

Shooter association, mapping and PNG/CSV/JSON export ran on the real pipeline results, which were empty. **No real Made/Missed event or nonempty real shot chart was obtained.** Empty chart exports validate rendering/export only. The complete nonempty video-to-shot-chart demonstration remains unverified until a detector/video supplies sufficient trajectory evidence; the compatible teammate model can be selected later without changing this integration.

Evidence under `outputs/integration/basic_validation/`:

- `final_real_runs.json`: final real inference directories, input/config identity, diagnostics and initial alignment failures.
- `real_detection_inspection.jpg`: actual YOLO boxes on selected video frames, including missed flying-ball detections.
- `multi_anchor_mapping.json`: saved reviewed court anchors, final alignment records and export paths.
- `repository_tests.log`, `repository_test_summary.json`: all 82 test results.
- `notebook_execution.ipynb`, `notebook_execution_summary.json`: executed initialization copy; the source notebook remains unexecuted.

All outputs use new Git-ignored directories. Existing model checkpoints, datasets, configurations, teammate scoring/detection modules, analytics notebooks and prior calibration files were preserved. Desktop drag dialogs are covered by coordinate-conversion tests; their interactive appearance in the user's VS Code session still requires user verification.

## Reproduce the tested local run in VS Code

1. Open this notebook and choose `.venv/Scripts/python.exe` as the kernel. Restart the kernel after pulling code changes. Run All initializes the controls only.
2. Section 2: choose `data/court_mapping/IMG_3110.MOV`. Section 3: choose **B: Basic Demo**, keep `notebooks/analytics/yolo11n.pt`, select either existing config and validate.
3. Section 3a: load the saved Frame 0 `[0,299]` hoop reference from the dropdown, or draw/preview/confirm your own rim and rigid-backboard patch. Another video always needs its own verified references.
4. Section 4: keep the 300-frame limit and click **Run Analysis**. Inspect diagnostics; this tested prefix has **zero predicted events**.
5. Section 5: load the reviewed frame 0/150/299 court anchors listed in `multi_anchor_mapping.json` (or create your own reviewed anchors). Section 6: use Dynamic alignment. Section 7: inspect associations, which are empty for this test.
6. Sections 8-9: generate and export the chart. Expect an empty court plus a header-only mapped-shot CSV for the tested prefix. PNG/JSON/CSV exports are under the exact paths recorded in `multi_anchor_mapping.json`.

The following IMG_3110 example reuses the reviewed input references. Adapter/crop-policy changes invalidate historical prediction caches, so the current version may run fresh inference; old results remain archived:

```python
import json
evidence = project_root / "outputs/integration/basic_validation"
real = json.loads((evidence / "final_real_runs.json").read_text())
mapping = json.loads((evidence / "multi_anchor_mapping.json").read_text())
app.select_video("data/court_mapping/IMG_3110.MOV")
app.use_saved_hoop(real["hoop_reference"])
for path in mapping["calibrations"]:
    app.use_saved_calibration(path)
app.run("notebooks/analytics/yolo11n.pt", real["runs"][0]["config"],
        detector_mode="basic_demo", max_frames=300,
        basic_ball_crops=True)
app.associate()
app.align(diagnostic_frames=[0,60,113,120,137,160,225,299])
app.export()
```

## Basic ball crop recovery: IMG_3111 debug results

Basic Mode now defaults to **Basic only: high-resolution ball crops** in Section 4. Custom Mode is unchanged. Disable the checkbox or pass `basic_ball_crops=False` to compare with the original full-frame Basic detector. Restart the notebook kernel to load the updated adapter/UI. The user-added Frame 54 inspection cell needs a completed `Run Analysis` first; its code and saved evidence have been preserved.

When a full-frame ball observation is weak or unusable by the existing tracker, the same YOLO11n checkpoint also examines a six-rim-width hoop crop, a recent-ball crop when available, and up to two nearby player regions. Crops use 1280-pixel inference and at least 0.25 confidence. Ultralytics returns native crop coordinates; only the crop origin is added to recover original-frame pixels. Original full-frame observations are retained. Overlap suppression removes duplicate additions, while shape/size checks, crop-edge checks and player/rim-sized-box rejection limit false positives. These conservative gates can also reject real blurred, partly cropped or unusually large balls; they are not a guarantee of detection accuracy.

All crop settings/provenance participate in cache identity. `ball_crop_detections.json` records every crop, restored candidate, accepted addition and rejection reason, and is included in output integrity checks. `basic_diagnostics.json` distinguishes full-frame coverage, merged coverage, non-interpolated points accepted by the original BallTracker, and observed/missing continuity. The existing tracker, shot-event rules, scoring thresholds, configurations and checkpoints are unchanged.

The saved **IMG_3111.MOV frames 0-299** baseline was verified against its source video/model hashes and artifact integrity manifest. Video SHA256: `e6536106024e41e950b25d54ad737ac264a6bf1080473926fe9177c72c43647b`. Both runs used the same manual fixed-hoop reference, CPU, `yolo11n.pt`, and unchanged `configs/pipeline.json` (full-frame 1280 px, confidence 0.1).

| Real-video metric | Before | After crops |
|---|---:|---:|
| Player coverage, frames 0-299 | 300/300 | 300/300 |
| Ball detection coverage, frames 0-299 | 41/300 (13.7%) | 122/300 (40.7%) |
| Non-interpolated ball frames accepted by original tracker | 25/300 | 97/300 |
| Longest consecutive ball-detection run | 19 frames | 40 frames |
| Longest consecutive accepted-observation run | 8 frames | 24 frames |
| Longest full-range detection gap | 128 frames | 67 frames |
| Ball detection coverage, frames 30-75 inclusive | 0/46 | 15/46 |
| Accepted observed ball frames, frames 30-75 | 0/46 | 9/46 |
| Longest detection gap within frames 30-75 | 46 frames | 20 frames |
| Predicted shot events | 0 | 1, **unknown** |
| Made / Missed predictions | 0 / 0 | **0 / 0** |

Frame 54 is recovered at about **0.856 confidence** with restored box `[1266.73, 730.31, 1350.71, 810.61]`. Its three overlapping crop predictions merge to one box. It is still rejected by the unchanged tracker: displacement from its last accepted frame 50 is about 212.7 px, exceeding the existing 4-frame allowance of 180 px (`45 px/frame`). Frames 71-94 still have no ball detections, so a trustworthy rim crossing is unavailable. The one event spans frames 66-159 and ends `unknown`, reason `timeout`, with `partial_descending_arc` evidence. No Made/Missed or shooter location was supplied manually.

The separate prefix-76 run verifies affected frames 30-75 with earlier tracking context. Its detections match the first 76 frames of the full run; its event ends `unknown/end_of_video` because that run stops at frame 75. Only the full 300-frame run is used for the final event count. Full processing took about **147 seconds** on the validation CPU, including 905 crop calls. It suppressed 107 duplicate candidates and filtered 4 crop-edge and 2 noncompact candidates. Every one of the 81 added boxes was visually inspected in contact sheets: visible basketballs were present, with no obvious rim/person substitutions. This review is not a labelled precision benchmark or a claim about other videos.

**90 repository tests passed**, including 8 new crop tests for coordinate restoration, clipped regions, duplicates, false-candidate gates, tracker-state preservation, empty detections, cache identity/integrity, continuity and positive recovery through the real pipeline. A Jupyter validation copy executed all 12 source code cells, including the existing Frame 54 diagnostic, after a validation-only setup cell loaded the verified real cache; no inference or source-output overwrite occurred during this notebook check.

Evidence is under `outputs/integration/ball_debug/`:

- `comparison.json`: before/after coverage, gaps, tracker displacement rejections and final event.
- `full_result.json`, `targeted_result.json`: exact output directories, diagnostics and timing.
- `frame54_recovered.png`, `frame54_recovered_crop.png`: restored real detection overlay.
- `added_balls_page_0.jpg` through `added_balls_page_3.jpg`, `visual_review.json`: inspection of all added boxes.
- `test_summary.json`, `repository_tests.log`, `notebook_execution_summary.json`: software verification.

To test in VS Code: restart the kernel, select IMG_3111, choose Basic Demo, load its saved fixed-hoop reference for `[0,299]`, select the baseline config, leave ball crops enabled, and run 300 frames. Then rerun the existing Frame 54 diagnostic cell. Inspect both merged detections and accepted tracker observations. YOLO11n still misses the critical crossing interval; the smallest next detector comparison is the teammate's existing basketball checkpoint through Custom Mode on the same frames, once available. The original 4K image-space tracker speed limit is a separate documented constraint and has not been changed.
