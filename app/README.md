# Application workspace

The entry point (`app/main.py`) serves **recorded review and live shooting** with
shared Shooting / Pose / Court navigation. On Shooting, choose **Recorded review**
for the existing 44 saved attempts, or **Live camera** for YOLO11 and selectable
frozen **Combined GRU / Trajectory 1D CNN** outcomes, video, history and statistics.

- [Live shooting instructions](live/README.md): Windows/Mac launch, camera setup,
  model switching, Stop and limitations.
- [Recorded review instructions](recorded/README.md): saved skeletons, form feedback,
  half-court map and heatmap. The 39 saved locations and five withheld locations
  are unchanged. Its selector still shows the one verified saved GRU result set.
- Run `python -m app.main --device auto` using the integration environment.
- Live models load only on Start. Inference delegates to the existing shared engine;
  no training, model replacement or recorded-result rewrite occurs.
- Live shooter selection, skeleton preview, **live form feedback with posture cues**, optional court mapping
  and **uploaded-video analysis** are connected (see [live/README.md](live/README.md) and
  [uploads/README.md](uploads/README.md)). The live page also shows **result timing**: a result arrives about
  3 s after the shot. The standalone port-8765 prototype is still available.
  *(Updated 26 Nov 2026: an earlier version of this line said these were not yet implemented.)*
- Model choice is an architecture comparison, not a promise of equal reliability.
  Rehearse the actual camera/miniature hoop before the class demonstration.

## Offline shooting review

A separate shooting review tool runs with `python -m app.shooting.review_video --models both` from the project root. Use `--models prior` or `--models expanded` to render one frozen GRU. It reuses the evaluated automatic-window caches and verifies predictions against the notebook; it does not yet analyse arbitrary new uploads.

The shared scorer has regression checks against 170 saved predictions. Run `python -m unittest discover -s tests -p test_trajectory_classifier.py -v` with the local experiment artifacts available. The renderer dependency is in `app/shooting/requirements.txt`.

This separate shooting review video is labelled offline replay: bidirectional SAM uses future frames. Report cached-trajectory scoring time separately from detection/tracking and rendering. A full real-time benchmark has not been established. Generated videos and track caches stay under ignored `outputs/`. The pose workspace remains unchanged.


## Run the complete offline shooting workflow

`python -m app.shooting.analyze_video --video PATH_TO_VIDEO --output NEW_OUTPUT_FOLDER --sam-assets SAM_ASSETS_FOLDER --preset practice_camera_a --models both`

Use the existing video Python environment. SAM_ASSETS_FOLDER contains `dependencies/`, `vendor/` (the existing SAM2 source) and `sam2.1_hiera_tiny.pt`. These local assets and the frozen YOLO/GRU weights are required; this is not yet a self-contained distributable application. No dependency download or training happens automatically. The `prior` and `expanded` model choices select fixed three-seed GRU ensembles; `both` compares them.

The explicit practice_camera_a preset accepts 3840x2160, 30 fps footage with the playing area in the left 80%, matching the developed camera setup. It does not verify the physical camera location or generalise its pixel-based limits automatically. Do not use this preset unchanged for another angle/resolution. SAM is bidirectional and offline. Attempt proposals still use legacy geometric rules; their made/missed outcome and end frame do not choose the GRU inputs or final learned outcome.

Each new output folder receives provenance, base detections, automatic windows, SAM positions, feature inputs, predictions, a silent annotated video and measured stage timings. Rerunning the same completed request verifies hashes and returns the saved result without inference. An interrupted run reuses completed detection/tracking stages; incomplete rendering needs inspection before retry. Changing inputs, settings, weights or implementation requires a new output folder. Keep generated outputs ignored by Git.

No-hoop/no-ball cases are retained as unknown. Windows clipped by video boundaries are flagged as `truncated_window`; their raw predictions are kept for review and must not be treated as fully observed attempts. Scores are uncalibrated. The workflow does not accept ground-truth labels or report accuracy.

The evaluation notebook contains a self-contained offline integration section with predictions, a stage-time chart and a video preview. The verified 20-second check processed 600 frames in about 40 seconds, including all stages. This is an integration/latency result on previously viewed footage, not new accuracy evidence. The third candidate was cut off by the end of the clip and is visibly flagged.

Checks: `python -m unittest discover -s tests -p test_shooting_workflow.py -v` and `python -m unittest discover -s tests -p test_trajectory_classifier.py -v`.
