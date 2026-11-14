# Application workspace

The combined entry point (`app/main.py`) now runs the **recorded-video review** in
[`app/recorded/`](recorded/README.md). It shows saved shooting, pose and court
results in a dark shooting dashboard with shared Shooting / Pose / Court navigation,
video seeking and explicit unavailable states. The model selector currently shows
the single connected Combined GRU result set; additional choices are not wired yet.
The Pose Consultant adds synchronised saved skeletons and slow-motion review.
The Court map adds an attempt-density heatmap, region breakdown and coordinated
filters using the existing 39 locations; the five withheld positions stay absent.
Both preserve the existing feedback and unavailable states. See that
guide for the two run commands and checks. The separate real-time camera
prototype remains in [`live-demo/`](../live-demo/README.md).

- Run `python -m app.main` using the **integration environment**. Prepare browser media once with `python -m app.recorded.prepare_media`.
- Import visual shooting models from `courtvision.video_classifier` and frozen trajectory GRUs from `courtvision.trajectory_classifier`; do not copy notebook classes into the app.
- Load a selected checkpoint with its label order, frame sampling, crop policy and normalization. Importing the same architecture alone is not enough for prediction parity.
- Model selection must show measured limitations. Do not present the weaker CNN as a reliable deployed alternative just because it is selectable.
- Pose teammate owns future `app/pose/` and `courtvision/pose/`; coordinate edits to `app/main.py` and shared dependencies before merging.
- This combined view reuses verified saved results; arbitrary uploads and live combined inference are not implemented in it.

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
