# CourtVision - two-notebook project

Use these two notebooks for the current Phase 5 workflow:

1. [01_courtvision_hurdle.ipynb](01_courtvision_hurdle.ipynb): YOLO detection, ball/hoop tracking, shot candidates, geometric MADE/MISS/UNKNOWN predictions and visualizations.
2. [02_trajectory_neural_network.ipynb](02_trajectory_neural_network.ipynb): trajectory features, annotation checks, MLP and 1D CNN architectures, shape demonstrations and educational future-training pseudocode.

All important project logic is inside the notebooks. Neither imports a CourtVision Python package.

## Files to keep

```text
deeplearning/
  01_courtvision_hurdle.ipynb
  02_trajectory_neural_network.ipynb
  best.pt
  my_basketball_video.mp4
  data/fixed_camera/
    sessions.csv
    shots.csv
  outputs/notebooks/phase5/
    metadata.json
    my_basketball_video_detections.csv
    my_basketball_video_summary.json
    observations.json
    shots.csv
    shots.json
    trajectory_example.png
    my_basketball_video_trajectory.mp4
    features/
      *.npz
      annotation_template.csv
      rejected_windows.json
  README.md
  requirements.txt
```

Hidden `.venv/` contains the installed Python environment, including CUDA-enabled PyTorch. `.git/` preserves version history, and `.cache/` contains small library settings/caches. Git settings and `outputs/.gitkeep` also remain. Keep the environment and weights to run the project without reinstalling or downloading them.

`data/fixed_camera/shots.csv` is the human-annotation manifest. `outputs/notebooks/phase5/shots.csv` contains geometric predictions. They have different purposes; predicted outcomes are not human labels.

## Run it yourself

Select `.venv/Scripts/python.exe` as the kernel. Run Notebook 1 from the top, followed by Notebook 2.

Notebook 1 currently uses:

```python
USE_CACHED_DETECTIONS = False
SAVE_OUTPUTS = True
SAVE_TRAJECTORY_VIDEO = True
OUTPUT_DIR = ROOT / "outputs/notebooks/phase5"
```

This runs fresh YOLO inference using `best.pt`, on the GPU when CUDA is available, then saves the six pipeline files shown above. It does not retrain YOLO. To replay existing detections more quickly, set `USE_CACHED_DETECTIONS = True` and `SAVE_OUTPUTS = False`. The cache path now points to the current output folder; saving to that same cache while replaying is intentionally blocked.

Notebook 2 currently uses:

```python
PIPELINE_DIR = ROOT / "outputs/notebooks/phase5"
SAVE_FEATURES = True
```

It reads Notebook 1's outputs and saves usable feature arrays plus a blank annotation template into `features/`. Rerunning the export replaces that template, so store completed human labels in `data/fixed_camera/shots.csv`. If you delete the generated outputs, run Notebook 1 in fresh-inference mode before Notebook 2.

To remove displayed results without deleting input files, use **Clear All Outputs**, then **Restart Kernel**, then **Run All**. Notebook 1's section 10 also saves the example trajectory figure as `outputs/notebooks/phase5/trajectory_example.png` when `SAVE_OUTPUTS = True`. It shows observed and interpolated ball positions for one candidate.

Section **10b** exports `outputs/notebooks/phase5/my_basketball_video_trajectory.mp4` when `SAVE_TRAJECTORY_VIDEO = True`. This separate switch also works with cache replay and `SAVE_OUTPUTS = False`. The MP4 shows the ball trail, observed/interpolated points, tracked hoop, raw ball boxes, pending candidate and completed geometric prediction counts. Labels appear in a band above the original picture. Results are revealed at each candidate's end frame; interpolated points and candidate-window starts come from the offline pipeline and are not a live-detection claim.

The video uses the original FPS and has no audio. Windows uses the available H.264 encoder, with a basic MP4 fallback if necessary. It reuses the calculated observations without another YOLO inference pass or any model training. Open the MP4 from the output folder or the link printed by the export cell.

## What is and is not measured

The current real-video run contains 3,378 frames and 28 heuristic candidates: 19 geometrically predicted MADE and 9 UNKNOWN. Feature extraction accepts 19 `[5, 32]` sequences and rejects 9 windows. The accepted sequences include 16 predicted MADE and 3 UNKNOWN; these predictions are not ground truth.

The MLP and CNN are untrained architectures. Their demonstrations use synthetic tensors to check shapes. Training/validation examples are Markdown labelled **FUTURE TRAINING / NOT YET EXECUTED**. No neural-network training, checkpointing, early stopping, shooting zones or basketball MLP/CNN metrics are implemented.

Human annotations are still needed to confirm real shot boundaries, independently label visible outcomes, align source IDs/feature files and assign whole videos/sessions to train, validation and test. The current clip is development data already used for inspection. It must not become an untouched test set.

## Cleanup and recovery

On 2026-10-07, unused material was removed from the active folder: the project brief and diagram, legacy notebook, Python reference package, configuration/tests, prior archives, unused raw/prepared datasets, empty legacy output folders, obsolete result table and installation-plan cache.

A single verified recovery archive is stored beside this folder:

[courtvision_reference_backup_2026-10-07.zip](../courtvision_reference_backup_2026-10-07.zip)

It preserves the legacy YOLO-training notebook, original dataset ZIP, reference code/tests, previous archives (including the unfinished Phase 6 draft), project documents and unused source data. Expanded `data/processed/` copies were removed because the archived legacy notebook can rebuild them from the original dataset ZIP. Python bytecode is disposable. The ZIP contains a checksum manifest and pre-cleanup copies of the student notebooks and documentation. Extract selected reference files into a separate directory if needed; they are not runtime dependencies.

The cleanup kept the current video, weights, annotation CSVs and generated outputs byte-for-byte. Only notebook path/documentation references were adjusted; the Phase 5 algorithms and model architectures are unchanged.

## Verification after cleanup

- Notebook calculation cells run without the removed Python package. Saved-detection replay reproduces all 3,378 observations and 28 candidate records exactly.
- All 19 feature arrays and 9 rejection records match the current saved outputs.
- Fresh YOLO inference on one real frame succeeds on the GPU. The complete video check used the saved detections.
- All 22 archived Phase 5 tests pass against the standalone notebook definitions, including synthetic shape/gradient checks. No optimizer updates were performed.
- All 32 protected runtime files retain their original checksums. Verification did not overwrite the user's outputs or execute training.

The added trajectory-video export was checked separately: all 3,378 H.264 frames decode at 29.97 FPS (112.7 seconds), sampled overlays are readable, and prediction labels stay pending until candidate end frames. Existing data, feature files, input video, weights and Notebook 2 were unchanged by rendering.
