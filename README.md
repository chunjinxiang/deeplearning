# CourtVision — notebook-first Phase 5

Open the two student notebooks below to run, demonstrate and explain the completed Phases 1–5. Their important CourtVision logic is visible directly in cells; neither notebook imports the `courtvision` package.

1. **[01_courtvision_hurdle.ipynb](01_courtvision_hurdle.ipynb)** — existing YOLO model, cached/fresh detections, ball centres, tracking, shot candidates, geometric MADE/MISS/UNKNOWN rules, visualizations and the existing human-ground-truth evaluator.
2. **[02_trajectory_neural_network.ipynb](02_trajectory_neural_network.ipynb)** — `[5, T]` features, quality checks, human-label loading, session splits, MLP and 1D CNN definitions, architecture tables and synthetic shape demonstrations.

Select `.venv/Scripts/python.exe` as the notebook kernel, then **Restart Kernel → Run All**. Both notebooks have been executed and include their real outputs. Notebook 2 runs independently using the preserved Phase 5 observation files.

There is **no neural-network training**. The educational training/validation loops, loss and optimizer examples are Markdown labelled **FUTURE TRAINING / NOT YET EXECUTED**. No checkpointing, early stopping, training automation, zones or new project features were added.

## Active scope

1. Reused YOLO11 detector; earlier public Roboflow preparation/training/evaluation remains in the legacy notebook.
2. Ball/hoop tracking, bounded shot windows and geometric MADE/MISS/UNKNOWN predictions.
3. Hoop-relative trajectory extraction with configurable `[5, T]` features and quality checks.
4. Small MLP architecture.
5. Custom 1D CNN architecture.

The MLP and CNN are untrained architectures. Shape and gradient checks are software tests, not basketball performance measurements.

## Structure

```text
deeplearning/
  01_courtvision_hurdle.ipynb # Main student CV/geometric workflow
  02_trajectory_neural_network.ipynb # Main student feature/model workflow
  deeplearning.ipynb         # Unchanged legacy YOLO-training reference
  courtvision/              # Unchanged Phase 5 Python reference/backup
    __init__.py
    core.py                 # Preserved detector, trackers and geometric rules
    pipeline.py             # Shot windows and observation exports
    features.py             # Features, annotation loading and integrity checks
    models.py               # MLP and CNN architectures
    evaluation.py           # Existing manually aligned geometric-shot evaluation
  configs/pipeline.json     # Unchanged reference; student settings are in notebook cells
  tests/test_courtvision.py # Unchanged Phase 1–5 tests
  data/fixed_camera/        # Session metadata and blank annotation manifests
  outputs/fixed_camera/     # Existing real-video predictions and features
  outputs/notebooks/migration_verification.json
  archives/
    courtvision_phase5_python.zip # Clean Python snapshot before conversion
    unfinished_phase6_draft.zip   # Inactive draft, not restored
  README.md
  requirements.txt
```

Uploaded weights/video/dataset, other existing data and outputs, presentation/diagram, `previous_version.zip` and `legacy_three_baselines.zip` remain in place. Pose, DTW and homography are inactive preserved work. The unused shooter settings in `pipeline.json` are placeholders from the earlier configuration, not implemented functionality.

## Run the student workflows

Notebook 1 defaults to `USE_CACHED_DETECTIONS = True`: it replays the saved YOLO boxes and recomputes tracking/geometry on the CPU. Loading `best.pt` demonstrates the detector classes but does not repeat inference. Setting the switch to `False` uses the visible YOLO inference function, on the GPU when CUDA is available. A displayed GPU name does not mean cache replay runs on that GPU.

Notebook 2 defaults to `outputs/fixed_camera/`, rebuilds features in memory and displays the five channels. The empty human-label manifest produces a clear pending message; execution continues only to architecture demonstrations. Training remains absent even if labels are later added.

`SAVE_OUTPUTS` and `SAVE_FEATURES` default to `False`. To save new Phase 5 artifacts, enable them in the configuration cells and rerun. Exports use `outputs/notebooks/phase5/` and its `features/` subfolder. To pass a new Notebook 1 export into Notebook 2, change its `PIPELINE_DIR` to that folder. Original outputs remain in place.

`deeplearning.ipynb` is unchanged and remains the legacy YOLO-training reference. Use the two numbered notebooks for the student demonstration; no YOLO retraining was performed during migration.

## Preservation and migration differences

Before conversion, `archives/courtvision_phase5_python.zip` captured 12 source/configuration/test/notebook files from checkpoint `0f669de4b969b04cc7a224b2f6ad759bab6ecaf3` (`courtvision phase5 clean baseline`). It includes a source checksum manifest and hashes for the existing inputs/data/outputs. Large video/weight/data files remain in their original locations.

The package, legacy notebook, tests, configuration, requirements, weights, video, caches, features, existing outputs and prior archives are unchanged. The migration verified 3,907 protected files byte-for-byte, excluding the intentionally updated README and `.gitignore`.

No Phase 5 algorithm difference was detected. The deliberate workflow differences are:

- Important definitions and the pipeline execution steps are visible in notebook cells. Twenty-five copied definitions match the original Python syntax trees exactly.
- Notebook 1 loads and validates the detector classes even in cache mode for teaching; the package's cache-only path did not need to load YOLO.
- Exports are optional and use a separate folder. Exported observation/shot/feature schemas and values remain compatible.
- Notebook 1 omits the unused legacy `shooter` settings from its configuration/metadata. All settings used by the current algorithms match the reference.
- Notebook 2 uses synthetic zeros in evaluation mode to demonstrate shapes. Its future training examples are Markdown only.

## Verify Phase 5

From the project directory:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

The suite contains 22 tests covering geometric rules, missing observations, shot windows, feature invariance, split checks and MLP/CNN shapes and gradients. No labelled basketball accuracy is established by these tests.

Conversion verification is recorded in [migration_verification.json](outputs/notebooks/migration_verification.json):

- Original complete Phase 1–5 suite: **22/22 passed**.
- Same suite applied in memory to the notebook definitions: **22/22 passed**.
- Both student notebooks executed top to bottom without cell errors.
- Real cached-video replay: all **3,378 observations**, **9,844 detection rows** and **28 shot records** match the reference exactly.
- All **19 `[5, 32]` arrays**, their quality metadata and **9 rejection records** match the existing real-video artifacts exactly.
- Optional pipeline and feature exports were checked in disposable folders. A synthetic annotation fixture confirmed that the loader accepts the clean Phase 3 NPZ schema.
- MLP/CNN forward outputs match the reference using identical weights and synthetic inputs at T=24 and T=32. Existing gradient unit tests performed no optimizer updates.
- Fresh YOLO inference on one real frame matched the reference detector adapter on the available GPU. A full fresh-inference video run was not performed; the full-video equivalence check used the verified cache.

## Existing real-video artifacts

`outputs/fixed_camera/` contains observations, metadata, shot CSV/JSON and a verified detection-cache replay for 3,378 frames:

- 28 heuristic candidates: 19 predicted made, 0 predicted miss, 9 unknown.
- 19 usable `[5, 32]` feature files: 16 predicted made and 3 unknown.
- 9 rejected windows: 6 long gaps, 1 insufficient coverage, 2 insufficiently observed boundaries.

Predictions are not ground truth. The feature annotation template intentionally has blank outcome labels. `data/fixed_camera/shots.csv` and `frames.csv` contain headers only. The current clip is development data already used for threshold inspection and must not become a clean held-out test session.

The Phase 3 feature-file schema is retained: `geometric_outcome` remains a separate annotation-template column and is not required inside the saved NPZ metadata. The loader still requires independent human labels and consistent source/session/split metadata; compatibility does not make the unlabelled development data training-ready.

Before future training, humans must confirm true-shot boundaries, independently label visible outcomes, align shot/source IDs and feature paths, and assign whole videos/sessions to honest train/validation/test splits. More independent labelled sessions are needed. Notebook 2 explains these fields and checks directly. MLP/CNN basketball accuracy, loss curves and confusion matrices remain unmeasured.

## Preserved unfinished Phase 6 draft

`archives/unfinished_phase6_draft.zip` is versioned with this checkpoint. It contains the exact pre-cleanup source snapshot, including:

- `courtvision/experiments.py`.
- `.cache/trajectory_training_cells.py` (never integrated into the notebook).
- The later feature-loader/schema, labelled-window preparation and evaluation additions.
- Supporting source files, a draft explanation, source SHA-256 manifest and hashes of protected inputs/data/outputs.

These drafts are not imported by the active project. Extract them into a separate directory for review; do not overwrite the clean baseline with the unfinished snapshot.

## Environment

Dependencies remain in `requirements.txt`. The existing project environment has CUDA-enabled PyTorch and supports the RTX 5070 Ti. The installation command previously used was:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade "torch==2.14.1+cu130" "torchvision==0.29.1+cu130" --index-url https://download.pytorch.org/whl/cu130
```

See the [official PyTorch installation guide](https://pytorch.org/get-started/locally/) when recreating an environment on different hardware. Existing data, weights and outputs remain local artifacts excluded by Git; their files are not removed by this checkpoint.
