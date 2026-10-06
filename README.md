# CourtVision - Phase 5 clean baseline

This checkpoint freezes the completed Phases 1-5. It does not include an active trajectory-training loop, shooting-zone system or application dashboard.

## Active scope

1. Reused YOLO11 detector and public Roboflow preparation/training/evaluation.
2. Ball/hoop tracking, bounded shot windows and geometric MADE/MISS/UNKNOWN predictions.
3. Hoop-relative trajectory extraction with configurable `[5, T]` features and quality checks.
4. Small MLP architecture.
5. Custom 1D CNN architecture.

The MLP and CNN are untrained architectures. Shape and gradient checks are software tests, not basketball performance measurements.

## Structure

```text
deeplearning/
  deeplearning.ipynb         # Existing YOLO workflow and trajectory demonstration
  courtvision/
    __init__.py
    core.py                 # Preserved detector, trackers and geometric rules
    pipeline.py             # Shot windows and observation exports
    features.py             # Features, annotation loading and integrity checks
    models.py               # MLP and CNN architectures
    evaluation.py           # Existing manually aligned geometric-shot evaluation
  configs/pipeline.json
  tests/test_courtvision.py
  data/fixed_camera/        # Session metadata and blank annotation manifests
  outputs/fixed_camera/     # Existing real-video predictions and features
  archives/unfinished_phase6_draft.zip
  README.md
  requirements.txt
```

Uploaded weights/video/dataset, other existing data and outputs, presentation/diagram, `previous_version.zip` and `legacy_three_baselines.zip` remain in place. Pose, DTW and homography are inactive preserved work. The unused shooter settings in `pipeline.json` are placeholders from the earlier configuration, not implemented functionality.

## Run the existing notebook

Select `.venv/Scripts/python.exe` as the VS Code notebook kernel and restart it after changing packages. The setup cell prints the CUDA status and GPU name. Default `TRAIN_YOLO = False` and `TRAJECTORY_MODE = "saved"` reuse existing results.

YOLO preparation, training and evaluation remain in section 2. The existing geometric trajectory demonstration remains in section 3. The newer `pipeline.py` and `features.py` modules were exercised directly; this checkpoint does not add notebook integration or neural-network training sections.

## Verify Phase 5

From the project directory:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

The suite contains 22 tests covering geometric rules, missing observations, shot windows, feature invariance, split checks and MLP/CNN shapes and gradients. No labelled basketball accuracy is established by these tests.

## Existing real-video artifacts

`outputs/fixed_camera/` contains observations, metadata, shot CSV/JSON and a verified detection-cache replay for 3,378 frames:

- 28 heuristic candidates: 19 predicted made, 0 predicted miss, 9 unknown.
- 19 usable `[5, 32]` feature files: 16 predicted made and 3 unknown.
- 9 rejected windows: 6 long gaps, 1 insufficient coverage, 2 insufficiently observed boundaries.

Predictions are not ground truth. The feature annotation template intentionally has blank outcome labels. `data/fixed_camera/shots.csv` and `frames.csv` contain headers only. The current clip is development data already used for threshold inspection and must not become a clean held-out test session.

The Phase 3 feature-file schema is retained: `geometric_outcome` remains a separate annotation-template column and is not required inside the saved NPZ metadata. The loader still requires independent human labels and consistent source/session/split metadata; restoring compatibility does not make the unlabelled development data training-ready.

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
