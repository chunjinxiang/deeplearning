# First CourtVision landmark CNN experiment

This is an isolated student experiment. It is **not integrated** into the Q1–Q15
notebook, homography, player mapping, ball tracking or scoring.

The completed run is in
[`outputs/court_landmark_cnn/first_20261102/`](../outputs/court_landmark_cnn/first_20261102/REPORT.md).
The name reflects the starting UTC date. It used the unchanged validated release
`data/court_landmark_training/first_experiment_20261102/` (54 train / 5 validation /
4 test images), random initialization, seed 20261102 and a 276,584-parameter
U-Net-style CNN. The CPU-only PyTorch environment cannot use the installed RTX
4060 Ti; no packages or working environments were replaced.

## Actual result

Early stopping ended training at epoch 27. Validation selected **epoch 15**;
training/model selection took **23.5 seconds** on CPU with four threads.

| Partition | Mean native pixel error | Mean error / image diagonal | PCK within 5% diagonal |
|---|---:|---:|---:|
| Training | 33.73 | 3.24% | 80.37% |
| Validation | 194.05 | 21.44% | 10.00% |
| Test | 236.72 | 22.08% | 12.50% |

The test mean-position baseline has **18.49%** diagonal error, better than the CNN.
Test visibility accuracy is **50%**, with **8 false positives and zero true
negatives**: the visibility head marks every landmark visible. Two coordinate
predictions fall outside the test image and are rejected by the public bounds gate.
The result demonstrates working training/inference machinery, not useful new-court
calibration. The training/validation gap is consistent with overfitting/domain shift.

The test has only eight coordinate targets across two images. The other two test
images are visibility-only. Physical dimensions are unverified and no homography
or metric accuracy was calculated. Scores are uncalibrated. Further experiments
need more independent labeled courts, visibility negatives and a new final test
set after the current test observations have informed development.

## Run from the VS Code PowerShell terminal

From the project root:

```powershell
.\.venv\Scripts\python.exe tools\train_court_landmarks.py `
  --output outputs/court_landmark_cnn/new_run

.\.venv\Scripts\python.exe tools\report_court_landmark_experiment.py `
  --run outputs/court_landmark_cnn/new_run
```

Outputs must be new directories. The training script verifies hashes and exact
split membership, selects on validation only, freezes `best.pt`, and then evaluates
test once. It supports CUDA automatically when `torch.cuda.is_available()` is true.
The same practical configuration works on CPU. Configuration is in
[`configs/court_landmark_cnn_first.json`](../configs/court_landmark_cnn_first.json).

## Inference

```python
import cv2
from courtvision.landmark_cnn import LandmarkPredictor

predict = LandmarkPredictor("outputs/court_landmark_cnn/first_20261102/best.pt")
points = predict(cv2.imread("path/to/court_image.png"))  # BGR uint8
print(points["A"])
```

Each A/B/C/D result includes `xy`, `candidate_xy`, `visible`,
`visibility_probability`, `in_image`, `heatmap_peak_probability`, and
`heatmap_normalized_entropy`. Native-image coordinates are restored through the
exact letterbox transform. `xy` is null when visibility or bounds reject a point;
`candidate_xy` is a raw diagnostic prediction and can be outside the image.
Neither scores nor a four-point prediction certify court geometry.

The code is in [`courtvision/landmark_cnn.py`](../courtvision/landmark_cnn.py) and
[`tools/train_court_landmarks.py`](../tools/train_court_landmarks.py). The former
contains preprocessing, Gaussian targets, the model, masked losses and inference;
the latter contains training, selection, baseline, metrics and exports.

## Artifacts and validation

- [`best.pt`](../outputs/court_landmark_cnn/first_20261102/best.pt): validation-selected weights and schema/configuration.
- [`REPORT.md`](../outputs/court_landmark_cnn/first_20261102/REPORT.md): per-landmark errors, visibility confusion, failures and limitations.
- [`test_comparison.png`](../outputs/court_landmark_cnn/first_20261102/test_comparison.png): ground truth versus predictions on all four test images.
- [`unlabeled_comparison.png`](../outputs/court_landmark_cnn/first_20261102/unlabeled_comparison.png): new IMG_3110 frame 9000, IMG_3111 frame 900 and video_test_5 frame 300. These are existing courts without frame labels, not an independent accuracy benchmark.
- `predictions/train`, `predictions/validation`, `predictions/test`: all 63 labeled examples at native resolution.
- `*_per_landmark.csv`, `*_metrics.json`, `history.csv`, `training_curves.png`: raw predictions, masks, errors and training metrics.
- `source/`, `environment.json`, `input_hashes.json`, `selection.json`, `test_evaluation_protocol.json`: reproducibility and model-selection evidence.

The focused suite passed **59 tests**, including missing-target masks, zero-loss
batches, aspect-ratio/pixel-center round trips, checkpoint reload and visibility
metrics. All **343 protected input files** retained their hashes. Existing labels,
the validated dataset and integration code were not modified. No commit or push
was performed.
