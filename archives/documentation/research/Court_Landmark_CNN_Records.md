# Court landmark CNN experiment records

Historical research evidence collected on 2026-11-14. Each section preserves its original source text except relative link destinations. Statements such as "current", frame defaults, dates and test counts belong to the stated experiment, not the latest backend. These records do not authorize new training or access to protected media.

Read the [current experiments summary](../../../docs/COURTVISION_EXPERIMENTS_AND_EVALUATION.md) first. Original bytes are recoverable from Git commit `053d288895796fdead861447fc42123babbbb6ef`; the [cleanup manifest](../../../docs/COURTVISION_DOCUMENTATION_CLEANUP_MANIFEST.csv) records source hashes and decisions.

<a id="first-cnn"></a>

Original source: `docs/court_landmark_cnn_experiment.md`

<!-- BEGIN PRESERVED SOURCE: docs/court_landmark_cnn_experiment.md -->
# First CourtVision landmark CNN experiment

This is an isolated student experiment. It is **not integrated** into the Q1–Q15
notebook, homography, player mapping, ball tracking or scoring.

The completed run is in
[`outputs/court_landmark_cnn/first_20261102/`](../../../outputs/court_landmark_cnn/first_20261102/REPORT.md).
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
[`configs/court_landmark_cnn_first.json`](../../../configs/court_landmark_cnn_first.json).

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

The code is in [`courtvision/landmark_cnn.py`](../../../courtvision/landmark_cnn.py) and
[`tools/train_court_landmarks.py`](../../../tools/train_court_landmarks.py). The former
contains preprocessing, Gaussian targets, the model, masked losses and inference;
the latter contains training, selection, baseline, metrics and exports.

## Artifacts and validation

- [`best.pt`](../../../outputs/court_landmark_cnn/first_20261102/best.pt): validation-selected weights and schema/configuration.
- [`REPORT.md`](../../../outputs/court_landmark_cnn/first_20261102/REPORT.md): per-landmark errors, visibility confusion, failures and limitations.
- [`test_comparison.png`](../../../outputs/court_landmark_cnn/first_20261102/test_comparison.png): ground truth versus predictions on all four test images.
- [`unlabeled_comparison.png`](../../../outputs/court_landmark_cnn/first_20261102/unlabeled_comparison.png): new IMG_3110 frame 9000, IMG_3111 frame 900 and video_test_5 frame 300. These are existing courts without frame labels, not an independent accuracy benchmark.
- `predictions/train`, `predictions/validation`, `predictions/test`: all 63 labeled examples at native resolution.
- `*_per_landmark.csv`, `*_metrics.json`, `history.csv`, `training_curves.png`: raw predictions, masks, errors and training metrics.
- `source/`, `environment.json`, `input_hashes.json`, `selection.json`, `test_evaluation_protocol.json`: reproducibility and model-selection evidence.

The focused suite passed **59 tests**, including missing-target masks, zero-loss
batches, aspect-ratio/pixel-center round trips, checkpoint reload and visibility
metrics. All **343 protected input files** retained their hashes. Existing labels,
the validated dataset and integration code were not modified. No commit or push
was performed.

<!-- END PRESERVED SOURCE: docs/court_landmark_cnn_experiment.md -->

---

<a id="augmentation-comparison"></a>

Original source: `docs/court_landmark_cnn_v2.md`

<!-- BEGIN PRESERVED SOURCE: docs/court_landmark_cnn_v2.md -->
# Court Landmark CNN V2: conservative augmentation

**This fixed augmentation experiment did not improve generalization consistently.** It preserved the exact 54/5/4 manifests, 276,584-parameter U-Net, losses, inference preprocessing and early-stopping rules. Three V2 seeds were compared with three matched V1 seeds (the original V1 run plus two new controls). Only the validation-selected V2 checkpoint received test inference.

| Comparison | V1 | V2 |
|---|---:|---:|
| Mean validation NME across three seeds | 0.20985 | 0.23108 |
| Mean validation PCK@5% across three seeds | 13.33% | 11.67% |
| Original V1 / selected V2 validation NME | 0.21440 | 0.19440 |
| Original V1 / selected V2 validation PCK@5% | 10.00% | 20.00% |
| Original V1 / selected V2 test NME | 0.22076 | 0.31826 |
| Original V1 / selected V2 test PCK@5% | 12.50% | 0.00% |

V2 has worse validation NME in **all three matched seeds**. The selected seed is **20261103, epoch 1**; training continued to epoch 13 under the original patience rule. Its training PCK is only 16.36%, so the smaller train/validation gap is not a generalization success. No rule was changed to rescue the result.

The selected V2 avoids the original model's outside-image test predictions but still follows wrong court/background features and mixes landmark identities. Test visibility remains TP=8, FP=8, TN=0, FN=0 (50% accuracy; zero specificity). It remains **unvalidated**: training has only two genuine negative points and validation has none. No homography or metric calibration accuracy was calculated.

**Next priority:** add independent courts, realistic partial views and genuinely reviewed visibility negatives for every landmark to a new grouped dataset version. Preserve an untouched final holdout. The current test images were already inspected during V1 diagnosis; V2 excluded them from selection, but their comparison is descriptive rather than a pristine final benchmark. Do not replace the current model or collect many adjacent frames as a substitute for independent courts.

## Artifacts

- [Complete report, per-keypoint metrics and interpretation](../../../outputs/court_landmark_cnn/v2_20261103/REPORT.md)
- [Selected V2 checkpoint](../../../outputs/court_landmark_cnn/v2_20261103/selected/best.pt)
- [Validation V1/V2 overlays](../../../outputs/court_landmark_cnn/v2_20261103/validation_comparison.png)
- [Test V1/V2 overlays](../../../outputs/court_landmark_cnn/v2_20261103/test_comparison.png)
- [Unlabeled comparisons](../../../outputs/court_landmark_cnn/v2_20261103/unlabeled_comparison.png)
- [Augmentation preview](../../../outputs/court_landmark_cnn/v2_20261103/augmentation_preview.png)
- [Matched-seed plot](../../../outputs/court_landmark_cnn/v2_20261103/seed_comparison.png) and [validation curves](../../../outputs/court_landmark_cnn/v2_20261103/validation_curves.png)
- [Selected training graphs](../../../outputs/court_landmark_cnn/v2_20261103/selected/training_curves.png), [protocol](../../../outputs/court_landmark_cnn/v2_20261103/protocol.json), [selection](../../../outputs/court_landmark_cnn/v2_20261103/selection.json)

## Implementation and reproduction

[landmark_augmentation.py](../../../courtvision/landmark_augmentation.py) adds training-only isotropic scale 0.9-1.1 and translations up to 5% of native width/height. Image and named points share the same centered transform. It recomputes Gaussian targets and masks both losses for cropped positives, preserving their original visibility value. It never creates a negative label from cropping. The original mild brightness/contrast and blur remain unchanged; spatial draws use a separate seeded RNG. No flip, rotation, shear or content-masking change was introduced.

The original [landmark_cnn.py](../../../courtvision/landmark_cnn.py) is unchanged. [train_court_landmarks.py](../../../tools/train_court_landmarks.py) now accepts optional augmentation and deferred test/unlabeled export; V1's default behavior remains available. [run_court_landmark_v2.py](../../../tools/run_court_landmark_v2.py) enforces unchanged hyperparameters/manifests and writes cross-seed selection before test inference. [report_court_landmark_v2.py](../../../tools/report_court_landmark_v2.py) builds metrics/graphs from saved predictions without rerunning inference.

From the project-root VS Code PowerShell terminal, use a new output directory:

```powershell
.\.venv\Scripts\python.exe tools/run_court_landmark_v2.py --output outputs/court_landmark_cnn/v2_repeat
.\.venv\Scripts\python.exe tools/report_court_landmark_v2.py --run outputs/court_landmark_cnn/v2_repeat
```

Configuration: [court_landmark_cnn_v2.json](../../../configs/court_landmark_cnn_v2.json). Seeds are 20261102, 20261103 and 20261104. The completed runs used CPU PyTorch with four threads; no dependencies were installed or replaced. Five new training runs took about **73.11 seconds** in training/model selection, excluding exports and diagnostics. The runner uses CUDA automatically when the installed PyTorch supports it.

Inference remains experimental:

```python
from courtvision.landmark_cnn import LandmarkPredictor
predict = LandmarkPredictor("outputs/court_landmark_cnn/v2_20261103/selected/best.pt")
points = predict("path/to/image.png")
```

Returned visibility/confidence scores are uncalibrated. Do not connect these outputs to the integration notebook or homography automatically.

## Verification and changed files

**67 tests passed**, including eight new augmentation tests for real image/coordinate alignment, crop gradients, genuine hidden/unknown targets, all-cropped batches, unchanged caches, deterministic sequences, forbidden transforms and exact V1 validation/test tensors. All **501 protected original files** remained unchanged, including the validated dataset, annotations, V1/diagnosis artifacts, original model module, teammate models and integration notebook. The final audit also checks manifest/checkpoint hashes and that unselected runs have no test predictions.

Added: the augmentation module, V2 configuration, V2 runner, V2 report generator, [test_landmark_augmentation.py](../../../tests/test_landmark_augmentation.py), and this document. Modified: the isolated experimental trainer to support optional augmentation and test deferral. Generated results remain under the existing ignored `outputs/` directory. Earlier untracked work was retained. No commit or push was performed.

<!-- END PRESERVED SOURCE: docs/court_landmark_cnn_v2.md -->
