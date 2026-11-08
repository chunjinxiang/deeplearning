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

- [Complete report, per-keypoint metrics and interpretation](../outputs/court_landmark_cnn/v2_20261103/REPORT.md)
- [Selected V2 checkpoint](../outputs/court_landmark_cnn/v2_20261103/selected/best.pt)
- [Validation V1/V2 overlays](../outputs/court_landmark_cnn/v2_20261103/validation_comparison.png)
- [Test V1/V2 overlays](../outputs/court_landmark_cnn/v2_20261103/test_comparison.png)
- [Unlabeled comparisons](../outputs/court_landmark_cnn/v2_20261103/unlabeled_comparison.png)
- [Augmentation preview](../outputs/court_landmark_cnn/v2_20261103/augmentation_preview.png)
- [Matched-seed plot](../outputs/court_landmark_cnn/v2_20261103/seed_comparison.png) and [validation curves](../outputs/court_landmark_cnn/v2_20261103/validation_curves.png)
- [Selected training graphs](../outputs/court_landmark_cnn/v2_20261103/selected/training_curves.png), [protocol](../outputs/court_landmark_cnn/v2_20261103/protocol.json), [selection](../outputs/court_landmark_cnn/v2_20261103/selection.json)

## Implementation and reproduction

[landmark_augmentation.py](../courtvision/landmark_augmentation.py) adds training-only isotropic scale 0.9-1.1 and translations up to 5% of native width/height. Image and named points share the same centered transform. It recomputes Gaussian targets and masks both losses for cropped positives, preserving their original visibility value. It never creates a negative label from cropping. The original mild brightness/contrast and blur remain unchanged; spatial draws use a separate seeded RNG. No flip, rotation, shear or content-masking change was introduced.

The original [landmark_cnn.py](../courtvision/landmark_cnn.py) is unchanged. [train_court_landmarks.py](../tools/train_court_landmarks.py) now accepts optional augmentation and deferred test/unlabeled export; V1's default behavior remains available. [run_court_landmark_v2.py](../tools/run_court_landmark_v2.py) enforces unchanged hyperparameters/manifests and writes cross-seed selection before test inference. [report_court_landmark_v2.py](../tools/report_court_landmark_v2.py) builds metrics/graphs from saved predictions without rerunning inference.

From the project-root VS Code PowerShell terminal, use a new output directory:

```powershell
.\.venv\Scripts\python.exe tools/run_court_landmark_v2.py --output outputs/court_landmark_cnn/v2_repeat
.\.venv\Scripts\python.exe tools/report_court_landmark_v2.py --run outputs/court_landmark_cnn/v2_repeat
```

Configuration: [court_landmark_cnn_v2.json](../configs/court_landmark_cnn_v2.json). Seeds are 20261102, 20261103 and 20261104. The completed runs used CPU PyTorch with four threads; no dependencies were installed or replaced. Five new training runs took about **73.11 seconds** in training/model selection, excluding exports and diagnostics. The runner uses CUDA automatically when the installed PyTorch supports it.

Inference remains experimental:

```python
from courtvision.landmark_cnn import LandmarkPredictor
predict = LandmarkPredictor("outputs/court_landmark_cnn/v2_20261103/selected/best.pt")
points = predict("path/to/image.png")
```

Returned visibility/confidence scores are uncalibrated. Do not connect these outputs to the integration notebook or homography automatically.

## Verification and changed files

**67 tests passed**, including eight new augmentation tests for real image/coordinate alignment, crop gradients, genuine hidden/unknown targets, all-cropped batches, unchanged caches, deterministic sequences, forbidden transforms and exact V1 validation/test tensors. All **501 protected original files** remained unchanged, including the validated dataset, annotations, V1/diagnosis artifacts, original model module, teammate models and integration notebook. The final audit also checks manifest/checkpoint hashes and that unselected runs have no test predictions.

Added: the augmentation module, V2 configuration, V2 runner, V2 report generator, [test_landmark_augmentation.py](../tests/test_landmark_augmentation.py), and this document. Modified: the isolated experimental trainer to support optional augmentation and test deferral. Generated results remain under the existing ignored `outputs/` directory. Earlier untracked work was retained. No commit or push was performed.
