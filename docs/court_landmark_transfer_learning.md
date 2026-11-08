# Court Landmark Transfer Learning: ResNet18

This isolated experiment uses the verified 75-image release in `data/court_landmark_training/expanded75_20261108/` (66 train, 5 validation, 4 test). It does not change the integration notebook, teammate models, original annotations or V1/V2 releases.

## Explanation for an AAI3001 presentation

**Transfer learning** starts with a network that already learned useful visual features on another task. Here, ResNet18 starts with the official ImageNet classification weights. Those weights do not already detect CourtVision landmarks: we remove the classifier and add a small spatial decoder trained to predict four A/B/C/D heatmaps. The decoder keeps spatial feature maps, so it can locate points rather than only classify a whole image.

| Stage | What learns? | What stays fixed? | Learning rate in this experiment |
|---|---|---|---|
| Frozen backbone | New heatmap decoder and experimental visibility head: 41,944 parameters | All 11,176,512 pretrained backbone parameters and BatchNorm statistics | New layers: 0.001 |
| Fine-tuning the last stage | New layers plus ResNet `layer4`: 8,435,672 parameters in total | Earlier ResNet stages and all BatchNorm running statistics | Decoder: 0.0001; layer4: 0.00001 |

Freezing reduces the number of parameters learned from a tiny dataset and makes training inexpensive. Fine-tuning lets the later features adapt to court images, but can overfit; we used a smaller learning rate and validation-based early stopping. This follows the feature-extractor and fine-tuning approaches described in the [official PyTorch transfer-learning tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html).

The backbone receives aspect-preserving, padded 192×192 RGB images. We use the official ImageNet channel means/stds, while preserving CourtVision's validated image-coordinate transforms. We do **not** use the classification preset's center crop, which could discard landmarks. The matched random U-Net receives the same normalization and geometry. [Official ResNet18 weight documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).

Visible landmarks supervise Gaussian heatmaps. Hidden landmarks supervise only the visibility head. Uncertain landmarks supervise neither. No missing position is treated as an observed `(0,0)` coordinate.

## Actual results

Three paired seeds were run on CPU. CUDA was unavailable. The official cached weights were hash-verified; no dependency installation or weight download was needed.

| Comparison | Validation PCK@5% | Validation NME |
|---|---:|---:|
| Frozen ResNet18, mean of 3 seeds | 16.67% | 0.16468 |
| Random U-Net, mean of 3 seeds | 6.67% | 0.21153 |
| Best frozen ResNet18 (seed 20261110, epoch 3) | 25.00% | 0.14603 |
| Selected ResNet18 after layer4 fine-tuning (epoch 1) | 20.00% | 0.13807 |
| Selected matched U-Net (seed 20261110, epoch 1) | 5.00% | 0.18199 |

NME is mean native-pixel Euclidean error divided by the original image diagonal. PCK@5% counts points within 5% of that diagonal. Checkpoint selection minimized NME, so fine-tuning was selected despite losing one threshold-correct point (5/20 to 4/20). Both checkpoints are preserved.

Frozen transfer improved NME in all three matched seeds. That is encouraging for this setup, but the selected model still misses 16/20 validation landmarks and sometimes collapses different landmark IDs to nearly the same position. It is not ready for automatic calibration. This is a practical comparison of two different architectures/capacities, not proof that pretraining alone caused the improvement.

The same-court recordings stay grouped in training. Five validation images and only three genuine negative training landmarks are insufficient for a strong generalization or visibility claim. No test inference occurred; the previously inspected test set was excluded from selection. Physical court dimensions remain unverified.

**Recommended next step:** retain transfer learning as a promising baseline, add independent courts and genuine visibility-negative examples, and establish a better independent evaluation set before moving to a larger model or pretrained ViT.

## Artifacts and inference

- [Full experiment report](../outputs/court_landmark_cnn/resnet18_transfer_20261108/REPORT.md)
- [Validation overlays](../outputs/court_landmark_cnn/resnet18_transfer_20261108/validation_comparison.png)
- [Selected ResNet18 checkpoint](../outputs/court_landmark_cnn/resnet18_transfer_20261108/selected/resnet18_best.pt)
- [Best frozen checkpoint](../outputs/court_landmark_cnn/resnet18_transfer_20261108/frozen/20261110/best.pt)
- [Reproducible configuration](../configs/court_landmark_resnet18_transfer.json)
- [Frozen dataset fingerprint](../data/court_landmark_training/expanded75_20261108/freeze.json)

```python
from courtvision.landmark_transfer import TransferPredictor

predictor = TransferPredictor(
    "outputs/court_landmark_cnn/resnet18_transfer_20261108/selected/resnet18_best.pt"
)
landmarks = predictor("path/to/image.png")
# A/B/C/D: candidate_xy in original pixels, visibility_probability,
# heatmap_peak_probability and heatmap_normalized_entropy.
# Visibility/confidence scores are experimental and uncalibrated.
```

To reproduce, use the freeze, run and report commands in the full report with fresh directory names. Existing releases/runs are refused rather than overwritten. Required libraries were already installed: PyTorch, torchvision, NumPy, OpenCV and Matplotlib.

Added implementation files: `courtvision/landmark_transfer.py`, `tools/freeze_court_landmark_expansion.py`, `tools/run_court_landmark_transfer.py`, `tools/report_court_landmark_transfer.py`, `tests/test_landmark_transfer.py`, the configuration and this guide. Existing experimental model/trainer modules are imported, not edited.
