# CourtVision

## 1. Project overview

CourtVision is a student computer-vision project that follows a basketball from object detection to shot analysis. The project makes the detector's development visible before using it on video. The trajectory MLP and 1D CNN are implemented but have not been trained on sufficient independent human-labelled basketball data.

## 2. Simplified pipeline

Inspect the basketball dataset -> EDA and dataset challenges -> generic pretrained YOLO11n baseline -> fine-tune YOLO11n -> evaluate and save a basketball detector -> track the ball in video -> geometric shot predictions -> [5, 32] features -> small MLP / 1D CNN architectures.

`config.py` is the single source of truth for input/output paths and creates required folders. No path editing is needed between notebooks.

## 3. Repository structure

```text
deeplearning/
  00_yolo_baseline_and_training.ipynb
  01_shot_pipeline.ipynb
  02_trajectory_classifier.ipynb
  config.py
  models/
    yolo11n.pt
    basketball_yolo_best.pt
    basketball_yolo_model_info.json
  data/
    basketball_dataset.zip
    basketball/                  # Prepared train/val/test images and labels
    videos/demo.mp4
    annotations/shot_ground_truth.csv
    fixed_camera/
      sessions.csv
      shots.csv
      frames.csv
  outputs/
    eda/                         # Dataset summaries and six presentation figures (confidence optional)
    pipeline/                    # detections.csv, observations.json, shots.json/csv, metadata.json
      courtvision_demo.mp4
      trajectory_example.png
    features/                    # .npz arrays, blank annotation template, rejected windows
    model_results/
      detector/                  # Real baseline examples, detector metrics and plots
      rebuild_verification.json
  archive/                       # Previous notebooks, documentation and provenance
  best.pt                        # Original supplied weights, preserved
  my_basketball_video.mp4         # Original supplied video, preserved
  README.md
  requirements.txt
```

The existing environment `.venv/`, Git history and small runtime caches remain. Previous outputs are retained in `outputs/notebooks/phase5/` as inactive reference material. Large weights, videos, datasets and generated outputs are local files excluded from Git; the notebooks contain saved demo outputs.

## 4. Setup

Use the existing `.venv/Scripts/python.exe` notebook kernel in VS Code. Restart the kernel when changing the environment. For a fresh environment, install `requirements.txt`; CUDA use additionally requires a CUDA-enabled PyTorch build appropriate for the machine. The supplied environment already detects the RTX 5070 Ti.

The existing model, video and basketball dataset have been copied to the stable paths shown above. Generic YOLO11n is downloaded automatically by Ultralytics only if it is absent. On another machine, provide these local input assets before running. Missing-stage messages name the notebook or file needed next.

## 5. Step 00 - YOLO baseline and fine-tuning

Run **00_yolo_baseline_and_training.ipynb** first.

It inspects the original seven classes, maps them to `ball`, `hoop`, `player`, and adds EDA before the generic baseline and fine-tuning: dataset splits, class distribution, relative bounding-box area, objects per image, and public-training versus fixed-camera examples. Tables and presentation figures are saved in `outputs/eda/`; optional confidence analysis reuses matching cached video detections (confidence is not accuracy). The preserved dataset has 816 training, 80 validation and 58 test images.

YOLO11n is a lightweight starting point for student hardware, not a proven best basketball model. The original settings are visible: 30 epochs, image size 640, batch size 8, seed 42 and the previous class mapping. The original `optimizer=auto` choice is retained; checkpoint metadata reports its resolved optimizer. Windows uses zero data-loader workers. See the [official YOLO11 model documentation](https://docs.ultralytics.com/models/yolo11/) for the pretrained model and variant benchmarks.

`TRAIN_YOLO = False` reuses the supplied basketball detector. Change it to `True` only when intentionally retraining. The actual `model.train(...)` call is visible. After training, the selected best checkpoint is automatically copied to `models/basketball_yolo_best.pt`. The original root `best.pt` is preserved.

Detector evaluation uses the provided validation/test splits separately. `EVALUATE_YOLO = False` reuses matching saved measurements, or computes them if absent/stale; set it to `True` for an explicit reevaluation. No retraining was performed during this rebuild. The notebook compares generic and fine-tuned detections on exactly the same frames and settings, then writes checkpoint provenance to `models/basketball_yolo_model_info.json`.

Dataset attribution: [Roboflow Basketball Hoop, Ball and Player v4](https://universe.roboflow.com/basketball-stat-tracker/basketball-hoop-ball-and-player/dataset/4), CC BY 4.0 as recorded in the supplied dataset YAML.

## 6. Step 01 - Shot pipeline

Run **01_shot_pipeline.ipynb** second.

It loads the stable detector and demo video, then reuses the tested ball/hoop tracking, short-gap interpolation, candidate windows and geometric MADE/MISS/UNKNOWN rules. It uses cached detections when matching cache files exist and prints the mode. Set `USE_CACHED_DETECTIONS = False` to force fresh inference. If no cache exists, fresh inference is selected automatically.

Both modes publish the same stable files under `outputs/pipeline/`. The annotated video is `courtvision_demo.mp4`; `SAVE_TRAJECTORY_VIDEO` controls that existing visual export. The video is an offline trajectory replay with interpolated points marked and geometric outcomes shown when candidates end. It is not a live-detection or accuracy claim.

Review shots in `data/annotations/shot_ground_truth.csv`: fill `is_real_shot` and independently label visible true-shot `outcome` values. Mark false candidates false, add missed true events with unique IDs, and review boundaries using the optional flags/notes. The notebook requires completed labels and manually verified shot-ID alignment before geometric evaluation. Predictions are never copied into ground truth.

## 7. Step 02 - Trajectory classifier

Run **02_trajectory_classifier.ipynb** third.

It automatically reads the pipeline observations/windows, applies the preserved quality checks and writes features under `outputs/features/`. Each shot is resampled to T=32 with five trajectory channels: dx, dy, vx, vy and confidence. These are not RGB channels. Position is relative to the hoop; velocity channels are differences per resampled time step, not physical speed.

The MLP flattens the features; the 1D CNN learns local temporal patterns. Both definitions and layer explanations are visible. BatchNorm is retained, with a note about evaluating small-batch behavior later. Synthetic shape/gradient checks exercise the software without optimizer updates. Training/validation examples remain Markdown only.

**Architecture implemented; basketball training/evaluation pending sufficient independent human-labelled data.** No basketball MLP/CNN accuracy, F1, loss curves or confusion matrices are claimed.

Keep complete human-labelled feature records in `data/fixed_camera/shots.csv`, with source IDs, boundaries, split and feature path. The exported annotation template is regenerated, so do not store completed labels only in that generated template. Split whole videos/sessions using `sessions.csv`; do not randomly distribute the same video's shots across train/test.

## 8. Current results

Actual evaluation of the current basketball checkpoint on the supplied public detector splits:

| Split | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| val | 0.892 | 0.844 | 0.883 | 0.600 |
| test | 0.883 | 0.863 | 0.885 | 0.570 |

These are bounding-box detection metrics, not shot-outcome or MLP/CNN metrics. Full values, per-class results and input fingerprints are in `outputs/model_results/detector/evaluation.json`. Ball mAP50-95 is lower than hoop/player on both measured splits (approximately 0.379 validation and 0.387 test).

The demo video produces 3,378 observations and 28 candidates: 19 geometrically predicted MADE and 9 UNKNOWN. Feature checks accept 19 sequences and reject 9 windows. Accepted sequences include 16 predicted MADE and 3 UNKNOWN, all without independent human outcomes so far.

Verification: all three notebooks ran top to bottom; 22 Phase 5 tests passed against their visible definitions; all prior observation/shot records, 19 arrays and 9 rejection records matched. Missing-input messages and saved detector-evaluation reuse were checked. The annotated MP4 decodes all 3,378 frames. The enabled YOLO-training branch was inspected but not executed.

## 9. Current limitations

- The supplied public detector splits are not a newly established session-independent benchmark. Do not infer camera/player generalization solely from these metrics.
- On the three fixed demo frames at 640 pixels and confidence 0.25, generic and fine-tuned models detect person/player, while the fine-tuned model misses ball/hoop. The notebook shows this honestly. Notebook 01 retains its earlier 1280-pixel / 0.10-confidence settings; those are a different operating point.
- Small-ball detection, occlusion, interpolation and 2D crossing rules can produce uncertain or incorrect outcomes. Shot accuracy still needs human review.
- The current clip is development data already used for inspection. It cannot become an untouched test session.
- Retraining with different library/hardware versions is not guaranteed to reproduce weights or metrics bit-for-bit. Saved checkpoint metadata and the archived Colab notebook identify the earlier configuration; current evaluation has its own recorded provenance.

## 10. Next steps

Complete independent shot annotations, collect enough videos/sessions with both outcomes, establish honest train/validation/test groups, then separately approve and implement trajectory-classifier training. Larger YOLO variants may be compared later if measured small-ball weaknesses justify it.

Archived / Future Work: earlier notebooks and documentation are in `archive/`; the previous branch `baseline-model` remains unchanged. Abandoned pose/homography and other legacy experiments remain only in the external reference backup and are not imported or active here.
