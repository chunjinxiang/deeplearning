# Model development: what we tried, compared and improved

This page lists **every model we built or compared**, in the order we built them, with the numbers that made us keep or drop each one. It covers the four parts of CourtVision:

1. Detector
2. Made / missed
3. Pose / form consistency
4. Court mapping

Every number comes from a committed result file or notebook output. The source is named next to each table. Read [How to read the numbers](#how-to-read-the-numbers) first. Several tests reuse development footage, and the tables say so.

**Contents**

- [Summary: how far each part improved](#summary-how-far-each-part-improved)
- [How to read the numbers](#how-to-read-the-numbers)
- [1. Detector: YOLO11n](#1-detector-yolo11n)
- [2. Made / missed classifier](#2-made--missed-classifier)
- [3. Pose: personalised form consistency](#3-pose-personalised-form-consistency)
- [4. Court mapping](#4-court-mapping)
- [Models in the final system](#models-in-the-final-system)

---

## Summary: how far each part improved

| Part | Where we started | Where we ended | Same test? |
|---|---|---|---|
| Detector | Public YOLO11n: **67** false ball and **48** false hoop detections on 44 practice frames | Fine-tuned on our frames: **4** and **0** | Yes, the same 44-frame audit |
| Made / missed | Geometric rim-crossing rule: **0/44**, then **26/44** after fixes, on a new practice recording | GRU on ball trajectories, fully automatic live pipeline: **33/44** (CNN **34/44**) | The same 44-shot recording. It became development data after tuning |
| Made / missed | Image classifier (ResNet18 + MLP): found **1 of 4** makes (balanced acc. **53.7%**) | Combined GRU on a session never trained on: balanced acc. **80.5% / 86.0%** (two cameras) | Different tests. See section 2 |
| Pose scoring | Our deep models on motion capture, random cameras: AUC **0.57–0.59** | Upper-body MotionBERT scorer: **0.79**. Locked real-video test: **0.80** | The same SPL protocol |
| Pose estimator (Lite) | Stock yolo11n-pose: PCK@0.1 **0.16** on court footage | Distilled student: **0.61** (outdoor only: 0.12 → 0.34) | The same TrackID3x3 test clips |
| Court mapping | Learned court models: test error **22%** of the image diagonal (worse than guessing the average position) | Manual 4-corner homography: **39 of 44** shots located, 5 withheld | Not comparable. Learned models were dropped |

---

## How to read the numbers

- **Balanced accuracy** is the average of made-recall and missed-recall. Most shots are misses. On the 88-shot new-visit test, always guessing "missed" scores **76% accuracy** but only **50% balanced accuracy**. So we report balanced accuracy and both recalls, not plain accuracy alone.
- **Three seeds averaged.** Every trajectory model is trained three times (seeds 17, 29, 43), and the three probability outputs are averaged. We never pick the best seed after seeing a result.
- **Test scope matters.** Each table names its data. "Development" data was used while choosing designs, so it is not an independent test. The **new visit on 6 November** is the cleanest test: never trained on, with labels fixed before predictions. Its two cameras see the **same 88 shots**, which is 88 shots seen twice, not 176.
- **Offline vs live.** Offline tests use SAM 2 ball tracks and known shot boundaries. The live app tracks the ball with YOLO and finds shots by itself, so its numbers are lower.
- **Labels.** Most outcome labels came from AI-assisted visual review of the footage. Ambiguous shots were confirmed by the team.

---

## 1. Detector: YOLO11n

Classes are ball, hoop and player. Code is in `courtvision/core.py` (`YOLODetector`). Training history is in `archive/notebooks/detection/CourtVision_YOLO_Training_History.ipynb`. Evidence is in `docs/presentation/shooting_20261126/detector_*`.

| Step | Data | Training | Result |
|---|---|---|---|
| 1. Public baseline (`best.pt`) | Roboflow "Basketball Hoop, Ball and Player" v4, reduced to 3 classes | YOLO11n, 30 epochs, 640 px | Detected heads and logos as balls on our footage |
| 2. First fine-tune (`best_custom.pt`) | **185 frames** we labelled (37 shots, 2 videos), split by shot: 145 train / 40 val | 30 epochs, 960 px, AdamW lr 1e-3, early stopping (patience 10), Colab T4 | Fewer false balls |
| 3. Practice adaptation (`best_custom_v2.pt`, **deployed**) | +60 frames from our practice court: 205 train / 40 val | Early-stopped at epoch 28, best epoch 18 | Val mAP50 **0.973**, mAP50-95 **0.863** (ball 0.80, hoop 0.88, player 0.90) |

The validation frames share videos with training, so mAP is a development number. What mattered was the separate 44-frame audit: one random frame per shot, none used in training, confidence 0.10, IoU 0.5.

| Class | Public model: TP / FP / FN | Adapted model: TP / FP / FN | Precision |
|---|---|---|---|
| Ball | 43 / **67** / 1 | 44 / **4** / 0 | 39% → **92%** |
| Hoop | 44 / **48** / 0 | 44 / **0** / 0 | 48% → **100%** |
| Player | 73 / 1 / 18 | 86 / 46 / 5 | 99% → 65% (accepted trade-off: ball and hoop drive the shot logic) |

Also tried and rejected:
- **Higher confidence thresholds:** 19/44 correct shots at 0.50, against 26/44 at 0.10.
- **A near-hoop size filter.**
- **High-resolution retries at the rim.** Hoop-crop recovery was kept as an option: 31/44 on the practice recording.

---

## 2. Made / missed classifier

### 2.1 Four generations of model

| Generation | Model | Best result | Why we moved on |
|---|---|---|---|
| A. Geometric rule | "The ball crosses the rim line going down, inside the hoop box" (`courtvision/core.py: ShotAnalyzer`) | 36/37 on the footage it was tuned on; **0/44** on a new recording, then 26/44 after fixes; 12/23 on a frozen same-session test | Brittle and camera-specific |
| B. Trajectory MLP / 1D CNN (first try) | Small networks on a `[5 × 32]` hoop-relative ball path (`courtvision/models.py`) | 1D CNN 62.3%, MLP 53.3% on 77 trajectories | Few, noisy trajectories; poor transfer between recordings |
| C. Image classifier | Frozen ImageNet **ResNet18** over 32 frames → MLP or temporal-CNN head (`courtvision/video_classifier.py`), pretrained on **Basketball-51** (10,279 clips, split by game: 6,110 / 2,144 / 2,025) | Public test: MLP **69.7%**, temporal CNN **73.0%**. On our footage: 15/21 but **1 of 4 makes** (balanced acc. 53.7%) | Collapsed to "missed" on our court |
| D. **Trajectory GRU** (current) | SAM 2.1 Tiny ball track → **32 steps × 6 features** → GRU with 16 hidden units (`courtvision/trajectory_classifier.py`) | See 2.3 and 2.5 | Deployed |

Fixes tried on generation C, none of which solved it (23-shot practice validation, balanced accuracy):

| Attempt | Result |
|---|---|
| Longer ending window, MLP | 78.6% (made recall still 57%) |
| Fine-tune ResNet18's last block + temporal CNN | 76.3% on validation, but **0 of 4 makes** on the 21-shot test |
| Basket-aligned crops | 76.3% → 65.2% |
| GRU over image features | 69.2% |
| Adding 31 public clips | MLP 72.3% → 60.7% |

The CNN's predictions barely changed when frame order was reversed. That told us raw pixels mostly carried background, not the ball's motion.

### 2.2 What the trajectory model sees

- **Window:** we find where the ball comes closest to the rim after the top of its arc, and take **0.75 s before → 1.25 s after** that moment.
- **32 time steps.** Each step has 6 numbers:
  - ball x and y relative to the hoop, in hoop widths;
  - ball velocity in x and y;
  - two "ball seen" flags.
- **Model:** a GRU with 16 hidden units that only updates on steps where the ball was really seen, then a linear layer for made / missed. That's **1,186 parameters**, or 3,558 for the three-seed ensemble.
- **Training:** AdamW lr 1e-3, weight decay 1e-3, batch 16, 30 epochs, gradient clipping 1.0, class-weighted cross-entropy, normalisation from training data only, final epoch kept.

### 2.3 How the GRU improved, step by step

Each step changed one thing and kept the rest fixed. Metric: balanced accuracy, mean of three seeds.

| Step | Change | Test | Before | After |
|---|---|---|---|---|
| 1 | Whole attempt → **rim-centred window** | Train on one practice recording, test on the other (67 / 42 shots) | 55.5% and 60.9% | **69.9%** and **69.4%** (all 6 seed/fold pairs improved) |
| 2 | **+17 public shots** (TrackID3x3 Outdoor): 109 → 126 shots | 23-shot practice validation | 65.2% | 69.2% |
| 3 | **+399 more public shots**: 126 → 525 | 23-shot practice validation | 69.2% | **85.7%** |
| 3b | the same 525-shot model | Separate public camera (TrackID3x3 Drone, 20 shots, never trained on) | 13/20 (65.5%) | **17/20 (79.8%)**, but own-footage repeat fell from 20/21 to 19/21 |
| 4 | **Longer ending**: 0.75 s → 1.25 s after the rim, to see rebounds (126 shots) | 23-shot practice validation | 69.2% | **82.6%** |
| 4b | the same | Drone camera, 20 shots | 65.5% | **84.5%** |
| 5 | **Mirror augmentation** (flip trajectories left/right during training, p = 0.5) | Public tripod clip, 16 shots | 75.0% | **93.8%** (fixed 3 rebound false-makes), but practice validation fell to 54.9% |
| 6 | **Combined GRU** = longer ending + mirror augmentation | Practice validation / public tripod | 69.2% / 75.0% | **78.6% / 93.8%** |

Source: `docs/presentation/shooting_20261126/gru_ablation.csv`; `notebooks/shot_02_modelling.ipynb` sections 14–18.

### 2.4 Same inputs, three architectures

All three models were trained on the same 126 shots with the same 32 × 6 inputs, recipe and seeds. Only the network changes. Source: `docs/presentation/shooting_20261126/architecture_summary.csv`.

| Model | Parameters (×3 seeds) | Practice val. (23) | Public tripod (16) | New visit, camera JX (88) | New visit, camera JY (88) |
|---|---:|---:|---:|---:|---:|
| **GRU (deployed default)** | 1,186 (3,558) | 78.6% | **93.8%** | **80.5%** | 86.0% |
| 1D CNN (selectable option) | 1,122 (3,366) | **85.7%** | 87.5% | 78.3% | **87.6%** |
| MLP (research comparison) | 3,122 (9,366) | 78.6% | 56.3% (found 2 of 8 makes) | 78.0% | 76.3% |
| Always "missed" (baseline) | — | 50.0% | 50.0% | 50.0% | 50.0% |

The MLP memorised training (95.2% correct) but transferred worst. The 1D CNN is a credible alternative, so the dashboard offers it. The GRU stays the default because it was fixed before the test and is steadier in the live pipeline (2.6).

### 2.5 The clean test: a new session, two cameras

The 6 November visit was never used in training. Its 88 shots (21 made, 67 missed) were labelled before any prediction, using SAM 2 tracks and known shot boundaries. Source: `docs/presentation/shooting_20261126/new_visit_gru_comparison.csv`.

| Frozen model | JX: correct / balanced | JY: correct / balanced |
|---|---|---|
| Frozen baseline GRU (126 shots) | 68/88 · 80.2% | 46/88 · 60.5% |
| Longer ending | 67/88 · 79.4% | 56/88 · 69.6% |
| **Combined GRU (declared primary before the test)** | **75/88 · 80.5%** | **78/88 · 86.0%** |
| Expanded training (525 shots) | 79/88 · 90.0% | 75/88 · 87.0% |

The Combined GRU was named as the primary candidate **before** this test, so it stays the deployed model. The 525-shot model scored higher here. That is a good lead for future work, but choosing it now would mean selecting on the test.

### 2.6 From classifier to automatic live app

The live app has no SAM 2 and no human shot boundaries. It tracks the ball with YOLO, finds shots automatically, and scores with the same frozen model.

| Live-pipeline test | GRU | 1D CNN |
|---|---|---|
| 44-shot practice recording, full frame rate (development data) | **33/44** (75.0%, balanced 75.0%) | **34/44** (77.3%) |
| ≈10 fps processed, original sampler | 27/44 (made recall only 1/16) | 29/44 |
| ≈10 fps, **nearest-measured sampler** (input fix) | **31/44** (balanced 70.1%) | 30/44 |
| ≈5 fps, nearest-measured sampler | 26/44 (13 shots never detected) | 24/44 |
| New visit, same 88 shots, fully automatic, camera JX | 66/88 (balanced 70.5%) | 67/88 (71.3%) |
| New visit, camera JY | 66/88 (balanced 68.9%) | 62/88 (59.4%) |
| Miniature hoop in a room, 24 Nov rehearsal (room mode) | 8/15 | **10/15** (7/8 makes, 3/7 misses) |

Offline, with SAM tracks, we reached 75–78/88. Fully automatic, we reached 66/88. Finding and tracking the shot is the bottleneck, not the classifier. For the miniature hoop, the 1D CNN with the room input profile is recommended: 105/123 on earlier room recordings (development data), against 79/123 for the GRU.

---

## 3. Pose: personalised form consistency

The player records **10 reference shots**. Every later shot gets a 0–100 consistency score, per-phase scores (load / set / release / follow-through) and a posture cue such as *"Release: shooting elbow further out than your usual shots"*. The score measures consistency with the player's **own** shots, not "correct technique" and not a make probability.

**Data and training strategy**
- **SPL Open Data:** 5 shooters, 583 free throws, 3D motion capture, projected through random **virtual cameras** (yaw −70° to 70°).
- **Synthetic faults injected in 3D:** elbow flare, short follow-through, guide-hand push, reduced knee bend and timing shift. Bone lengths stay within 2%, so models can't cheat.
- **Evaluation:** leave one player out. Fault-detection AUC: can the score tell a faulted shot from a clean one?

### 3.1 Scorer models, in the order built

Fault-detection AUC on SPL with a random camera per shot (0.5 = chance). Source: `docs/figures/figures.json` (development), `data/pose/results_summary.csv`.

| Model | Type | AUC | Decision |
|---|---|---:|---|
| B2: PCA + Mahalanobis | Classical baseline | 0.765 | Kept (identity, option) |
| v1 temporal CNN, contrastive (NT-Xent) | Deep, ours | 0.573 | Dropped: it ignored the arms |
| Masked CNN | Deep, ours | 0.565 | Dropped |
| v2 spatio-temporal transformer, masked-motion pretraining | Deep, ours | 0.586 | Dropped |
| Comparator (cross-attention, trained on 4 fault types) | Deep, ours | 0.533 on unseen fault types (B2 0.744) | Dropped: didn't generalise to new faults |
| 3D lifter | Deep, ours | 0.657 on unseen fault types (B2 0.744) | Dropped: it shrank the faults |
| MotionBERT, frozen (pretrained transformer) | Transfer | 0.733 | Ablation |
| MotionBERT, fine-tuned | Transfer | 0.713 | Dropped: fine-tuning didn't help |
| MotionBERT block 1 | Transfer | 0.768 | Ablation |
| **A: upper body only** (PCA + Mahalanobis) | Classical, focused | **0.851** | Kept (classical option) |
| **V1 upper: MotionBERT block 1, legs masked** | Transfer, focused | **0.793** | **Default** |
| V1 upper + A (fusion) | Both | 0.832 | Kept ("deep" option) |
| V3-early / V3-aug (fine-tuned on our footage) | Transfer | 0.737 / 0.750 | Dropped |

The lesson: **focusing on the right body parts beat making the model deeper.**

### 3.2 Final tests (models frozen on 10 November, each test run once)

| Test | Result |
|---|---|
| Locked real-video test: 3 new shooters, 299 shots, arm faults | V1 upper **0.801** vs upper-body-only 0.744 (+0.057, 95% CI +0.034 to +0.078). Full-body B2 reached 0.820 here but wasn't eligible under the rule fixed beforehand |
| Two-phone session (6 Nov), camera changed between phones | V1 upper 0.625 / 0.594 vs B2 0.557 / 0.533. B2's 0–100 score dropped **18 points** when only the camera changed |
| Can pose predict made / missed? (270 shots, 4 players) | AUC **0.519** (95% CI 0.438–0.593): **no**, chance level |

That is why V1 upper is the default: it held up when the camera changed, and the score is presented as consistency, never as a make probability.

### 3.3 Pose estimator (finding the joints)

| Model | What we did | Result |
|---|---|---|
| Accurate: yolo11m-pose, 1280 px | Stock, frozen (used by all scoring tests) | Baseline |
| **Lite: yolo11n-pose** | **Knowledge distillation**: a yolo11x-pose teacher (1920 px) labelled our footage plus TrackID3x3 frames, then the small student was trained | PCK@0.1 on TrackID3x3 **0.16 → 0.61** (outdoor alone 0.12 → 0.34) |
| M2 / L2 / M3 | Fine-tunes with COCO "replay" to avoid forgetting | M3 is used for skeleton display only: its scores shifted (agreement 0.79 < 0.9) |

**Optimised exports** (standalone pose app). Measured on an RTX 5070 Ti / Intel desktop CPU, 1080p frames:

| Backend | Lite pose model | Accurate pose model |
|---|---|---|
| TensorRT FP16 (GPU) | 270–370 FPS | 108–116 FPS |
| OpenVINO INT8 (CPU only) | 35–93 FPS | No INT8 export (2–3 FPS on CPU) |

Scoring one shot takes 11–37 ms.

---

## 4. Court mapping

| Approach | Data | Result | Decision |
|---|---|---|---|
| Segmentation CNN (paint region) | CVAT masks | Validation paint IoU 0.51; **no paint found** on an outdoor court | Dropped |
| Keypoint CNN | Outdoor court frames | ~1,600 px error on 4K frames after fine-tuning | Dropped |
| U-Net heatmap model (276,584 params) | 54 / 5 / 4 reviewed images | Test error **22.1%** of image diagonal; guessing the average position scores 18.5% | Dropped |
| U-Net + augmentation | same | Worse in all 3 seeds | Dropped |
| ResNet18 transfer | 66 / 5 / 4 images | Val PCK@5%: **16.7%** (U-Net 6.7%). Better, still unreliable | Dropped |
| **Manual 4-corner calibration + homography** (shipped) | User clicks the 4 painted-key corners | **39 of 44** shots located on the practice recording (10 with manual review); 5 withheld rather than guessed | **Deployed** |

The cause of failure was too few distinct courts to learn from. Coordinates are relative to the painted key (unitless): no metres and no 2-/3-point labels.

---

## Models in the final system

| Part | Deployed model | Selectable alternatives |
|---|---|---|
| Detector | YOLO11n `best_custom_v2.pt` | — |
| Made / missed | **Combined GRU** (3 seeds) | Trajectory 1D CNN (recommended for the miniature hoop with room mode) |
| Pose estimator | yolo11m-pose (Accurate) | Distilled yolo11n-pose (Lite), M3 (display only) |
| Form scorer | **V1 upper** (MotionBERT block 1, legs masked) | V1 upper + A (fusion), A (classical upper body) |
| Court | Manual paint calibration + homography | — |

For how these connect, see [SYSTEM_OVERVIEW.md](SYSTEM_OVERVIEW.md). For the live-demo latency and limits, see [LIVE_DEMO_LIMITATIONS.md](LIVE_DEMO_LIMITATIONS.md).
