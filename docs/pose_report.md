# Pose and form consistency: report

Task numbers refer to sections of [the pose plan and pre-registration log](pose_plan.md).

**Owner:** Chun Jin Xiang (pose/form). **Plan and pre-registrations:** [pose_plan.md](pose_plan.md).
**Notebooks:**
- [pose_01 Data and EDA](../notebooks/pose_01_data_and_eda.ipynb);
- [pose_02 Modelling](../notebooks/pose_02_modelling.ipynb);
- [pose_03 Evaluation](../notebooks/pose_03_evaluation.ipynb).

Every number below is read from a committed result file, named under each table. Images are committed figures: SPL motion capture,
old own footage and the 6 Nov session, with heads blurred. No frame from the online test videos is shown.

**Contents**
1. Goal and what the user gets
2. Data and EDA
3. Method
4. Model development
5. Evaluation
6. Deployment
7. Limitations, lessons and future work
8. Reproducibility

---

## 1. Goal and what the user gets

**The setup:** a player records **10 reference shots**. Every later shot gets:
- a **0-100 consistency score**: how close the shot is to the player's own references (80 is a typical clean shot, 40 a typical
  medium fault);
- **four phase scores**: load, set, release and follow-through;
- **one feedback sentence** naming the joint and phase that differed most, such as *"Release: shooting elbow further out than your
  usual shots"*;
- **who is shooting**, as a suggestion. This uses the nearest enrolled profile, and says "unknown player" above a threshold.

**What the score is not:**
- It measures **consistency with the player's own shots**, not correct technique. A player who repeats a flawed shot scores high.
- It is **not a make probability.** Section 5.3 shows that pose up to release doesn't predict made or missed.
- Rehabilitation data (UI-PRMD) was used only to test whether the method transfers, with no medical claim. The result was
  inconclusive.

![The live app replaying old own footage](figures/gifs/live_app_replay.gif)

*The pose app replaying old own footage (an adaptation clip, not test footage): skeleton, release and the score card of the first shot
after enrolment. Heads blurred.*

---

## 2. Data and EDA

### 2.1 Datasets

| Data | What it is | Size | Used for |
|---|---|---|---|
| **SPL Open Data** (pinned commit `a3f9cff`) | 3D motion capture of free throws | 583 trials, 5 players (P0001 213, P0002-P0005 93, 90, 89, 98); 389 made, 194 missed | Training and development, leave one player out; projected to 2D through random virtual cameras |
| **Old own footage, 2 recordings** (`IMG_3111`, `IMG_3110`, 26 Oct) | Practice video, 4K at 30 fps; red shoots right-handed, navy left-handed | 153 labelled own shots, 139 usable sequences; 120 more shots mined by the pose-only detector | Real 2D domain: adaptation and development tests. Two reserved clips are never used |
| **6 Nov session** | Normal shots filmed by 2 phones at once (A and B), 4 shooters p1-p4 | Labelled 104, 50, 54 and 48 shots | Locked camera-angle and cross-day tests; outcome-from-pose test |
| **Online test videos** (`olsino`, `babic`, `hamforfree`) | Public free-throw videos of 3 new adult shooters | 300 labelled real shots, 299 usable, 269 scored after enrolment | The locked final test, run once after the freeze |
| **TrackID3x3** | Basketball frames with human keypoint labels | Test: indoor 1,124, outdoor 3,600, drone 500 images | Distillation training frames; pose-model test |
| **COCO** keypoints | General person keypoints | val2017 for testing; train2017 as replay | "Forgetting" check and replay for the pose fine-tunes |
| **UI-PRMD** | Rehab exercises, Kinect and Vicon | 10 subjects, 10 movements, 10 correct + 10 incorrect each | Transfer test (inconclusive) |

Sources: `data/pose/spl_manifest_v2.json`, pose_01 section 1, `data/pose/shot_index.csv`, `data/pose/unlabelled_index.csv`,
`data/pose/session_20261106_manifest.csv`, `data/pose/final_tests.json` (`online/shots`, `angle/counts`),
`data/pose/distill_results.json`, `data/pose/uiprmd_manifest.json`.

### 2.2 Labelling tools

**Tools:**
- `tools/label_release.py`: release frames by hand. On 20 own shots, the detected release was within 1 frame for 85% and within 2
  frames for 100% (`data/pose/release_check.csv`).
- `tools/review_shots.py`: reviews mined shots. 38 of 40 mined shots on new footage were real (`data/pose/unlabelled_review.csv`).
- `tools/label_session.py`: the 6 Nov session review (`data/pose/session_20261106_review.csv`).
- Player identity on own footage was confirmed by hand (`data/pose/player_labels.csv`).

### 2.3 Splits and locked tests

- **SPL:** leave one player out, 5 folds; train, validation and test players are always disjoint (`data/pose/splits_lopo.json`).
- **Old own footage:**
  - an adaptation split (`data/pose/splits_own.json`);
  - the two reserved clips (`IMG_3111` 1020-1200 s, `IMG_3110` 375-555 s), which are never used.
- **Locked tests, pre-registered before any score** ([pose_plan.md](pose_plan.md)):
  - the online videos;
  - the 6 Nov camera-angle test;
  - the outcome-from-pose test;
  - UI-PRMD;
  - M3 and the M3 chain.
- **The freeze:** 9 scorers were fitted, hashed and frozen on 10 Nov before any final-test score (`data/pose/frozen_models.json`).

### 2.4 EDA highlights (pose_01; the figures are pose_01's saved plots, in `figures/eda/`)

- **SPL:** two sessions at 30 and 60 fps, 240 frames each, so windows are aligned on timestamps, not frame counts.
- **The release rule:** ball-free. It is the first frame where the shooting wrist is above its shoulder and the elbow is within 15
  degrees of full extension (`courtvision/pose/release.py`). The 15 degree tolerance was chosen against the ball-based release on all
  SPL trials (pose_01 section 3.2), and 20 own shots were checked by hand (section 2.2).
- **Synthetic faults:** injected in 3D before projection (elbow flare, guide-hand push, short follow-through, reduced knee bend and
  timing shift). Across 11,660 checks, no bone length changed by more than 1.36%, inside the 2% the plan allows. So a model can't
  detect a fault from a stretched bone.

![Trajectories aligned at release](figures/eda/trajectories_at_release.png)

*SPL wrist height, elbow angle and knee angle aligned at the release, per player (mean ± SD): players differ, so each is compared with
their own references.*

![Phase timing](figures/eda/phase_timing.png)

*Lowest knee angle to release, per SPL player: every load phase starts well inside the 1.0 s window.*

![Projected SPL against own 2D](figures/eda/domain_gap.png)

*Domain gap: a projected SPL shot next to old own shots, normalised the same way (skeletons only).*

![Fault check](figures/eda/fault_check.png)

*Each synthetic fault's measured change against the requested size, over all SPL sequences: the faults do what they say.*

![SPL virtual cameras](figures/gifs/virtual_cameras.gif) ![Elbow flare fault](figures/gifs/elbow_flare.gif)

*Left: one SPL shot through four virtual cameras (yaw -60° to 60°). Right: the same shot with a 20 degree elbow flare injected in 3D.*

---

## 3. Method

### 3.1 Pipeline

```
video frame ─► YOLO11m-pose (stock "Accurate", 1280 px) ─► shooter track ─► release (ball-free rule)
          ─► 48-frame window, -1.0 s to +0.3 s around release
          ─► 2D normalisation: y up, centre on mid-hip at release, divide by median torso length, mirror left-handers
          ─► MotionBERT-Lite block 1 (frozen, pretrained), legs masked, upper-body tokens ─► PCA (240 components)
          ─► Mahalanobis distance d to the player's 10 reference windows
          ─► r = d / typical,  typical = median leave-one-out distance among the 10 references
          ─► score = 100 / (1 + exp(s · (ln r − m)))
```

**The mapping** is a logistic in log r, fitted on SPL under leave one player out. It is anchored so that a typical clean shot of an
unseen player scores **80** and a typical medium synthetic fault scores **40**. For the default scorer V1 upper:
- the typical clean r is 0.992 and the typical medium-fault r 1.795;
- so s = 3.022 and m = 0.451.

Source: `data/pose/score_calibration_v1-upper.json`; `courtvision/pose/live.py` (`anchored_mapping`, `calibrated`).

### 3.2 Phase scores and the feedback sentence

**Phase scores:** a per-joint, per-frame deviation map (kNN on raw normalised coordinates, B5-kNN) is averaged per phase. Each phase
is divided by its typical value among the references and goes through its own anchored logistic.

**The feedback joint:** the most unusual joint and phase cell (a z-score against the references' own spread, focused on the upper
body). It becomes one plain sentence with a direction ("higher", "further out", "lower"...). Identity uses B2's relative distance and
an equal-error-rate threshold (`data/pose/identity_threshold.json`).

![The app's card on one SPL shot](figures/deviation_heatmap.png)

*The card on one SPL shot with a 20 degree elbow flare (frozen V1 upper, 10 references): deviation by joint and phase, with the flagged
joint circled. The frozen fit saw all 5 SPL players, so this shows how the card works, not a test.*

### 3.3 The three scorers kept

| Scorer | What it is | App flag |
|---|---|---|
| **V1 upper** (default) | Frozen MotionBERT block 1, legs masked, upper tokens, 240 components | `--scorer v1-upper` |
| **A**, classical upper body | PCA + Mahalanobis on nose, shoulders, elbows and wrists, centred on the shoulders, 240 components | `--scorer upper` |
| **V1 upper + A** (Deep option) | z-scores of V1 upper and A against the enrolment, equal weights | `--scorer deep` |

Source: `data/pose/frozen_models.json`. B2 (whole body, 160 components) stays for identity and the earlier score (`--scorer b2`).

---

## 4. Model development

### 4.1 Timeline

| When | Stage | Result | Decision |
|---|---|---|---|
| 1 Nov | **B2 baseline** (PCA + Mahalanobis, whole body) | SPL random cameras 0.765 | The bar to beat |
| 1-3 Nov | **Own deep models:** v1 CNN (contrastive), masked CNN, v2 transformer | 0.573, 0.565, 0.586 | Dropped: v1 ignored the arms (elbow-flare sensitivity 0.027 against B2's 0.705) |
| 2-3 Nov | **Comparator** (trained on 4 fault types) and **3D lifter** | Held-out fault types: 0.533 and 0.657 against B2's 0.744 | Dropped: didn't generalise; lifting shrank the faults |
| 4-5 Nov | **MotionBERT** (pretrained), frozen and fine-tuned, then **block 1** | 0.733, 0.713 (best of 3), 0.768 | Ablations: below the rule on SPL or the own-footage gate |
| 6 Nov | **A**, upper body | 0.851 on SPL; own footage 0.612 against B2's 0.537 (+0.075, CI +0.049 to +0.099) | Became the default |
| 6 Nov | **V1 upper** (block 1, legs masked) | 0.793 on SPL; own footage 0.583 | Candidate for the final tests |
| 7 Nov | **V3** fine-tunes on own footage, **A-real** refit | V3-early 0.737 on SPL; V3-aug +0.001 over V3-early | Candidates for the online test |
| 10 Nov | **Freeze** | 9 scorers hashed | No change after this |
| 10-11 Nov | **Final tests**, each run once | Online: V1 upper 0.801 against A's 0.744 (+0.057, CI +0.034 to +0.078) | **V1 upper becomes the default**; V1 upper + A the Deep option |
| 7-17 Nov | **Pose models:** distilled Lite, L2, M2, M3 | Lite PCK 0.162 to 0.605; L2 and M2 fail the COCO rule; M3 passes | Lite adopted; M3 for display only |

Sources: `data/pose/results_summary.csv`, `results_lofo.csv`, `upper_body.json`, `deep_last.json`, `deep_adapted.json`,
`final_tests.json`, `distill_results.json`, `generality_results.json`; pose_02 "Development timeline".

**The lesson:** focusing the score on the right body parts did more than making the model deeper.

### 4.2 Development progress in numbers

Five charts, drawn by `tools/make_progress_figures.py` from saved results only. Every plotted value and its source are in
`figures/progress/progress.json`. Each axis is one test, and grey bars are dropped or failed attempts.

![a. Scorers on SPL](figures/progress/a_spl_scorers.png)

**a. Scorers on SPL** (random camera per shot, 583 shots, 5 players, 10 references). Our own deep models stayed at 0.565-0.586. The
pretrained MotionBERT, its block 1 and then the upper-body focus gave the gains. The held-out-fault-type test is a separate panel.

![b. Real footage and the locked online test](figures/progress/b_real_footage.png)

**b. Real footage.** On old own shots (development), A was best (0.612) and the MotionBERT variants scored 0.52-0.58. The locked
online test chose V1 upper.

![c. Pose models](figures/progress/c_pose_models.png)

**c. Pose models.** Distillation took the Lite model from 0.162 to 0.605 PCK on TrackID3x3. The Accurate fine-tunes reached 0.94
outdoor, and only M3 kept COCO above the 0.354 rule.

![d. Deployment speed](figures/progress/d_deploy_speed.png)

**d. Deployment.** TensorRT gives 2 to 3.7 times PyTorch's GPU speed. On CPU, only OpenVINO INT8 beats PyTorch for the Lite model.

![e. Live dashboard selection](figures/progress/e_live_selection.png)

**e. Live dashboard.** The new selection code keeps the shooter selected on 86% of frames instead of 37%, with 5 reselections instead
of 31 and no wrong switch.

![Development story](figures/development_story.png)

*Every scorer in the order built, with its SPL and own-footage AUC (`figures/figures.json`). The own-footage values come from each
section's own run of the adaptation shots.*

![SPL fault AUC as the camera turns](figures/view_shift.png) ![Block 1 features, t-SNE](figures/block1_tsne.png)

*Left: SPL fault AUC as the camera turns away from the enrolment view; A holds up best and B2 drops most. Right: frozen block 1
features of SPL shots by player (t-SNE), clean and with a 20 degree elbow flare.*

![Legs masked](figures/gifs/legs_masked.gif)

*What V1 upper sees: the legs masked out of an old own shot's skeleton.*

### 4.3 How we trained (course techniques, Lecture 5 and others)

| Technique | Our networks (v1, masked CNN, v2, comparator, lifter, MotionBERT fine-tunes, V3) | YOLO pose fine-tunes (Lite, L2, M2, M3) |
|---|---|---|
| Optimiser | AdamW, weight decay 0.05; learning rate 1e-3 (CNNs), 3e-4 (v2, lifter), 1e-5 backbone and 1e-4 heads (MotionBERT, V3) | Ultralytics `auto`: MuSGD, lr 0.01 (M3: 0.005) |
| Learning-rate schedule | Linear warm-up, then cosine decay to 0 | 3 warm-up epochs, then linear decay to 1% |
| Early stopping | Patience 20 (12 for the comparator, 15 for the lifter); best epoch restored | Patience 20 (task 12), 15 (L2, M2, M3); `best.pt` kept |
| Regularisation | Dropout 0.1 in the transformer and residual blocks; gradient norm at most 1.0 | Weight decay 0.0005; gradient clipping at 10 |
| Data augmentation | Random virtual cameras (yaw -70° to 70°, pitch -5° to 25°, 4-15 m), keypoint noise σ 0.01, joint dropout 0.05; V3-aug adds rotation, scale, time shift and mirroring | Mosaic, flip 0.5, scale 0.5, translate 0.1, HSV |
| Mixed precision | bf16 autocast on CUDA (v2 onwards) | fp16 AMP |
| Transfer learning | MotionBERT-Lite pretrained checkpoint, frozen or fine-tuned | COCO-pretrained YOLO11; distillation from a yolo11x-pose teacher at 1920 px; COCO replay against forgetting |
| Monitoring | Train and validation loss every epoch (`data/pose/logs/runs/`) | Ultralytics `results.csv` |

Source: pose_02 "How we trained (course techniques)", `data/pose/logs/run_configs.json`.

---

## 5. Evaluation

### 5.1 Locked online test (run once after the 10 Nov freeze)

3 new shooters; the first 10 usable shots enrol and **269 later shots** are scored, clean and with 2D arm faults. These are elbow
flare at 15 and 20 degrees, and short follow-through at 0.6 and 0.8.

**The rule:** beat A on arm-fault AUC with the CI of the difference above 0, and keep the median clean score within 5 points of A's.

| Scorer | Arm-fault AUC | Difference from A (95% CI) | Median clean score | Passes |
|---|---|---|---|---|
| A (classical reference) | 0.744 | | 79.4 | |
| **V1 upper** | **0.801** | +0.057 (+0.034 to +0.078) | 76.2 | **Yes: new default** |
| V1 upper + A | 0.790 | +0.046 (+0.031 to +0.063) | 78.0 | Yes: the Deep option |
| A-real | 0.792 | +0.048 (+0.007 to +0.084) | 80.7 | Yes, lower AUC: not chosen |
| V3-aug | 0.763 | +0.019 (-0.021 to +0.052) | 77.6 | No |
| V3-early | 0.742 | -0.002 (-0.034 to +0.028) | 79.8 | No |
| B2 (whole body, not a candidate) | 0.820 | | 76.7 | Not in the rule |

Source: `data/pose/final_tests.json` (`online`).

**Notes:**
- **An invalid first run.** The first run used the wrong shooting hand for two shooters. It is kept, labelled invalid, and was
  re-run once with the same frozen models.
- **B2 has the highest AUC here.** But B2 wasn't a candidate under the pre-registered rule.

![Per-shooter final test summaries](figures/test_summaries.png)

### 5.2 Camera-angle test (6 Nov, two phones) and cross-day test

Each shooter enrols on phone A; the later shots are scored on phone A and phone B (a real change of view).

| Scorer | Arm AUC, phone A | Arm AUC, phone B | Clean drop in r, A to B |
|---|---|---|---|
| B2 | 0.557 | 0.533 | 0.285 |
| A | 0.610 | 0.595 | 0.106 |
| V1 upper | 0.625 | 0.594 | 0.246 |
| V1 upper + A | 0.628 | 0.599 | (no r for the fusion) |

Source: `data/pose/final_tests.json` (`angle`).

**What it shows:**
- **B2's 0-100 score fell by 18.4 points on average** when only the camera changed (41 points for p4).
- **A's r drifted least between phones** (0.106 against B2's 0.285, CI of the difference -0.309 to -0.021). V1 upper's drift (0.246)
  wasn't clearly different from B2's.
- **The upper-body scorers kept their fault AUCs on phone B.** V1 upper + A passed the Deep-option rule.
- **Cross-day (report only):** with an enrolment from 11 days earlier, r rises for every scorer (p1 on phone A: A +0.24, V1 upper
  +0.47, B2 +1.39). Most fault-AUC differences stay within 0.03.

![One shot from the two phones](figures/gifs/session_two_phones.gif)

### 5.3 Outcome from pose

**Question:** does pose up to the release predict made or missed?

- **Data:** 270 shots of 4 people, 64 made, left one person out at a time.
- **Main model:** a logistic model (kinematics, consistency and block 1 tokens, frames after release masked) reaches an **AUC of
  0.519, 95% CI 0.438 to 0.593**.
- **Answer: no.** No feature set's CI lower bound is above 0.5, so the score is never presented as a make probability.

Source: `data/pose/outcome_results.json`.

### 5.4 UI-PRMD: inconclusive (confound)

**Run 1:** the pre-registered rule passed. But a post-hoc control using **static body proportions alone** (no motion) separated correct
from incorrect repetitions with an AUC near 0.97. So the recordings differ in skeleton fit, not only in movement.

**Re-test with a confound gate:**
- **Controls:** Vicon 0.965 and canonical Kinect 0.911.
- **Result:** the gate failed, so no scorer was run.
- **Verdict:** inconclusive due to a recording confound, with no rehab claim.

Sources: `data/pose/uiprmd_results.json`, `uiprmd_retest_results.json`.

### 5.5 Pose models: M3 and the M3 chain test

| | Stock Accurate | M2 | M3 | Rule |
|---|---|---|---|---|
| COCO val2017 pose AP (1280 px) | 0.384 | 0.348 | 0.381 | at least 0.354 |
| TrackID3x3 outdoor PCK@0.1 | 0.792 | 0.936 | 0.940 | CI of the difference above 0 |
| Score agreement with stock (Spearman, V1 upper) | | | 0.793 | at least 0.9 to feed the scorers |

Sources: `data/pose/generality_results.json`, `data/pose/m3_agreement.json`.

**Result:** M3 passes the primary rule but not score agreement, so it is used for **display only**.

**The M3 chain test** (old own footage, development):
- **Arm-fault AUC:** V1 upper scores 0.570 on M3's poses and 0.583 on stock's, a difference of -0.012 (CI -0.034 to +0.008).
- **Conclusion:** no evidence that M3 helps, so scoring stays on stock Accurate poses (`data/pose/m3_chain.json`).

### 5.6 Development data: score distributions and failure cases

![Clean against faulted scores](figures/dev_score_histograms.png)

**Distributions:** on 66 later old own shots, clean and faulted scores overlap heavily (V1 upper median 72.6 clean against 68.7
faulted; `figures/figures.json`).

![Failure gallery](figures/failure_gallery.png)

**Failure cases:** the lowest clean shots each have a flagged upper-body joint. A 20 degree flare can score 91-93, when it moves the
elbow by only about 1.3 times the player's own spread.

### 5.7 Live dashboard: shooter selection, and the rejected one-person fallback

**Shooter selection** (`docs/data/live_select_v1/results_b.json`): on 180 s replays of old own footage through the dashboard with the
real models, the shooter stays selected on more frames.

| Clip | Frames sent | Selected (base → new) | Reselections (base → new) | Wrong switches |
|---|---|---|---|---|
| Session 02, one player | 30 fps | 37% → 86% | 31 → 5 | 0 |
| Session 02, one player | 10 fps | 45% → 86% | 26 → 4 | 0 |
| Session 01, two players | 30 fps | 24% → 72% | 12 → 5 | 0 |
| Session 01, two players | 10 fps | 39% → 72% | 10 → 5 | 0 |

**One-person pose-only fallback** (`docs/data/one_person_fallback_v1`): rejected.
- **Pre-registration:** it was pre-registered before any run.
- **Result:** on simulated one-person footage it scored 5/11 and 4/8 of the kept player's shots (2/3 needed), with 1 and 2 wrong
  attributions (0 needed).
- **Status:** it stays an optional switch, off by default.

---

## 6. Deployment

### 6.1 Exports and speed

These numbers are for the pose model only, on 300 frames of a 1080p practice clip, measured on the RTX 5070 Ti PC.

| Model | PyTorch (GPU) | TensorRT FP16 | PyTorch (CPU only) | OpenVINO INT8 (CPU only) |
|---|---|---|---|---|
| Lite, 640 px | 101.3 | 370.0 | 49.4 | 78.5 |
| Lite, 960 px | 92.0 | 282.8 | 27.3 | 48.4 |
| Accurate, 1280 px | 58.6 | 116.3 | 2.9 | no INT8 export |

Source: `data/pose/deploy_results.json` (`speed`, frames per second).

In an earlier run on the GPU machine with the export forced onto its CPU, OpenVINO INT8 reached up to 93.5 FPS (Lite, 640 px;
`data/pose/deploy_results.json`, `speed/cuda`).

**Exports:**
- **Keypoints:** they match PyTorch to within 0.011 box heights.
- **Scoring time:** 11-37 ms per shot.
- **ONNX for the MotionBERT scorer:**
  - **V1 upper:** rejected, because its score moved 1.17 points against the 0.5 allowed.
  - **V1 upper + A:** accepted (0.29).

The app's default backend stays PyTorch.

![Speed against accuracy](figures/speed_vs_accuracy.png)

### 6.2 Demo pose check

**Purpose:** `tools/demo_pose_check.py` runs the same check on every demo machine: the NVIDIA laptop, a Mac (MPS) or a CPU-only
machine. It takes `--device cuda`, `mps` or `cpu`.

**PASS rules:**
- pose speed of at least 20 FPS at each size;
- V1 upper scoring of at most 50 ms per shot;
- every score within 1 point of the project PC's CUDA reference on 20 committed shot windows (`data/pose/demo_parity_reference.json`).

**Note:** MotionBERT runs in bf16 only on CUDA, so a Mac or CPU can differ by about 1 point for that reason alone. Setup:
`tools/setup_demo_machine.md`.

### 6.3 Dashboard integration

**Two modes:**
- **Live mode:** select the shooter, enrol 10 reference shots, then score later shots.
- **Upload mode:** analyse a video file with a saved profile.

**Scorer choice:** the user picks the form scorer before Start: V1 upper (default), V1 upper + A or A.
- **One profile for all three:** the pose model and the reference windows are the same, so one profile works with every scorer.
- **Mappings differ:** each scorer has its own frozen mapping, so scores from different scorers aren't comparable.
- **Tests:** `tests/test_live_scorer_choice.py`.

**Unchanged:** shooting detections and made/missed outputs, checked byte-identical.

### 6.4 Cloud notes

**Hosted dashboard:** the full dashboard also runs in Docker on the public Hugging Face Space
([cretis-courtvision-practice.hf.space](https://cretis-courtvision-practice.hf.space/); README
"[Run on the cloud](../README.md#run-on-the-cloud)").
- **Agreement with the laptop:** on the 66-second red-player clip it scored the same four shots as the RTX 4050 laptop.
- **Largest score difference:** 0.33 points, with identical feedback.

Source: README "[Red-player pose demo](../README.md#red-player-pose-demo-66-seconds)".

**CPU-only and cloud installs:** these use the CPU build of PyTorch from the same lock file.
- **Lite model:** real-time on a CPU with OpenVINO INT8.
- **Accurate model:** needs a GPU, at 2-3 FPS on CPU.
- **Default scorer:** V1 upper runs MotionBERT, so it is faster on a GPU, but it scores in about 26 ms per shot on CPU.
- **Fallback:** A (`--scorer upper`) needs no GPU at all.

Source: `tools/setup_demo_machine.md`, `data/pose/deploy_results.json` (`scoring`).

---

## 7. Limitations, lessons and future work

**Limitations:**
- **Synthetic faults:** every fault AUC uses synthetic 2D faults injected into real shots, not human-rated form errors.
- **Small tests:**
  - 3 online shooters, each filmed from one camera and one spot;
  - 4 session shooters;
  - old own footage from 2 players.
- **Real footage is hard:** clean and faulted scores overlap heavily on multi-spot own footage (development AUCs 0.52-0.61).
- **Live is untested in the room:** the live dashboard loses most shots on the ball-to-hand evidence, not on pose. The room setup
  (iPhone camera, miniature hoop, Mac) is untested.
- **Licences:** the MotionBERT weights (AMASS, Human3.6M) need a licence check before any commercial use.

**Lessons:**
- **Focus beat depth.** Upper-body scorers beat every deeper model we trained ourselves.
- **SPL alone misleads.** The best SPL scorer (A, 0.851) wasn't the best on the locked online test (V1 upper, 0.801).
- **Rules fixed in advance helped.** Pre-registration and one-shot tests kept the decisions honest. The invalid first online run was
  reported and re-run, not hidden.

**Future work:**
- real recorded form faults with coach labels;
- a test of the live room setup;
- enrolment across several spots and days;
- an independent pose-only release check in the dashboard.

---

## 8. Reproducibility

**Records:**
- **Pre-registration:** every final test, its rule and its data are written in [pose_plan.md](pose_plan.md) before any score.
- **Freeze:** on 10 Nov, `data/pose/frozen_models.json` records each scorer's fit hash, its fingerprint on SPL and its mapping's hash,
  plus the pose model's hash.
- **Loading checks:** `courtvision.pose.frozen.load()` refuses any fit or mapping that differs from these.
- **Environment:** `requirements/requirements-pose.lock.txt`, Python 3.13 (`.venv-pose`). Frozen scoring is pinned to the freeze's thread count.

**How to run:**

```
python -m courtvision.pose.frozen check          # loads every frozen scorer and checks hashes and fingerprints
python tools/make_progress_figures.py            # redraws the charts in docs/figures/progress/ from saved results
python -m unittest discover -s tests             # the test suite
```

The notebooks run in **review mode** by default (`RUN_TRAINING = False` and similar flags). They read the committed results in
`data/pose/` and `data/pose/logs/`, and they don't retrain or re-run any locked test.
