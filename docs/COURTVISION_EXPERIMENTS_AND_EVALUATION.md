# CourtVision Experiments and Evaluation

This summary reports experiments that actually occurred. It separates data preparation, model comparisons, software validation and final-backend demonstrations. It does not combine different datasets, checkpoints or protocols into one accuracy trend.

The [research storyline](COURTVISION_RESEARCH_STORYLINE.md) explains chronology and adoption; the [notebook guide](../notebooks/README.md) gives the 01-13 reading sequence. Original configurations, run reports and detailed records linked below remain available. Historical reproduction commands are for deliberate experiments with their original permissions and fresh output directories, not prerequisites for using the backend.

## How results are measured

- **Shot outcome counts/accuracy** depend on the exact labeled attempts, unknown/undetected accounting, detector and scoring configuration. Development footage used for tuning is not an untouched test set.
- **NME** in the isolated landmark runs is mean native-pixel Euclidean error divided by the original image diagonal. **PCK@5%** is the fraction of supervised visible points within 5% of that diagonal. Neither is homography or player-location accuracy.
- **Segmentation IoU**, predicted mask coverage and corner localization measure different things.
- Accepted mappings, detected boxes, valid registrations, saved tests and smoothness statistics are operational evidence. They are not ground-truth detection, identity or physical-location accuracy.

## Dataset preparation and leakage controls

| Experiment family | Actual data/split | Important boundary |
|---|---|---|
| Original/adapted custom YOLO | 145 train / 40 validation; adaptation adds 60 practice frames for 205 / 40 | Shared footage/session context limits independent generalization. The 44-image audit is separate from the adaptation training batch. |
| Initial isolated court-keypoint release | 54 train / 5 validation / 4 test images; 26 local and 37 external images | 61 coordinate-bearing images; two test images are visibility-only. Only eight coordinate targets across two images determine test localization. |
| Expanded transfer-learning release | 66 train / 5 validation / 4 test, 75 images | Twelve additions from the same physical court extend training, not independent-court diversity. Existing validation/test membership stays fixed. |
| Separate video-classifier track | 6,110 train / 2,144 validation / 2,025 reserved test clips | 10,279 retained from 10,311 downloaded records after 26 redundant copies and six conflicting-label files were excluded; connected games/duplicates remain grouped. |

The 1,155-image external keypoint archive had 30 of 33 inferred recordings crossing its original partitions. Its old splits were not inherited. The reviewed 37-image subset was kept entirely in training because venue identity was uncertain. The remaining 1,118 records had explicit dispositions; they were not automatically accepted. Native stored pixels and source hashes were retained, including upstream 640x640 stretching that cannot be undone by later letterboxing.

The prepared keypoint mapping uses named external IDs, not array positions: left A/B/C/D = `04/12/14/05`; reviewed right = `38/30/28/37`. Earlier right-order proposals are historical, not an alternative current mapping. Visible, hidden and uncertain targets use separate coordinate/visibility masks; missing coordinates must not become observed `(0,0)` labels. Pixel supervision does not certify nominal metric court dimensions.

The initial training set has 214 positive visibility targets and only two genuine negatives; validation has no negatives. Expansion raises training negatives to three, still with no negative validation examples and no D-negative training example. Cropped positives and COCO unannotated points must not be fabricated as negative labels.

Reproduction sources: [annotation and sampling](court_landmark_annotation.md), [release preparation/consumer contract](court_landmark_training_preparation.md), [first release report](../data/court_landmark_training/first_experiment_20261102/REPORT.md), and [expanded-batch validation](../outputs/court_landmarks_validation/new_recordings_20261108/REPORT.md). The earlier 17/2/2 filtered audit and subsequent 54/5/4 release are separate review stages, not contradictory counts. All original reports remain in place.

## Detection and geometric shot scoring

[Steps 02-05](../notebooks/README.md) preserve the original runs. These comparisons have different scopes and must remain separate:

| Comparison | Saved result | Interpretation |
|---|---|---|
| Confidence sweep, 44-attempt development footage | 26/44 correct at 0.10 versus 19/44 at 0.50 | Raising detector confidence did not improve complete outcomes in this comparison. |
| Existing versus adapted detector, retries disabled | 23/44 versus 28/44 | Practice improvement under this controlled setting |
| Same adaptation on earlier development recordings | 36/37 versus 33/37 | Regression on the other development material |
| Cached geometric candidate replay | 26/44 (59.09%) | Tuned development replay; not independent accuracy |
| Later frozen same-session evaluation | 12/23 (52.17%) | Different candidate context; unknown and undetected attempts remain in accounting |
| Adapted detector with hoop-crop recovery | Practice 31/44 (70.45%); original recordings 34/37 (91.89%) | Compared with 29/44 and 33/37 for its original retry mode, using the same practice-specific filters |

The adapted YOLO history records 28 training epochs and the selected checkpoint matching epoch 18. Its detector validation metric is not a shooting-accuracy metric. The [hoop-crop recovery guide](hoop_recovery.md) retains exact configuration, crop geometry, cache compatibility and fingerprinted replay instructions. Its practice result still contains five wrong, five unknown and three undetected attempts; missed-shot recall is 17/28 (60.71%). Enabling recovery alone does not configure camera-specific filters.

The learned trajectory branch in [step 04](../notebooks/archive/scoring/04_Shot_Tracking_and_Scoring_Experiments.ipynb), saved cell 88, reports mean development accuracy **62.34% CNN1D versus 53.25% MLP** on 77 eligible trajectories; later pilots contain 96 and 109 usable samples. Eligibility excludes some attempts, and detector reuse/source grouping limits interpretation. These classifiers did not replace the deployed outcome pipeline.

## Court segmentation and early keypoint alternatives

| Notebook experiment | Saved observation | Why it did not establish automatic calibration |
|---|---|---|
| [08 - Segmentation CNN](../notebooks/analytics/08_Court_Segmentation_CNN_Experiments.ipynb), cells 14-21 | Validation paint IoU 0.5058 at threshold 0.2 versus 0.2873 at 0.5; zero predicted outdoor paint coverage in stretch and letterbox trials | Tuned region IoU did not establish outdoor transfer; extracted contours were missing or not four-corner solutions. |
| [09 - Early keypoint CNN](../notebooks/analytics/09_Court_Keypoint_CNN_Experiments.ipynb), cells 20, 51, 53 | Outdoor mean error 2155.83 px, then 1595.44 px after fine-tuning at 3840x2160; letterbox trial 1620.84 px | Errors remained large; the 13-train/3-validation outdoor sample and source-dataset PCK do not certify cross-court initialization. |

These are distinct from the later isolated U-Net/ResNet experiments below. [Step 06](../notebooks/analytics/06_Shooting_Analytics_and_Court_Calibration.ipynb) also records 44 labeled attempts, 16 made and 28 missed (36.36%): descriptive ground truth, not prediction accuracy. Its one-image/one-mask preparation and fitted manual calibration are not a segmentation generalization benchmark.

## Isolated landmark CNN: baseline, diagnosis and augmentation

The first run used a randomly initialized **276,584-parameter U-Net-style CNN**, aspect-preserving 192x192 input, 96x96 heatmaps, Gaussian sigma 1.75, batch size six, learning rate 0.001, weight decay 0.0001 and patience 12, with maximum 60 epochs. Visible points supervise masked spatial cross-entropy; known visibility states supervise the separate head. Exact values are in [the first configuration](../configs/court_landmark_cnn_first.json).

Seed **20261102** stopped at epoch 27 and selected epoch **15** using validation; training/model selection took 23.5 seconds on CPU with four threads.

| Split | Mean native error | Diagonal NME | PCK@5% |
|---|---:|---:|---:|
| Train | 33.73 px | 3.24% | 80.37% |
| Validation | 194.05 px | 21.44% | 10.00% |
| Test | 236.72 px | 22.08% | 12.50% |

The test mean-position baseline has 18.49% diagonal error, better than the CNN on mean error. Test visibility has TP=8, FP=8, TN=0, FN=0: 50% accuracy and zero specificity. Bounds rejection does not erase the raw coordinate errors.

The [failure diagnosis](court_landmark_cnn_diagnosis.md) audited all 242 supervised points. Maximum coordinate round-trip error was 0.000244 px; an independent image-marker check differed by at most 0.007789 input pixels. B/C identity confusion, overfitting and visibility imbalance remained. A four-training-image memorization probe reached 16/16 PCK@5% at step 130 (0.6088 mean input-pixel error); it is not a replacement generalization model. The full report preserves per-source, per-landmark and visibility comparisons and ranked hypotheses.

The fixed augmentation comparison kept the same 54/5/4 release, architecture, losses and selection rules. [Its configuration](../configs/court_landmark_cnn_v2.json) adds isotropic scale 0.9-1.1 and translations up to 5% of native width/height. Images and named points share the transform; cropped positives are masked, not relabeled invisible. No flip, rotation or shear was introduced. Seeds **20261102, 20261103 and 20261104** were paired with V1 controls.

| Comparison | V1 | Augmented V2 |
|---|---:|---:|
| Three-seed mean validation NME | 0.20985 | 0.23108 |
| Three-seed mean validation PCK@5% | 13.33% | 11.67% |
| Original V1 / selected V2 validation NME | 0.21440 | 0.19440 |
| Original V1 / selected V2 validation PCK@5% | 10.00% | 20.00% |
| Original V1 / selected V2 test NME | 0.22076 | 0.31826 |
| Original V1 / selected V2 test PCK@5% | 12.50% | 0.00% |

V2 loses on validation NME in all three matched seeds. Selected V2 is seed 20261103, epoch 1; training continues to epoch 13 under the original rule. Its 16.36% training PCK does not make the smaller train/validation gap a generalization success. Only the validation-selected V2 received test inference. Because the test images had already informed diagnosis, the test comparison is descriptive, not a pristine final benchmark.

Reproduction and exact records: [first CNN](../archives/documentation/research/Court_Landmark_CNN_Records.md#first-cnn), [augmentation comparison](../archives/documentation/research/Court_Landmark_CNN_Records.md#augmentation-comparison), [original first-run report](../outputs/court_landmark_cnn/first_20261102/REPORT.md), [V2 run report](../outputs/court_landmark_cnn/v2_20261103/REPORT.md). The consolidated records preserve commands, artifact paths, per-run distinctions and failed findings.

## ResNet18 transfer and spatial diagnosis

The [transfer guide](court_landmark_transfer_learning.md) describes the independent **66/5/4** experiment. Both models use ImageNet-normalized, letterboxed 192x192 inputs; no classification centre crop is used. The frozen ResNet has 11,176,512 fixed backbone parameters and 41,944 trained decoder/visibility parameters. Its spatial decoder fuses five feature levels; the selected layer4 fine-tune trains 8,435,672 parameters while keeping earlier stages and all BatchNorm running statistics fixed.

[The exact protocol](../configs/court_landmark_resnet18_transfer.json) uses paired seeds **20261108, 20261109, 20261110**, validation NME selection, and no augmentation for either architecture. Frozen training uses learning rate 0.001. Triggered fine-tuning uses decoder 0.0001 and layer4 0.00001, maximum 12 epochs and patience five. No test inference occurred.

| Comparison | Validation PCK@5% | Validation NME |
|---|---:|---:|
| Frozen ResNet18 mean, three seeds | 16.67% | 0.16468 |
| Matched random U-Net mean, three seeds | 6.67% | 0.21153 |
| Best frozen ResNet, seed 20261110 epoch 3 | 25.00% | 0.14603 |
| Selected layer4 fine-tune, epoch 1 | 20.00% | 0.13807 |
| Selected matched U-Net, seed 20261110 epoch 1 | 5.00% | 0.18199 |

Frozen transfer improves NME in all three paired seeds, but this compares different architectures/capacities and does not isolate pretraining as the sole cause. Fine-tuning wins the prespecified NME criterion while losing one threshold-correct point (5/20 to 4/20). No complete reliable four-corner solution is established.

The [spatial diagnosis](../outputs/court_landmark_cnn/resnet18_spatial_diagnosis_20261108/REPORT.md) finds A/C predictions within 10 native pixels on all five validation images in both checkpoints. Existing skip connections and coordinate checks do not explain that collapse as a missing-transform fix. Removing feature paths or changing interpolation was an inference-only sensitivity probe, not a retrained architecture comparison. Proposed decoder changes in that report were not validated runs. Original weights, labels and results remain unchanged.

## Calibration and the earlier integration prototype

The [prototype guide](../notebooks/integration/README.md) uses nominal metric half-court geometry. Its results must not be relabeled as the final backend's unitless evaluation.

| Saved validation | Exact scope/result | Limit |
|---|---|---|
| Q11 full-range scoring | IMG_3111 frames 0-1799: eight events, 1 Made / 2 Missed / 5 Unknown | Five unknown crossings have 7-29 missing-ball frames, beyond the six-frame interpolation bound. Not a full-recording accuracy benchmark. |
| Shooter association | Same predictions: supported mappings improve 3/8 to 6/8; both P2 attempts map | Two events remain null for insufficient departure evidence; all 1,800 alignments were valid, so those are association failures. |
| Source-derived 180-frame clip | One anchor: 20/180 valid alignments, 0/1 mapped event. Additional reviewed anchors: 176/180 and 1/1 | Same source/court, not unseen-camera evaluation; four drift failures remain. |
| New video without references | 3,378 source/identity frames, 3,385 boxes; 3,376 frames with a person detection | Q9/Q10 mapping and Q11 Basic scoring correctly stop. Shot count is not evaluated, not zero. |
| Historical IMG_3110 geometry correction | Independent-mark maximum residual 3.009 m before versus 0.253 m after | Model consistency under approximate venue dimensions, not surveyed player error |

Full selected IMG_3111 metadata has 44,311 frames, but the recorded complete regression is the 1,800-frame prefix. Reference coverage beyond court frame 1850/hoop frame 1799 was missing in those runs. Later stage-specific gating allows player-only work without references; older Q4 preflight stops remain historical.

The [preserved validation collection](../archives/documentation/research/Integration_Validation_Records.md) retains all eight event windows, exact mapped coordinates, hoop rectangles/thresholds, frame gaps, cache checks, source hashes, codecs and test records. No result table was replaced with a new interpretation.

## Final backend demonstrations and remaining limits

| Recorded backend evidence | Result | What it establishes |
|---|---|---|
| Mode A IMG_3110, frames 0-150 | 151 valid registrations; 171 observations, 151 extrapolated mappings and 20 rejected/null; historical raw coordinate difference 0.0 | Baseline regression consistency, not independent localization accuracy |
| Four-player Court A clip, frames 37588-37738 | 617 observations, 615 accepted mappings (499 extrapolated / 116 inside), two rejected; four IDs each associated for 149 consecutive frames after warmup | Multi-player preservation on one inspected development segment; no labeled MOT accuracy |
| Temporal signal check | Step RMS 0.013860 raw versus 0.005616 estimated over 137 pairs; 139/151 estimates; frames 113-122 abstain | 59.48% lower step variation, not proven physical accuracy; approximate raw-trend alignment is two frames |
| Optional real-shot baseline | IMG_3110: 0 Made / 0 Missed / 1 Unknown, null shooter/release/location | Conservative failure behavior; reliable real Made/Missed classification remains unestablished |
| Shot Event and standalone chart | Idempotent imports, explicit unknown/unlocalized accounting, PNG/SVG/data exports; synthetic demo has 14 unique events | Integration/software behavior, not real-shot prediction accuracy |

Sources: [experience/stabilization report](../outputs/backend_experience_20261113/IMPLEMENTATION_REPORT.md), [multi-player and optional-shot report](../outputs/backend_multi_shots_20261113/IMPLEMENTATION_REPORT.md), and [Shot Event integration report](../outputs/backend_shot_chart_20261113/IMPLEMENTATION_REPORT.md). These are dated records; older UI wording and notebook filenames may differ from the [current usage guide](COURTVISION_BACKEND_NOTEBOOK_WALKTHROUGH.md).

A saved Mode B check used an authorized eight-frame derivative, empty initial corners, simulated manual picker callbacks, explicit preview/confirmation, real local YOLO and selected-source mapping. It demonstrates admission/integration without research-registry membership, not success on all new videos or a new human VS Code test.

The separate [video-classifier Colab notebook](../notebooks/training/CourtVision_Video_Classifier_Colab.ipynb) reports validation means 74.84% MLP and 73.94% temporal CNN across seeds. Its frozen encoder uses 32-frame shot clips and training-only feature normalization. The incomplete reserved-test log supplies no final test result, and those classifiers are not claimed as the current backend outcome model.

## What was selected

The current system keeps manual calibration, explicit confirmation and guarded homography tracking because the learned court alternatives did not establish reliable physical-corner initialization. Existing person detection, conservative association, raw/stabilized outputs and release-bound shot integration provide a usable workflow with explicit limits.

Uncertain/extrapolated positions, UNKNOWN outcomes and null locations are retained. New footage still needs suitable geometry, quality and tracking support. Research license/review gates, same-court grouping and protected-source restrictions are independent of ordinary inference. No training, new model evaluation or protected-media processing was performed to consolidate this documentation.

