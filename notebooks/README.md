# CourtVision notebooks: a numbered development story

Start with this guide to read the research, or open the [current Backend Integration Walkthrough](backend/13_CourtVision_Backend_Integration_Walkthrough.ipynb) to use CourtVision. Step **13** points to that existing notebook; there is no second “final” copy.

The numbers are a **recommended presentation order**, not claimed experiment timestamps or an instruction to Run All. Several notebooks consolidate overlapping experiments. Steps 02–04 cross-reference one another; 08–09 are parallel court-model alternatives; 10 is a companion to 11. Step 12 is later than the first integration prototype. The [research storyline](../docs/COURTVISION_RESEARCH_STORYLINE.md) records the Git evidence and adoption boundaries.

Research files retain training, annotation and historical migration cells. Read their saved evidence first; use a fresh kernel and the original approved inputs only when deliberately reproducing a section. Existing data-access/research gates still apply. This reorganization executes no training and grants no new dataset permission.

## Reading map

```text
01 diagnostics → 02 detector evidence ↔ 03 training/adaptation → 04 scoring → 05 evaluation
06 court analytics → 07 player mapping
                     ├─ 08 segmentation alternative
                     └─ 09 keypoint alternative
10 diagnostics ↔ 11 integrated metric-court prototype
                 → 12 calibration/homography validation → 13 current backend
Separate track: learned video classifiers (teammate ownership unconfirmed)
```

| Step | Notebook | Role |
|---|---|---|
| 01 | [Data Preparation and Model Diagnostics](archive/01_Data_Preparation_and_Model_Diagnostics.ipynb) | Diagnostic foundation; reconstructed historical material |
| 02 | [Detection Data and Threshold Experiments](archive/detection/02_Detection_Data_and_Threshold_Experiments.ipynb) | Detection evaluation and preprocessing; overlaps steps 03-04 |
| 03 | [YOLO Training and Adaptation](archive/detection/03_YOLO_Training_and_Adaptation.ipynb) | Parallel model-training branch |
| 04 | [Shot Tracking and Scoring Experiments](archive/scoring/04_Shot_Tracking_and_Scoring_Experiments.ipynb) | Main shot-baseline history plus parallel trajectory classifiers |
| 05 | [Geometric Scoring Evaluation](archive/scoring/05_Geometric_Scoring_Evaluation.ipynb) | Evaluation record with two distinct historical scopes |
| 06 | [Shooting Analytics and Court Calibration](analytics/06_Shooting_Analytics_and_Court_Calibration.ipynb) | Court-mapping foundation |
| 07 | [Player-to-Court Mapping](analytics/07_Player_to_Court_Mapping.ipynb) | Player-mapping prototype |
| 08 | [Court Segmentation CNN Experiments](analytics/08_Court_Segmentation_CNN_Experiments.ipynb) | Parallel automatic-calibration alternative; not deployed |
| 09 | [Court Keypoint CNN Experiments](analytics/09_Court_Keypoint_CNN_Experiments.ipynb) | Parallel automatic-calibration alternative; not deployed |
| 10 | [Integration Diagnostics](integration/10_Integration_Diagnostics.ipynb) | Companion diagnostic utility; same generation as step 11 |
| 11 | [Video-to-2D Shot Chart Prototype](integration/11_Video_to_2D_Shot_Chart_Prototype.ipynb) | Earlier integrated metric-court prototype |
| 12 | [Court Calibration and Homography Validation](court_registration/12_Court_Calibration_and_Homography_Validation.ipynb) | Later geometry/annotation review workflow |
| 13 | [CourtVision Backend Integration Walkthrough](backend/13_CourtVision_Backend_Integration_Walkthrough.ipynb) | Current user-facing implementation |

The final backend uses local YOLO person detection, manual four-corner calibration, guarded homography tracking, player association/stabilization and shot-event integration. Neither court CNN branch nor the separate learned shot-clip classifiers is claimed to be its production calibration/outcome model.

## Repository navigation and naming

The initial twelve research notebooks were numbered **in place**. The final naming refinement changes only steps 01, 12 and 13. Step 12 now lives in `court_registration/`; step 13 is the single numbered backend entrypoint. Some analytics cells use a bare `YOLO("yolo11n.pt")`, so their directory and local checkpoint remain stable. This index supplies one reading order without moving unrelated experiments.

The earlier backend rename blocker is resolved: the prior work was committed in `91c8cab`, the current working tree was clean, and active references could be migrated. Its code, metadata and saved outputs are preserved. The [Colab notebook](training/CourtVision_Video_Classifier_Colab.ipynb) remains **BLOCKED for rename pending ownership confirmation**, with no content changes.

| Folder | Reader's purpose |
|---|---|
| `archive/` | Canonical historical research, steps 01-05; the folder is an evidence collection, not disposable material |
| `analytics/` | Court analytics and mapping, steps 06-07; parallel CNN alternatives, steps 08-09 |
| `integration/` | Earlier prototype and its diagnostics, steps 10-11 |
| `court_registration/` | Court Registration and Homography: annotation and calibration validation, step 12 |
| `backend/` | Final integrated backend walkthrough, step 13 |
| `training/` | Separate teammate video-classifier experiment |

The [runtime package guide](../courtvision/court_registration_v2/README.md) explains why the internal `court_registration_v2` name remains. It is a compatibility identifier, not another deployed model. See the [final naming review](../docs/COURTVISION_FINAL_NAMING_REVIEW.md) for exact paths, title decisions and validation.

Historical experiment titles, execution counts, outputs, failure traces and dates remain intact. The final refinement updates only the opening display titles of steps 12-13 and two filename cross-references in step 04; executable cells are unchanged. Saved outputs can still print old names. The [rename manifest](../docs/COURTVISION_NOTEBOOK_RENAME_MANIFEST.csv) records both the initial numbering and the subsequent refinement.

## 01. [Data Preparation and Model Diagnostics](archive/01_Data_Preparation_and_Model_Diagnostics.ipynb)

**Role:** Diagnostic foundation; reconstructed historical material.

**Objective and methods.** Establish what shot labels, trajectory features and detector inputs exist before comparing models. Feature/CSV inspection, synthetic trajectory generation, MLP/CNN smoke-test code, YOLO previews, frame extraction and grouped dataset preparation.

**Evidence.** The canonical copy has no saved outputs. It documents executable preparation and diagnostic methods, but it does not establish measured real-shot accuracy. Evidence locations use zero-based JSON cell indices: Markdown cells 1 and 3; code cells 5-19.

**Limits.** Some cells depend on an earlier session, missing legacy weights or original inputs. Synthetic classification scores are not real-video performance; do not Run All.

**Connection.** Provides vocabulary and preparation context for the real detector audit in step 02. Preparation/diagnostic evidence; synthetic classifiers are not the backend outcome model.

**Chronology.** ce99324 (2026-10-29) organized this extracted notebook; 88fad2f consolidated the historical records. Its opening notes identify original diagnostics cells 0-16. This is a reading-order foundation, not proof that all its cells predate every experiment. Confidence: **MEDIUM** in the stated historical placement, not in model accuracy.

## 02. [Detection Data and Threshold Experiments](archive/detection/02_Detection_Data_and_Threshold_Experiments.ipynb)

**Role:** Detection evaluation and preprocessing; overlaps steps 03-04.

**Objective and methods.** Check whether better frame-level detections improve complete shot outcomes. A 44-image annotation audit, cached confidence-threshold comparisons, 60 additional training images, adapted-detector comparisons, retry experiments and trajectory-batch preparation.

**Evidence.** Saved cell 7 shows 26/44 correct outcomes at threshold 0.10 versus 19/44 at 0.50. Cell 16 shows 23/44 versus 28/44 without retries for existing/adapted detectors; cell 22 shows the adapted detector regressing from 36/37 to 33/37 on earlier development recordings. Evidence locations use zero-based JSON cell indices: Cells 4-8, 10-22 and 25-34.

**Limits.** These are different controlled comparisons on development footage, not independent generalization estimates. Adaptation improved some measures and harmed others.

**Connection.** Explains the data and evaluation context for the training branch in step 03 and scoring diagnoses in step 04. Evaluation methodology and failure evidence; no claim that adapted weights replaced the current backend YOLO checkpoint.

**Chronology.** 0f06168 and 912ff8d (2026-10-27) record the audit and rejected thresholds; 05a5c8c and fc601ff (2026-10-29) record adaptation evaluation. The notebook combines work from both dates. Confidence: **HIGH** in the stated historical placement, not in model accuracy.

## 03. [YOLO Training and Adaptation](archive/detection/03_YOLO_Training_and_Adaptation.ipynb)

**Role:** Parallel model-training branch.

**Objective and methods.** Compare the original custom detector with fine-tuned and practice-adapted variants. Separate Colab sections: a 145-train/40-validation original experiment and a 205-train/40-validation adaptation using 60 additional practice images.

**Evidence.** The adaptation section retains input verification, training logs and export of best_custom_v2.pt. Its narrative records 28 epochs and a selected checkpoint matching epoch 18; the earlier training section has source but no saved training output here. Evidence locations use zero-based JSON cell indices: Markdown cells 1-3 and 11-13; saved outputs in cells 14-17.

**Limits.** The 40-image validation split shares footage with training; the practice audit shares session context with adaptation. Frame detection metrics do not measure end-to-end shot accuracy.

**Connection.** Read the outcome regressions in steps 02 and 04 before concluding that newer weights are better. Retained experimental custom weights and comparisons; the backend person detector still uses its existing local YOLO adapter/checkpoint.

**Chronology.** 88fad2f (2026-10-29) consolidated two previously separate training notebooks; section headings retain their original filenames. This packaging date is not a precise date for every Colab execution. Confidence: **MEDIUM** in the stated historical placement, not in model accuracy.

## 04. [Shot Tracking and Scoring Experiments](archive/scoring/04_Shot_Tracking_and_Scoring_Experiments.ipynb)

**Role:** Main shot-baseline history plus parallel trajectory classifiers.

**Objective and methods.** Understand missed attempts, incorrect outcomes and tracking gaps, then compare geometric and learned trajectory approaches. Cached event matching, rim/rebound rules, targeted retries, player-head/active-area filtering, annotation review, tracker controls and MLP versus 1D-CNN pilots with recording/session separation.

**Evidence.** Saved outputs preserve a failed frozen-candidate transfer and subsequent controlled improvements. Cell 88 reports mean development accuracy of 62.34% for CNN1D versus 53.25% for MLP on 77 eligible trajectories; later cells expand to 96 and 109 usable samples. Evidence locations use zero-based JSON cell indices: Cells 36-58, 66-84 and 85-92.

**Limits.** Selected-trajectory accuracy excludes some labeled attempts and is not full-system accuracy. Cells explicitly state that no deployed model was replaced. Historical migration cells can recreate source and must not be run casually.

**Connection.** Step 05 separates a cached development replay from a frozen same-session evaluation. Existing ball tracking/scoring/retry modules remain dependencies of the optional baseline. Trajectory-classifier pilots are research alternatives.

**Chronology.** 3159697 (2026-10-15) established the reorganized shot-evaluation history; October 20 scoring commits precede October 27 practice experiments; c703c4c (2026-10-29) records expanded trajectory training. The file spans multiple stages. Confidence: **HIGH** in the stated historical placement, not in model accuracy.

## 05. [Geometric Scoring Evaluation](archive/scoring/05_Geometric_Scoring_Evaluation.ipynb)

**Role:** Evaluation record with two distinct historical scopes.

**Objective and methods.** Keep reproducible development replay separate from later frozen evaluation. Cached practice_candidate_v2 replay, frozen candidate metadata, validated clip preparation and event/outcome accounting.

**Evidence.** Cell 5 reproduces 26/44 (59.09%) on the practice development set. Cell 10 records 12/23 correct (52.17%) on a later same-session holdout, with unknown and undetected attempts retained. Evidence locations use zero-based JSON cell indices: Cells 1-5 and 7-10.

**Limits.** The two sections use different candidate contexts. Same-session holdout is not unseen-court performance; neither percentage establishes current backend outcome accuracy.

**Connection.** Preserves scoring limits while the story turns to court geometry and position visualization. Evaluation discipline and reproducibility evidence; no training or scorer change is performed by the reorganization.

**Chronology.** 799acb2 (2026-10-29) records frozen same-session evaluation; 88fad2f combines the earlier cached candidate and later evaluation into one historical notebook. Confidence: **HIGH** in the stated historical placement, not in model accuracy.

## 06. [Shooting Analytics and Court Calibration](analytics/06_Shooting_Analytics_and_Court_Calibration.ipynb)

**Role:** Court-mapping foundation.

**Objective and methods.** Turn shot labels and video geometry into interpretable court statistics and a reusable calibration. Label statistics, shared half-court drawing, reference-frame inspection, pretrained-keypoint trial, CVAT color-to-class mask conversion, four manual points and homography persistence.

**Evidence.** Saved cell 6 reports 44 labeled attempts, 16 made and 28 missed (36.36% shooting percentage). Cells 23-25 preserve mask conversion and a one-image/one-mask dataset; cells 29-35 preserve manual points, fitted homography and metadata. Evidence locations use zero-based JSON cell indices: Cells 2-6, 16-25 and 26-43.

**Limits.** The shooting percentage is descriptive ground truth, not prediction accuracy. A tiny fitted-point residual does not verify correct physical markings. The legacy 324-second view and assumed metric court cannot be applied to other views automatically.

**Connection.** Step 07 reuses the drawing and stored calibration. Steps 08-09 investigate alternative automatic court initialization. Shared court drawing, explicit corner correspondence and bottom-center projection concepts survive; historical calibration coordinates are not promoted to new-video defaults.

**Chronology.** 48e5d72 and f05ace4 (2026-10-30) record statistics/drawing; 543bdd5, 81ca7e5 and da30c2d (2026-10-31) record mask/homography, player mapping and shared utilities. Confidence: **HIGH** in the stated historical placement, not in model accuracy.

## 07. [Player-to-Court Mapping](analytics/07_Player_to_Court_Mapping.ipynb)

**Role:** Player-mapping prototype.

**Objective and methods.** Reuse saved calibration in a fresh workflow and map detected player contacts for a selected recording. Matrix/provenance checks, YOLO player previews, video-specific manual calibration and inspection of available teammate shot records.

**Evidence.** Cell 9 verifies the four fitted correspondences; cell 10 records 75 processed preview frames and 149 player detections. These are implementation/coverage observations, not player-location accuracy. Evidence locations use zero-based JSON cell indices: Cells 3-10 and 11-20.

**Limits.** A stationary-view calibration is scope-bound; jumping, occlusion and wrong line identity remain limitations. Some source uses YOLO("yolo11n.pt"), which makes preserving the analytics directory valuable.

**Connection.** Shows what reliable court initialization must support; the next two steps are parallel attempts to automate it. Player foot-point mapping and identity-aware integration concepts; current causal stabilization is implemented in backend modules, not asserted by this preview.

**Chronology.** da30c2d (2026-10-31) extracted reusable calibration/player mapping; a2b5d0e (2026-11-02) updated video prerequisites. Later cells coexist with the earlier teaching example. Confidence: **HIGH** in the stated historical placement, not in model accuracy.

## 08. [Court Segmentation CNN Experiments](analytics/08_Court_Segmentation_CNN_Experiments.ipynb)

**Role:** Parallel automatic-calibration alternative; not deployed.

**Objective and methods.** Test whether predicted court-region masks can supply usable paint corners. COCO polygon masks, DeepLab segmentation training, test-region comparisons, outdoor stretch/letterbox inputs, contour approximation and validation threshold sweeps.

**Evidence.** Cell 21 records validation paint IoU 0.5058 at threshold 0.2 versus 0.2873 at 0.5. Cells 14-15 record zero predicted outdoor paint coverage in both resize trials; cell 19 shows missing or non-four-corner contours. Evidence locations use zero-based JSON cell indices: Cells 8-15 and 16-22.

**Limits.** A tuned validation threshold does not establish outdoor generalization. Region IoU and predicted coverage are different quantities. Predicted masks did not establish reliable automatic paint-corner initialization.

**Connection.** Read step 09 as another automatic-court branch, not a proven improvement over segmentation. Retained as preprocessing/model/failure evidence; not the final production calibration model.

**Chronology.** d8ba088 (2026-11-01) explicitly records segmentation training/evaluation, before the same-day keypoint baseline commit 217de65. Confidence: **HIGH** in the stated historical placement, not in model accuracy.

## 09. [Court Keypoint CNN Experiments](analytics/09_Court_Keypoint_CNN_Experiments.ipynb)

**Role:** Parallel automatic-calibration alternative; not deployed.

**Objective and methods.** Learn paint-keypoint locations and test transfer from source court images to outdoor footage. COCO visibility EDA, heatmap targets, ResNet18 training, ground-truth homographies, physical A/B/C/D review, court-grouped outdoor splits, fine-tuning and resize comparisons.

**Evidence.** Cell 20 records 2155.83 px mean outdoor error; cell 51 records 1595.44 px after fine-tuning at native 3840x2160 resolution. Cell 53 records 1620.84 px with letterboxing. The reduction still leaves very large errors. Evidence locations use zero-based JSON cell indices: Cells 0-16, 20-21 and 24-54.

**Limits.** The saved source-dataset PCK result is not outdoor accuracy. The outdoor split has 13 training and 3 validation images, with deferred/uncertain annotations preserved. Lower error does not certify safe homography initialization.

**Connection.** Explains why subsequent integration retains explicit geometry review instead of assuming CNN-derived calibration. Research alternative and annotation lessons; the backend does not load these court-keypoint checkpoints.

**Chronology.** 217de65 (2026-11-01) names the keypoint CNN baseline; 68a2905, 8086942 and 19913dc record outdoor preparation/review/fine-tuning. Git --follow also traces earlier analytics ancestry, which is not evidence the CNN existed on October 30. Confidence: **HIGH** in the stated historical placement, not in model accuracy.

## 10. [Integration Diagnostics](integration/10_Integration_Diagnostics.ipynb)

**Role:** Companion diagnostic utility; same generation as step 11.

**Objective and methods.** Inspect actual saved detector/scorer observations and alignment before interpreting a chart. Verified saved-analysis discovery, Basic/crop diagnostic JSON, cached boxes/ball observations on frame 54 and reviewed camera-alignment checks.

**Evidence.** The current editable notebook has no saved outputs; it supplies four diagnostic code cells. Historical executed copies exist under outputs/integration and remain unchanged. Evidence locations use zero-based JSON cell indices: All four code cells (1, 3, 5, 7).

**Limits.** Requires compatible saved outputs and reviewed anchors. Missing ball observations stay missing. No new accuracy result is inferred from this empty-output editable copy.

**Connection.** A reading aid for step 11, not proof that diagnostics historically preceded the prototype. Diagnostic concepts and reuse of existing modules; current backend diagnostics are a separate interface.

**Chronology.** 81a2480 (2026-11-01) introduced the integration generation; ec42816 and a2b5d0e (2026-11-02) revised its diagnostic/prerequisite workflow. Confidence: **HIGH** in the stated historical placement, not in model accuracy.

## 11. [Video-to-2D Shot Chart Prototype](integration/11_Video_to_2D_Shot_Chart_Prototype.ipynb)

**Role:** Earlier integrated metric-court prototype.

**Objective and methods.** Connect video selection, detection, geometry, identity, shot association and synchronized exports in visible stages. Fifteen Q1-Q15 stages, source-bound caches, independent court checks, hoop references, LK/RANSAC alignment, persistent identities, separate automatic/reviewed outcomes and H.264 export.

**Evidence.** The canonical saved run selects 3378 frames and records detections in 3376 frames; Q9 stops for missing court coverage. Separate dated validation reports document earlier completed runs. The retained failure is not rewritten as a successful full run. Evidence locations use zero-based JSON cell indices: Q1-Q15, especially saved Q2-Q9; docs/stage_prerequisites_validation.md.

**Limits.** Metric assumptions differ from the unitless backend. Missing references, camera cuts and unsupported releases remain blocking/unmapped. Whole-video defaults here differ from the beginner range default in step 13.

**Connection.** Step 12 formalizes physical identity and annotation/geometry review; step 13 supplies the reusable session-based interface. Shared detection, identity, drawing and shot-association modules remain useful; the earlier notebook itself is not the current final walkthrough.

**Chronology.** 81a2480 (2026-11-01) records synchronized integration; ec42816, 3cd542a and a2b5d0e (2026-11-02) record staged rebuilding, identity/full-range processing and separate prerequisites. Confidence: **HIGH** in the stated historical placement, not in model accuracy.

## 12. [Court Calibration and Homography Validation](court_registration/12_Court_Calibration_and_Homography_Validation.ipynb)

**Role:** Later geometry/annotation review workflow.

**Objective and methods.** Separate visible features, physical court identity and verified metric geometry from unsupported assumptions. Source identity/native resolution, saved versus draft annotations, named points/lines, physical orientation, dimension status, RANSAC/line checks and selected-end projection.

**Evidence.** This canonical notebook has no saved outputs. Its code explicitly blocks metric calibration for drafts, unknown dimensions or insufficient/rejected geometry; executed copies under outputs/court_registration_v2/half_court preserve that validation context. Evidence locations use zero-based JSON cell indices: Sections 3-7 and 9-10; tools/court_registration_v2/build_notebook.py.

**Limits.** A single-basket view does not prove a single-basket venue. The metric research workflow is distinct from normalized backend paint coordinates, and it does not automatically train a model or verify labels.

**Connection.** Provides the annotation/validation context for the backend's explicit calibration and failure semantics. Shared Court Registration and Homography infrastructure; do not equate the metric notebook's requirements with an assertion that the backend knows real court dimensions. "Validation" describes the checks performed, not a claim that the pilot's drafts or dimensions are already verified.

**Chronology.** 9357c6a (2026-11-08) and 207d735 (2026-11-09) record v2 annotation/calibration. This is later than the November 1-2 prototype, so it is placed after it. Confidence: **HIGH** in the stated historical placement, not in model accuracy.

## 13. [CourtVision Backend Integration Walkthrough](backend/13_CourtVision_Backend_Integration_Walkthrough.ipynb)

**Role:** Current user-facing implementation.

**Objective and methods.** Make authorized video inference reusable through a notebook and service/API boundary. Mode A reviewed baseline; Mode B local/upload sessions; explicit four-corner preview/confirmation; LocalYoloDetector, guarded RegistrationTracker, player association/stabilization, optional baseline events, teammate Shot Event API and standalone chart/export.

**Evidence.** The current saved notebook displays the full control workflow. Actual baseline/shot integration results are separately recorded in dated implementation reports; current widget output alone does not prove arbitrary new-video mapping success. Evidence locations use zero-based JSON cell indices: Sections 1-12; docs/COURTVISION_FRONTEND_API.md; docs/COURTVISION_SHOT_EVENT_INTEGRATION.md.

**Limits.** Four visible corners, suitable geometry/quality and successful tracking remain required. Failure mappings stay null; coordinates are local/unitless. Imported outcomes and synthetic demos do not establish automatic shooting accuracy.

**Connection.** This is the final reading step and current tool entrypoint. Frontend/teammate consumers use the documented service and Shot Event contracts. Its numbered integration title describes the implemented session, mapping and export workflow without claiming learned outcome accuracy.

**Chronology.** c923401/5258faa (2026-11-11) record user-provided inference; efdb9fb/1811dbf and 2e7ef6f (2026-11-13) record player stability/multi-player behavior and Shot Event integration. Its edits were preserved in the initial numbering task and were committed in `91c8cab` before the final naming refinement. Confidence: **HIGH** in the stated historical placement, not in model accuracy.

## Parallel track: learned video classifiers

[Open the unchanged Colab notebook](training/CourtVision_Video_Classifier_Colab.ipynb). It uses a frozen ResNet18 feature encoder and learned MLP/temporal-CNN heads, with separate training/validation and reserved evaluation. Saved cell 12 reports mean validation accuracy of 74.84% for MLP and 73.94% for temporal CNN across three seeds. Cell 13 contains an incomplete reserved-test feature-extraction progress log; it is not a final reserved-test score.

This is shot-clip classification, separate from automatic attempt detection, player tracking and backend integration. The notebook contains another workstation’s paths, so its ownership/portability needs confirmation before renaming or reproducing it. Git commits `88fad2f` (2026-10-29) and `abc8f37` (2026-10-30) locate the handoff/evaluation work. No model or teammate module was changed, and no reserved footage was opened.

## Reproducibility and navigation

The [storyline document](../docs/COURTVISION_RESEARCH_STORYLINE.md) explains what was adopted and what remained experimental, lists current supporting modules, records verification and identifies legacy links that remain historical. The [CSV manifest](../docs/COURTVISION_NOTEBOOK_RENAME_MANIFEST.csv) records every original/new path, rename exception, updated reference and preservation hash.

The previous [cleanup audit](../docs/COURTVISION_REPOSITORY_CLEANUP_AUDIT.md) and its inventory remain unchanged historical snapshots. Their old canonical paths are resolved through the new manifest. No snapshots under `outputs/`, annotations, datasets, checkpoints or access policies were renamed.

