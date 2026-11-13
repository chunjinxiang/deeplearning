# CourtVision Research Storyline

Canonical paths reflect the final naming refinement after commit `91c8cab`. The [final naming review](COURTVISION_FINAL_NAMING_REVIEW.md) records the latest changes and tests. Sections explicitly labeled "initial numbering" below retain the earlier migration evidence.

Prepared 2026-11-14, Asia/Singapore. Start with the [numbered notebook guide](../notebooks/README.md). The [rename manifest](COURTVISION_NOTEBOOK_RENAME_MANIFEST.csv) records exact original/new paths, exceptions and preservation hashes. This is a presentation and reference migration; no CV algorithm, dataset, annotation, checkpoint, research gate or teammate model was changed.

## How to interpret this story

The project investigates basketball shooting analytics: detecting people/ball/hoop, identifying attempts and outcomes, relating image observations to court geometry, and presenting results that retain their source and uncertainty. A shot-clip classifier, an event detector, a homography and a player map solve different parts of that problem. Successful validation of one part does not validate the complete system.

The sequence is a **reading order**, not a manufactured single chronology. Notebook source/Markdown and saved text outputs were inspected alongside `git log --follow`, current Python consumers, dated documentation and run-artifact references. Saved figures and all output MIME payloads were retained; they were not regenerated or used to inspect protected media. Commit dates establish that content was recorded by a date, not exactly when a training run occurred. Notebook ancestry can cross a rename or content split, so a first `--follow` date is not automatically a model's invention date.

For example, the scoring notebook spans October 15–29, while the detector audit emphasizes October 27–29. Reading detector data before scoring is pedagogical. Segmentation and keypoint CNNs are alternative branches. Diagnostics and the integration prototype share a November 1–2 generation. Reviewed v2 calibration is recorded November 8–9 and follows that prototype in this sequence. The current backend is recorded November 11–13.

## Recorded chronology versus presentation order

| Reading step | Strongest historical evidence | Interpretation |
|---|---|---|
| 01: [Data Preparation and Model Diagnostics](../notebooks/archive/01_Data_Preparation_and_Model_Diagnostics.ipynb) | ce99324 (2026-10-29) organized this extracted notebook; 88fad2f consolidated the historical records. Its opening notes identify original diagnostics cells 0-16. This is a reading-order foundation, not proof that all its cells predate every experiment. | MEDIUM; Diagnostic foundation; reconstructed historical material. |
| 02: [Detection Data and Threshold Experiments](../notebooks/archive/detection/02_Detection_Data_and_Threshold_Experiments.ipynb) | 0f06168 and 912ff8d (2026-10-27) record the audit and rejected thresholds; 05a5c8c and fc601ff (2026-10-29) record adaptation evaluation. The notebook combines work from both dates. | HIGH; Detection evaluation and preprocessing; overlaps steps 03-04. |
| 03: [YOLO Training and Adaptation](../notebooks/archive/detection/03_YOLO_Training_and_Adaptation.ipynb) | 88fad2f (2026-10-29) consolidated two previously separate training notebooks; section headings retain their original filenames. This packaging date is not a precise date for every Colab execution. | MEDIUM; Parallel model-training branch. |
| 04: [Shot Tracking and Scoring Experiments](../notebooks/archive/scoring/04_Shot_Tracking_and_Scoring_Experiments.ipynb) | 3159697 (2026-10-15) established the reorganized shot-evaluation history; October 20 scoring commits precede October 27 practice experiments; c703c4c (2026-10-29) records expanded trajectory training. The file spans multiple stages. | HIGH; Main shot-baseline history plus parallel trajectory classifiers. |
| 05: [Geometric Scoring Evaluation](../notebooks/archive/scoring/05_Geometric_Scoring_Evaluation.ipynb) | 799acb2 (2026-10-29) records frozen same-session evaluation; 88fad2f combines the earlier cached candidate and later evaluation into one historical notebook. | HIGH; Evaluation record with two distinct historical scopes. |
| 06: [Shooting Analytics and Court Calibration](../notebooks/analytics/06_Shooting_Analytics_and_Court_Calibration.ipynb) | 48e5d72 and f05ace4 (2026-10-30) record statistics/drawing; 543bdd5, 81ca7e5 and da30c2d (2026-10-31) record mask/homography, player mapping and shared utilities. | HIGH; Court-mapping foundation. |
| 07: [Player-to-Court Mapping](../notebooks/analytics/07_Player_to_Court_Mapping.ipynb) | da30c2d (2026-10-31) extracted reusable calibration/player mapping; a2b5d0e (2026-11-02) updated video prerequisites. Later cells coexist with the earlier teaching example. | HIGH; Player-mapping prototype. |
| 08: [Court Segmentation CNN Experiments](../notebooks/analytics/08_Court_Segmentation_CNN_Experiments.ipynb) | d8ba088 (2026-11-01) explicitly records segmentation training/evaluation, before the same-day keypoint baseline commit 217de65. | HIGH; Parallel automatic-calibration alternative; not deployed. |
| 09: [Court Keypoint CNN Experiments](../notebooks/analytics/09_Court_Keypoint_CNN_Experiments.ipynb) | 217de65 (2026-11-01) names the keypoint CNN baseline; 68a2905, 8086942 and 19913dc record outdoor preparation/review/fine-tuning. Git --follow also traces earlier analytics ancestry, which is not evidence the CNN existed on October 30. | HIGH; Parallel automatic-calibration alternative; not deployed. |
| 10: [Integration Diagnostics](../notebooks/integration/10_Integration_Diagnostics.ipynb) | 81a2480 (2026-11-01) introduced the integration generation; ec42816 and a2b5d0e (2026-11-02) revised its diagnostic/prerequisite workflow. | HIGH; Companion diagnostic utility; same generation as step 11. |
| 11: [Video-to-2D Shot Chart Prototype](../notebooks/integration/11_Video_to_2D_Shot_Chart_Prototype.ipynb) | 81a2480 (2026-11-01) records synchronized integration; ec42816, 3cd542a and a2b5d0e (2026-11-02) record staged rebuilding, identity/full-range processing and separate prerequisites. | HIGH; Earlier integrated metric-court prototype. |
| 12: [Court Calibration and Homography Validation](../notebooks/court_registration/12_Court_Calibration_and_Homography_Validation.ipynb) | 9357c6a (2026-11-08) and 207d735 (2026-11-09) record v2 annotation/calibration. This is later than the November 1-2 prototype, so it is placed after it. | HIGH; Later geometry/annotation review workflow. |
| 13: [CourtVision Backend Integration Walkthrough](../notebooks/backend/13_CourtVision_Backend_Integration_Walkthrough.ipynb) | c923401/5258faa (2026-11-11) record user-provided inference; efdb9fb/1811dbf and 2e7ef6f (2026-11-13) record player stability/multi-player behavior and Shot Event integration. Its edits were preserved in the initial numbering task and committed in 91c8cab before the final naming refinement. | HIGH; Current user-facing implementation. |

The data preparation/diagnostics notebook was extracted/organized on October 29; its title identifies diagnostic content, not a claim that every cell was the first code written. The keypoint notebook's Git ancestry includes October 30 shooting analytics; commit `217de65` on November 1 is the stronger evidence for the actual keypoint-CNN stage. Consolidated training/evaluation sections retain the filenames of their earlier source notebooks rather than pretending those were one experiment.

## Data preparation, detection and scoring

[Data Preparation and Model Diagnostics](../notebooks/archive/01_Data_Preparation_and_Model_Diagnostics.ipynb) documents feature inspection, synthetic trajectory smoke tests, frame extraction and grouped detector preparation. The current copy has no saved outputs, so it establishes methods rather than a measured score. Synthetic MLP/CNN success must not be reported as real basketball classification accuracy.

[Detection Data and Threshold Experiments](../notebooks/archive/detection/02_Detection_Data_and_Threshold_Experiments.ipynb) supplies concrete preparation evidence: 44 audit images selected independently of model predictions, manually reviewed labels, and 60 extra training images packaged with the original 145 training/40 validation split. Its saved comparisons make an important distinction: cleaner frame-level detections do not necessarily produce more correct complete shot outcomes. Cell 7 records 26/44 correct at ball threshold 0.10 and 19/44 at 0.50. Those results supported rejecting that threshold change for the historical candidate.

[YOLO Training and Adaptation](../notebooks/archive/detection/03_YOLO_Training_and_Adaptation.ipynb) preserves original fine-tuning and later adaptation as separate Colab sections. The adaptation logs verify 205 training and 40 validation images and save a distinct checkpoint. The 44-image audit was excluded from the training batch, but shared practice-session context still limits independence. Step 02 then records 23/44 versus 28/44 correct with retries disabled for existing/adapted detectors, and a regression from 36/37 to 33/37 on earlier development recordings. These are separate controls, not one increasing accuracy curve.

[Shot Tracking and Scoring Experiments](../notebooks/archive/scoring/04_Shot_Tracking_and_Scoring_Experiments.ipynb) records cached replay, near-hoop missing detections, rebound/rim scoring, targeted retries, head/active-area filters, annotation review and tracker controls. The frozen candidate failed on new practice footage before subsequent tuning. Keeping that failure is essential: later results on the tuned recording cannot be relabeled independent tests. Its learned trajectory branch later compares MLP and 1D CNN on 77, 96 and 109 usable trajectories, with explicit exclusions and recording/session-separated folds. Saved cell 88 gives mean development accuracy 62.34% for CNN1D and 53.25% for MLP on the 77-trajectory pilot. Coverage and downstream detector reuse prevent interpreting this as full-system deployment accuracy. Later source explicitly says no deployed model was replaced.

[Geometric Scoring Evaluation](../notebooks/archive/scoring/05_Geometric_Scoring_Evaluation.ipynb) keeps two evaluation scopes separate: an earlier cached 26/44 practice replay and a later frozen same-session holdout with 12/23 correct, four unknown outcomes and three undetected attempts. The latter is not an unseen-court test. Existing frozen configurations, reviewed-label provenance and original output paths remain unchanged; no footage from those evaluations was reopened here.

## Court geometry: foundations and alternative models

[Shooting Analytics and Court Calibration](../notebooks/analytics/06_Shooting_Analytics_and_Court_Calibration.ipynb) begins from labeled shooting statistics and a visible court model, then inspects native-resolution frames, trials pretrained keypoints, converts CVAT masks into class IDs, and manually selects calibration points. Its saved 16 made/28 missed among 44 attempts yields a descriptive shooting percentage of 36.36%, not model accuracy. The one-image/one-mask preparation and explicit manual correspondence evidence explain the initial geometry work without implying a large custom segmentation dataset.

[Player-to-Court Mapping](../notebooks/analytics/07_Player_to_Court_Mapping.ipynb) demonstrates shared calibration loading and image-to-court projection in a fresh workflow. A saved preview reports 75 frames and 149 detections; a fitted-corner check is evidence of mathematical consistency with selected correspondences, not surveyed player accuracy. The legacy stationary-view calibration at 324 seconds cannot certify an entire moving-camera recording. The later integration documentation records why near-zero fitted residuals can coexist with incorrect physical line selection.

[Court Segmentation CNN Experiments](../notebooks/analytics/08_Court_Segmentation_CNN_Experiments.ipynb) is an automatic-initialization alternative: DeepLab court-region masks, outdoor resizing and contour-based corner extraction. Saved validation paint IoU is 0.5058 at threshold 0.2 compared with 0.2873 at 0.5. Outdoor trials report zero paint coverage despite different resize strategies, and predicted contours can have no corners or more than four. Neither a tuned threshold nor a good region score guarantees the four required physical corners.

[Court Keypoint CNN Experiments](../notebooks/analytics/09_Court_Keypoint_CNN_Experiments.ipynb) tests a different alternative: visibility-aware ResNet18 heatmaps, reviewed physical corner labels and a court-grouped outdoor split. It records 2155.83 px mean outdoor error before fine-tuning and 1595.44 px afterward at native 3840×2160 resolution. Letterboxing records 1620.84 px. The reduced error remains too large to infer trustworthy court initialization. The source-dataset PCK result concerns a different evaluation space; it does not contradict the outdoor failure. The 13-training/3-validation outdoor split and deferred labels are retained as limitations.

**Adoption boundary:** neither the DeepLab court model nor these keypoint CNN checkpoints is loaded by the current backend calibration path. The final code still requires explicit user-selected paint corners and physical orientation. The experiments explain why automatic initialization remains unestablished; the repository does not prove that every design decision was caused by one specific failed model run.

## Integration and later calibration review

[Integration Diagnostics](../notebooks/integration/10_Integration_Diagnostics.ipynb) reads verified saved analysis, distinguishes raw detector observations from accepted ball tracks, and inspects camera alignment. Its editable copy has no saved outputs; executed historical copies remain in their original validation directories. It is a diagnostic companion to [Video-to-2D Shot Chart Prototype](../notebooks/integration/11_Video_to_2D_Shot_Chart_Prototype.ipynb), not necessarily its temporal predecessor.

The fifteen-stage prototype connects selection, detection, bottom-center foot estimates, independent geometry checks, bidirectional LK/RANSAC alignment, persistent identities, shot association and synchronized exports. Automatic outcomes and manually reviewed outcomes stay separate. The canonical saved run selects 3378 frames and records person detections on 3376; it then stops at Q9 because reviewed court coverage is missing. That preserved failure shows stage gating. Earlier completed validations are separate records in [stage prerequisite validation](stage_prerequisites_validation.md), [video management](video_file_management.md) and [integration instructions](../notebooks/integration/README.md); this migration did not rerun them.

[Court Calibration and Homography Validation](../notebooks/court_registration/12_Court_Calibration_and_Homography_Validation.ipynb) formalizes source identity, draft/review status, physical-end/side anchors, unknown venue dimensions and independent geometry checks. Its source refuses unsupported metric calibration and never fills hidden landmarks or unverified dimensions with defaults. Executed copies under `outputs/court_registration_v2/half_court/` preserve the validation context; the canonical notebook itself has no saved outputs. This metric research workflow is distinct from the backend's unitless paint coordinate mapping, although both depend on the Court Registration and Homography infrastructure. The title describes a validation workflow, not a successfully certified pilot: drafts and unknown dimensions remain blockers.

## Current implementation and what powers it

[CourtVision Backend Integration Walkthrough](../notebooks/backend/13_CourtVision_Backend_Integration_Walkthrough.ipynb) is the single current user-facing notebook, now numbered as step 13. Its earlier edited state was preserved and subsequently committed; the final refinement safely migrated current references while preserving all code and saved outputs. Mode A retains the reviewed IMG_3110 baseline. Mode B admits ordinary new inference videos without adding them to the historical research whitelist, retains protected-source checks, starts with empty corners and requires explicit calibration confirmation. The later UI does not fabricate a rights attestation when no checkbox was supplied.

| Responsibility | Existing modules, unchanged except the noted help-path string |
|---|---|
| Notebook selection, calibration UI and ranges | `tools/backend_walkthrough.py`, `tools/calibration_picker.py`, `tools/backend_range_controls.py`, `tools/run_backend_demo.py` |
| Session/API/contracts | `courtvision/backend/service.py`, `processor.py`, `contracts.py`, `http_api.py` |
| Source admission and research separation | `courtvision/backend/video_inputs.py`, `courtvision/video_paths.py`, `courtvision/court_registration_v2/workflow_policy.py` |
| Local person detection | `courtvision/backend/detection.py` / `LocalYoloDetector`, existing `notebooks/analytics/yolo11n.pt` |
| Homography validation/tracking | `courtvision/court_registration_v2/core.py`, `half_court.py`, `video_tracking.py` / `RegistrationTracker` |
| Player identity and causal stabilization | `courtvision/player_identity.py`, `courtvision/backend/temporal.py`; earlier mapping in `courtvision/player_mapping.py` |
| Existing optional shot baseline | `courtvision/backend/shots.py`, `courtvision/basic_detector.py`, `core.py`, `scoring.py`, `shooter_association.py`, `shot_chart.py` |
| Teammate events and standalone chart | `courtvision/backend/shot_events.py`, `shot_chart_rendering.py`; preserve Made/Missed/Unknown and null locations |
| Shared court drawing and video export | `courtvision/court_utils.py` (only notebook-help path updated), `courtvision/backend/rendering.py`, `playback.py` |

The [Frontend API](COURTVISION_FRONTEND_API.md), [Shot Event integration contract](COURTVISION_SHOT_EVENT_INTEGRATION.md) and [walkthrough guide](COURTVISION_BACKEND_NOTEBOOK_WALKTHROUGH.md) remain current integration references. Existing 1.0 provider compatibility and the 1.1 import layer are not duplicate models. A teammate outcome import is an integration capability, not proof that a learned classifier has replaced the existing automatic baseline.

**Court Registration and Homography** is the user-facing name. The internal `courtvision/court_registration_v2/` package remains unchanged: research bundle locks record its source paths and hashes, historical tools import it, and the same namespace contains experimental annotation/learning modules. A cosmetic package move would need a separate compatibility migration. The [package guide](../courtvision/court_registration_v2/README.md) identifies the active geometry/tracker modules and the separate research code. Dataset, output, phase and schema names retain their scientific meaning.

The backend preserves raw versus stabilized values, failure-null mappings, explicit reinitialization and unitless local coordinates. Four visible corners, suitable camera geometry/video quality and validated tracking remain prerequisites. Identity association can be ambiguous; foot estimates are affected by jumping/occlusion. UNKNOWN outcomes and unmapped events remain in output accounting. A full-court chart is a display template, not evidence that a single calibrated view accurately covers both baskets. The HTTP adapter remains a local single-worker prototype.

## Separate teammate/model track

[CourtVision_Video_Classifier_Colab.ipynb](../notebooks/training/CourtVision_Video_Classifier_Colab.ipynb) stays unchanged and outside the numbered main sequence. It documents a frozen visual encoder with MLP and temporal-CNN heads, training-only feature normalization and validation-selected checkpoints. Saved cell 12 reports mean validation accuracy 74.84% and 73.94% respectively; cell 13 contains incomplete reserved-test extraction progress, not a final test result. It has another workstation's paths and potential teammate ownership. Renaming is BLOCKED pending ownership confirmation; the rest of the migration does not depend on that confirmation. Neither training modules nor models were changed, and no reserved data was accessed.

## Migration choices and exact mapping

The initial numbering renamed twelve notebooks in place. This refinement changes three canonical paths: step 01 gets a purpose-based diagnostic title; step 12 moves to `notebooks/court_registration/` with a calibration/validation title; step 13 becomes the numbered backend integration walkthrough. Other locations retain their working-directory and checkpoint assumptions. Only two opening display headings and two Markdown filename references change inside notebooks; executable cells, saved outputs and historical experiment narratives are preserved.

| Step | Original path | Current path | Status |
|---|---|---|---|
| 01 | `notebooks/archive/CourtVision_Early_Diagnostics.ipynb` | [notebooks/archive/01_Data_Preparation_and_Model_Diagnostics.ipynb](../notebooks/archive/01_Data_Preparation_and_Model_Diagnostics.ipynb) | Renamed in place |
| 02 | `notebooks/archive/detection/CourtVision_Detection_Data_Experiments.ipynb` | [notebooks/archive/detection/02_Detection_Data_and_Threshold_Experiments.ipynb](../notebooks/archive/detection/02_Detection_Data_and_Threshold_Experiments.ipynb) | Renamed in place |
| 03 | `notebooks/archive/detection/CourtVision_YOLO_Training_History.ipynb` | [notebooks/archive/detection/03_YOLO_Training_and_Adaptation.ipynb](../notebooks/archive/detection/03_YOLO_Training_and_Adaptation.ipynb) | Renamed in place |
| 04 | `notebooks/archive/scoring/CourtVision_Scoring_Tracking_Experiments.ipynb` | [notebooks/archive/scoring/04_Shot_Tracking_and_Scoring_Experiments.ipynb](../notebooks/archive/scoring/04_Shot_Tracking_and_Scoring_Experiments.ipynb) | Renamed in place |
| 05 | `notebooks/archive/scoring/CourtVision_Geometric_Evaluation_History.ipynb` | [notebooks/archive/scoring/05_Geometric_Scoring_Evaluation.ipynb](../notebooks/archive/scoring/05_Geometric_Scoring_Evaluation.ipynb) | Renamed in place |
| 06 | `notebooks/analytics/CourtVision_Shooting_Analytics.ipynb` | [notebooks/analytics/06_Shooting_Analytics_and_Court_Calibration.ipynb](../notebooks/analytics/06_Shooting_Analytics_and_Court_Calibration.ipynb) | Renamed in place |
| 07 | `notebooks/analytics/CourtVision_Player_Court_Tracking.ipynb` | [notebooks/analytics/07_Player_to_Court_Mapping.ipynb](../notebooks/analytics/07_Player_to_Court_Mapping.ipynb) | Renamed in place |
| 08 | `notebooks/analytics/CourtVision_Court_Segmentation_CNN.ipynb` | [notebooks/analytics/08_Court_Segmentation_CNN_Experiments.ipynb](../notebooks/analytics/08_Court_Segmentation_CNN_Experiments.ipynb) | Renamed in place |
| 09 | `notebooks/analytics/CourtVision_Court_Keypoint_Detection.ipynb` | [notebooks/analytics/09_Court_Keypoint_CNN_Experiments.ipynb](../notebooks/analytics/09_Court_Keypoint_CNN_Experiments.ipynb) | Renamed in place |
| 10 | `notebooks/integration/CourtVision_Integration_Diagnostics.ipynb` | [notebooks/integration/10_Integration_Diagnostics.ipynb](../notebooks/integration/10_Integration_Diagnostics.ipynb) | Renamed in place |
| 11 | `notebooks/integration/CourtVision_Video_to_2D_Shot_Chart.ipynb` | [notebooks/integration/11_Video_to_2D_Shot_Chart_Prototype.ipynb](../notebooks/integration/11_Video_to_2D_Shot_Chart_Prototype.ipynb) | Renamed in place |
| 12 | `notebooks/court_registration_v2/01_ground_truth_calibration.ipynb` | [notebooks/court_registration/12_Court_Calibration_and_Homography_Validation.ipynb](../notebooks/court_registration/12_Court_Calibration_and_Homography_Validation.ipynb) | Renamed and moved |
| 13 | `notebooks/backend/CourtVision_Backend_MVP_Walkthrough.ipynb` | [notebooks/backend/13_CourtVision_Backend_Integration_Walkthrough.ipynb](../notebooks/backend/13_CourtVision_Backend_Integration_Walkthrough.ipynb) | Renamed in place; previous blocker resolved |
| Parallel | `notebooks/training/CourtVision_Video_Classifier_Colab.ipynb` | [notebooks/training/CourtVision_Video_Classifier_Colab.ipynb](../notebooks/training/CourtVision_Video_Classifier_Colab.ipynb) | BLOCKED for rename; retained |

The CSV manifest retains original pre-numbering paths and maps them to the current canonical files. Its `prior_*` and `refinement_*` columns preserve the intermediate paths, previous status/hash and final-refinement evidence. The separate cleanup audit and inventory remain unchanged historical snapshots.

### Initial numbering evidence (before the final naming refinement)

In the earlier task, `git mv` was attempted after path/hash checks but the sandbox denied writing `.git/index.lock`. Native PowerShell `Move-Item -LiteralPath` performed the twelve verified in-place renames. That task did not stage, commit or push. Those changes were subsequently committed as `91c8cab` before this refinement began; the following counts describe that earlier task, not the current Git diff.

Seven renamed notebooks are byte-identical. Five needed filename changes in eleven source cells: step 03 cell 12; step 04 cells 1, 4, 5, 26, 31, 53, 82; step 06 cell 35; step 07 cell 0; step 10 cell 0. Indices are zero-based. A source-field-only JSON patch preserved original serialization elsewhere, and a deep comparison verified that no output, execution count, cell metadata, notebook metadata, figure payload or non-reference source content changed. The manifest stores before/after byte hashes and a hash of the notebook JSON with cell source fields removed.

### Initial numbering reference updates

Current navigation was updated in root README, `notebooks/integration/README.md`, `docs/court_landmark_annotation.md`, `docs/video_file_management.md` and `docs/court_registration_v2/ANNOTATION_SCHEMA.md`. The dated video-management/stage-prerequisite reports explicitly retain their historical changed-file lists and now point to the migration map. Historical audit files, output logs/manifests, source snapshots and validation notebooks were not rewritten.

Executable references were updated in `tools/court_registration_v2/build_notebook.py`, `check_half_court.py`, `check_phase1.py`, `prepare_half_court_pilot.py`, `report_phase1.py`, `tools/train_court_landmarks.py`, `tools/validate_court_landmarks.py`, `tests/test_video_paths.py` and `tests/test_video_workflow.py`. The landmark tools' protected-notebook path now follows the same notebook to its new name; the protection itself is unchanged. `courtvision/court_utils.py` only changes the calibration-help filename in an error message. No active Python module was renamed.

### Historical scripts: stage labels without renaming

| Existing source | Research-stage label |
|---|---|
| `shotannotation.py` | Shot annotation and label review, steps 01–05 |
| `courtvision/practice_candidate.py`, `scoring.py`, `retry.py` | Cached scoring candidate and failure analysis, steps 04–05 |
| `courtvision/models.py`, `features.py`, `evaluation.py` | Learned trajectory comparison branch within step 04 |
| `tools/train_court_landmarks.py`, `run_court_landmark_v2.py`, `run_court_landmark_transfer.py` | Later landmark-model extensions of step 09; configurations and results remain separate |
| `tools/audit_court_segmentation.py` | Segmentation audit/failure analysis following step 08 |
| `tools/evaluate_pretrained_court_models.py` | Publisher baseline/feasibility branch; not production initialization |
| `tools/court_registration_v2/prepare_half_court_pilot.py`, `prepare_phase3a.py`, `prepare_phase3b_new_videos.py` | Reviewed annotation preparation, step 12 |
| `tools/court_registration_v2/prepare_phase4_baseline.py`, `preview_phase4b_augmentation.py` | Subsequent readiness/augmentation research; no new training permission |
| `scripts/colab_video.py`, `train_video_classifier.py` | Separate learned video-classifier track; ownership preserved |

## Remaining legacy paths and execution limits

No current Python notebook target is intended to retain a missing renamed path. Historical records deliberately do. They should be interpreted through the manifest, not silently edited or rerun as current launchers:

- `outputs/integration/new_video_validation/verify_workflows.py`, `q11_range_validation/run_actual.py`, `q11_range_validation/verify_notebook.py`, `shooter_identity_validation/verify_notebook.py`, `stage_prerequisites_validation/validate_notebook.py` and `video_paths_validation/validate_notebook.py` retain the original prototype filename. These are frozen validation scripts under `outputs/integration/`, not current tooling; deliberate replay needs the mapped target and its original experiment context.
- `docs/COURTVISION_COMPLETE_PROJECT_AUDIT.md`, `docs/COURTVISION_FILE_DEPENDENCY_MANIFEST.json`, both cleanup reports and `archives/documentation/README_before_workflow_cleanup_2026-10-29.md` keep their original inventory paths. They are historical snapshots.
- Earlier consolidated names `CourtVision_YOLO_Baseline_Colab.ipynb`, `CourtVision_YOLO_Adaptation_Colab.ipynb`, `CourtVision_Current_Candidate.ipynb`, `CourtVision_Heldout_Evaluation.ipynb`, `CourtVision_Cleaned_Local.ipynb` and `deeplearning.ipynb` are historical provenance, not new missing files introduced by this migration. Their context is retained in steps 01, 03–05 and recovery archives.
- `outputs/colab_video_classifier_setup/courtvision_video_colab_setup.zip`, `outputs/project_cleanup_backup_2026-10-29_consolidation/` and `outputs/project_cleanup_backup_2026-10-29_v2/` were already absent. Older README instructions are not evidence that these recovery packages currently exist.
- Historical notebooks retain `C:/Users/zisty/Documents/JX/deeplearning`, old video/weight locations, external downloads and original-session dependencies. Portability repairs would be a separate task, not a reason to change recorded results.
- `tools/court_registration_v2/check_phase1.py` has an existing phase-specific `NON-METRIC diagnostic only` output assertion that is not emitted by the later half-court notebook. Its target path was migrated, but its historical real-image/GUI checks were not run or rewritten. `check_half_court.py` also assumes a restricted phase-specific Git diff and existing protected-file snapshot. The focused builder test below avoids these unrelated historical assumptions and does not execute notebook cells.

## Initial numbering verification (historical)

**Result: 74 focused tests passed (6.450 seconds reported by unittest), with zero failures or skips.** This includes five new navigation/builder/import tests and existing video-path, staged workflow, calibration-state, frame-range and court-geometry/persistence regressions.

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:MPLBACKEND = 'Agg'
.venv/Scripts/python.exe -B -m unittest tests.test_notebook_story tests.test_video_paths tests.test_video_workflow tests.test_backend_walkthrough tests.test_backend_range_controls tests.test_court_utils.CourtGeometryTests tests.test_court_utils.CalibrationPersistenceTests -v
```

Checks completed:

- All 14 canonical notebooks pass JSON/schema validation; all 419 cells remain. The twelve renamed notebooks retain 381 cells, including 198 cells with saved outputs.
- Deep comparison against the original tracked notebooks permits only the explicitly mapped filename substitutions in source cells. Outputs, figures, execution metadata and all other fields match. Seven moves are byte-identical; the other five change eleven source cells only.
- The backend walkthrough and Colab notebook match their task-start SHA256 values exactly. Mode A/Mode B source and all backend algorithms are unchanged. Existing backend worktree edits remain the user's edits.
- All 83 local links in the two new Markdown guides resolve. Numbered navigation has exactly one canonical notebook per step and no second final notebook. Active Python notebook-path literals resolve.
- The v2 builder generated the numbered target in a temporary directory, matched the canonical cell sources and refused to overwrite an edited fixture. No real notebook was regenerated or executed by that builder check.
- The ten modified existing Python files differ only by notebook filename strings. All other 155 pre-existing Python sources under courtvision/tools/scripts/tests match task-start hashes. Required backend helpers import without opening a video or loading model weights.
- All 12,893 inventoried files under data/, outputs/, models/, archives/ and .cache/ retain their paths, sizes and modification timestamps. No media/model payload was read for this preservation check. The prior cleanup Markdown/CSV match their original byte hashes.
- git diff --check passes. Git reports its existing LF/CRLF conversion warnings; notebook line endings were not reformatted to silence those warnings.

The existing workflow tests execute selected prototype cells only against controlled synthetic fixtures. Tests otherwise use generated videos/mocks and, for one persistence check, the existing saved Court A calibration. No protected video was accessed, no full research notebook or training experiment was run, and no real-video end-to-end baseline was rerun. The scope of this validation is migration integrity and affected software behavior, not renewed model-accuracy measurement.

### Initial numbering Git status and change summary (historical)

Twelve verified filesystem renames are unstaged: Git status shows twelve old paths as D and twelve new paths as ?? because the real index is read-only. Content is present at every new path; these are not discarded notebooks. Sixteen existing reference/navigation files have 48 inserted and 33 removed text lines in the scoped Git diff. Four files were added for this task: notebooks/README.md, docs/COURTVISION_RESEARCH_STORYLINE.md, docs/COURTVISION_NOTEBOOK_RENAME_MANIFEST.csv and tests/test_notebook_story.py.

The pre-existing modified backend notebook and two untracked cleanup reports are preserved. No staging, commits or pushes were performed. No dataset, annotation, model/checkpoint, access policy or historical output was renamed or modified.

