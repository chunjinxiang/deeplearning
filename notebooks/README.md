# CourtVision Notebook Guide

For the current tool, open [13 - CourtVision Backend Integration Walkthrough](backend/13_CourtVision_Backend_Integration_Walkthrough.ipynb) and follow the [usage guide](../docs/COURTVISION_BACKEND_NOTEBOOK_WALKTHROUGH.md). For the research, follow the sequence below.

The numbers are a **suggested reading order**, not experiment timestamps or a Run All instruction. Historical notebooks can contain training, annotation and source-migration cells. Read their saved evidence first; deliberately reproduce only a suitable section with its original prerequisites and data permissions.

| Step | Notebook | What to learn |
|---|---|---|
| 01 | [Data Preparation and Model Diagnostics](archive/01_Data_Preparation_and_Model_Diagnostics.ipynb) | Feature inspection, synthetic diagnostics, frame extraction and detector preparation |
| 02 | [Detection Data and Threshold Experiments](archive/detection/02_Detection_Data_and_Threshold_Experiments.ipynb) | Detection audits, thresholds and adaptation comparisons |
| 03 | [YOLO Training and Adaptation](archive/detection/03_YOLO_Training_and_Adaptation.ipynb) | Original training and later adaptation as separate experiments |
| 04 | [Shot Tracking and Scoring Experiments](archive/scoring/04_Shot_Tracking_and_Scoring_Experiments.ipynb) | Scoring failures/retries and parallel learned-trajectory comparisons |
| 05 | [Geometric Scoring Evaluation](archive/scoring/05_Geometric_Scoring_Evaluation.ipynb) | Cached development replay versus a separate frozen same-session evaluation |
| 06 | [Shooting Analytics and Court Calibration](analytics/06_Shooting_Analytics_and_Court_Calibration.ipynb) | Descriptive shot statistics, mask preparation and manual homography |
| 07 | [Player-to-Court Mapping](analytics/07_Player_to_Court_Mapping.ipynb) | Source-specific calibration reuse and player-foot projection |
| 08 | [Court Segmentation CNN Experiments](analytics/08_Court_Segmentation_CNN_Experiments.ipynb) | Parallel automatic-calibration alternative; not deployed |
| 09 | [Court Keypoint CNN Experiments](analytics/09_Court_Keypoint_CNN_Experiments.ipynb) | Parallel keypoint alternative and outdoor transfer limitations |
| 10 | [Integration Diagnostics](integration/10_Integration_Diagnostics.ipynb) | Diagnostic companion to the earlier prototype |
| 11 | [Video-to-2D Shot Chart Prototype](integration/11_Video_to_2D_Shot_Chart_Prototype.ipynb) | Earlier Q1-Q15 metric-court workflow; distinct from the current backend |
| 12 | [Court Calibration and Homography Validation](court_registration/12_Court_Calibration_and_Homography_Validation.ipynb) | Annotation identity, review state and conditional geometry validation |
| 13 | [CourtVision Backend Integration Walkthrough](backend/13_CourtVision_Backend_Integration_Walkthrough.ipynb) | Current session-based tool: video, calibration, players, shots, chart and exports |

Steps 02-04 overlap historically. Steps 08-09 are alternative court models, not successive proven improvements. Step 10 supports step 11; step 12 was developed later than the initial integration prototype. The [research storyline](../docs/COURTVISION_RESEARCH_STORYLINE.md) records chronology and adoption decisions; [experiments and evaluation](../docs/COURTVISION_EXPERIMENTS_AND_EVALUATION.md) records quantitative findings and reproduction sources.

## Folder roles

| Folder | Purpose |
|---|---|
| `archive/` | Canonical historical research, steps 01-05; preserve as evidence |
| `analytics/` | Court/mapping foundations and parallel CNN experiments, steps 06-09 |
| `integration/` | Earlier prototype and diagnostics, steps 10-11; [separate instructions](integration/README.md) |
| `court_registration/` | Annotation and homography validation, step 12 |
| `backend/` | The single current integrated walkthrough, step 13 |
| `training/` | Separate teammate video-classifier track |

Directories remain stable where working-directory or checkpoint assumptions matter, including `analytics/yolo11n.pt`. The internal registration package retains its established import name; see [Court Registration and Homography](../courtvision/court_registration_v2/README.md).

## Parallel video-classifier track

[CourtVision Video Classifier Colab](training/CourtVision_Video_Classifier_Colab.ipynb) uses a frozen ResNet18 encoder with MLP and temporal-CNN heads. Its saved validation results are separate from backend accuracy, and its incomplete reserved-test log does not establish a final test score. Its ownership and original execution context are preserved; it is not another final backend notebook.

## Reading saved results

Four fitted points, saved widgets and successful exports do not establish geometric or shooting accuracy. The backend uses unitless paint coordinates and explicit calibration confirmation; its current geometry, failure and research-access safeguards remain applicable.

Notebook code, saved outputs, execution counts and metadata are preserved. Older names in historical outputs can be resolved through the [notebook rename manifest](../docs/COURTVISION_NOTEBOOK_RENAME_MANIFEST.csv). Review the [Frontend API](../docs/COURTVISION_FRONTEND_API.md) and [Shot Event integration contract](../docs/COURTVISION_SHOT_EVENT_INTEGRATION.md) for teammate integration, rather than treating a research notebook as an API contract.
