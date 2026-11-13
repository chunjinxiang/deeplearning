# CourtVision Research Storyline

CourtVision developed from basketball detection and shot-scoring experiments into a reusable video-to-court backend. The research asked three different questions: can the system observe people/ball/hoop, can it identify shot events/outcomes, and can image observations be mapped reliably onto a court? Success on one question does not validate the others.

The [01-13 notebook guide](../notebooks/README.md) provides the reading order. [Experiments and evaluation](COURTVISION_EXPERIMENTS_AND_EVALUATION.md) provides exact comparisons, split definitions, methods and reproduction sources. This document explains the sequence and what was adopted.

## Reading order and recorded chronology

The numbers are presentation order, not experiment timestamps. Git dates establish when work was recorded; they do not prove the execution date of every consolidated cell. Saved outputs are historical evidence, not a promise that every research notebook can Run All today.

| Steps | Development stage | Recorded evidence and timing |
|---|---|---|
| [01](../notebooks/archive/01_Data_Preparation_and_Model_Diagnostics.ipynb) | Data preparation and diagnostic foundations | `ce99324` and `88fad2f`, October 29: extracted/consolidated diagnostics. Medium confidence in chronological placement; some source is earlier material. |
| [02](../notebooks/archive/detection/02_Detection_Data_and_Threshold_Experiments.ipynb)-[03](../notebooks/archive/detection/03_YOLO_Training_and_Adaptation.ipynb) | Detector audits, training and adaptation | `0f06168`/`912ff8d`, October 27; `05a5c8c`/`fc601ff`, October 29. Two Colab histories were consolidated in `88fad2f`; packaging date is not an exact training timestamp. |
| [04](../notebooks/archive/scoring/04_Shot_Tracking_and_Scoring_Experiments.ipynb)-[05](../notebooks/archive/scoring/05_Geometric_Scoring_Evaluation.ipynb) | Scoring, failure analysis and frozen evaluation | Scoring history spans `3159697`, October 15, through October 20/27 changes; trajectory comparison `c703c4c` and frozen same-session evaluation `799acb2` were recorded October 29. |
| [06](../notebooks/analytics/06_Shooting_Analytics_and_Court_Calibration.ipynb)-[07](../notebooks/analytics/07_Player_to_Court_Mapping.ipynb) | Court analytics and manual player projection | `48e5d72`/`f05ace4`, October 30; masks/homography/player utilities `543bdd5`/`81ca7e5`/`da30c2d`, October 31. |
| [08](../notebooks/analytics/08_Court_Segmentation_CNN_Experiments.ipynb)-[09](../notebooks/analytics/09_Court_Keypoint_CNN_Experiments.ipynb) | Parallel automatic-calibration experiments | Segmentation `d8ba088` precedes keypoint baseline `217de65` on November 1; outdoor preparation/review/fine-tuning `68a2905`/`8086942`/`19913dc` followed. Earlier analytics ancestry does not prove the CNN existed on October 30. |
| [10](../notebooks/integration/10_Integration_Diagnostics.ipynb)-[11](../notebooks/integration/11_Video_to_2D_Shot_Chart_Prototype.ipynb) | Earlier integrated prototype and companion diagnostics | `81a2480`, November 1; `ec42816`/`3cd542a`/`a2b5d0e`, November 2. Diagnostics are a companion, not necessarily a predecessor. |
| [12](../notebooks/court_registration/12_Court_Calibration_and_Homography_Validation.ipynb) | Later annotation and homography validation | `9357c6a`, November 8, and `207d735`, November 9. This work came after the first integration prototype. |
| [13](../notebooks/backend/13_CourtVision_Backend_Integration_Walkthrough.ipynb) | Current integrated backend | User-video workflow `c923401`/`5258faa`, November 11; stability/multi-player changes `efdb9fb`/`1811dbf` and Shot Event integration `2e7ef6f`, November 13. |

The initial numbering was committed in `91c8cab` and final naming refinement in `053d288`. Those organization changes did not introduce new algorithms or new accuracy results. The [rename manifest](COURTVISION_NOTEBOOK_RENAME_MANIFEST.csv) preserves original, intermediate and canonical paths.

## Detection and scoring: observe failures before selecting a model

Step 01 contains feature/CSV inspection, synthetic trajectories, MLP/CNN smoke tests, YOLO previews, frame extraction and grouped preparation. It has no saved outputs and does not establish real-shot accuracy.

Steps 02-03 compare detector settings and adaptation with downstream outcomes. The 44-image practice audit and 60 added training images have different roles. Better detections did not uniformly improve complete shots: adapted results improved one practice comparison but regressed on earlier recordings. The original and adapted Colab sections remain separate experiments; neither is asserted to be the final backend's person checkpoint.

Step 04 preserves unsuccessful transfer, missed detections near the rim, retry logic, rebound/active-area/head filters, annotation review and learned-trajectory alternatives. The MLP/1D-CNN pilots used selected usable trajectories and source/session separation; their scores omit some labeled attempts and are not full-system accuracy. No deployed outcome model was replaced by those pilots.

Step 05 deliberately keeps two contexts: cached development replay and a later frozen same-session evaluation. Once footage informed tuning, it was development evidence. Same-session holdout is not unseen-court evaluation. The [optional hoop-crop protocol](hoop_recovery.md) records a separate recovery comparison and its cache/configuration requirements.

## Court geometry: manual foundations and parallel learned alternatives

Step 06 connects descriptive ground-truth shooting statistics with court drawing, reference inspection, CVAT mask conversion and manually fitted homography. Its 44 labeled attempts are statistics, not predictions. Four fitted correspondences can have a tiny residual even when the wrong physical markings were clicked. Historical metric assumptions and a calibration near 324 seconds cannot be applied to arbitrary camera views.

Step 07 demonstrates saved-calibration provenance checks, YOLO player previews and source-specific footpoint projection. Its 75 processed preview frames and 149 detections describe coverage, not player-location accuracy. Shared drawing and bottom-center projection concepts survived into later integration.

Steps 08-09 are **parallel alternatives** for automatic court initialization. Segmentation explored region masks, resize choices and contour-derived corners. Keypoint work explored visibility, heatmaps, physical A/B/C/D correspondence, grouped outdoor data and fine-tuning. Outdoor failures remained substantial, so neither method established reliable automatic paint-corner initialization.

Later isolated keypoint experiments used reviewed 54/5/4 and 66/5/4 image releases, random U-Net controls, conservative augmentation and ResNet18 transfer. These are separate runs from the earlier notebook CNN. Their [evaluation summary](COURTVISION_EXPERIMENTS_AND_EVALUATION.md), [failure diagnosis](court_landmark_cnn_diagnosis.md) and [transfer guide](court_landmark_transfer_learning.md) preserve the distinction. Improved error alone did not resolve landmark identity, visibility imbalance, limited independent courts or unknown physical dimensions.

## Integration and stricter geometry review

Steps 10-11 join selection, detection, identity, court alignment, hoop references, shot association and synchronized exports in a Q1-Q15 prototype. That workflow uses a nominal metric half court and full-video defaults. Its [own instructions](../notebooks/integration/README.md) must not be confused with the current backend's unitless coordinates and short default range.

Separate saved validations show eight automatic events and six supported shooter mappings on an IMG_3111 prefix. The canonical prototype's saved new-video run instead stops at Q9 for missing court coverage after processing 3,378 frames. Both records remain: an earlier successful prefix does not convert the later missing-calibration result into success. Detailed original event tables, thresholds, failed ranges and instructions are in the [prototype validation collection](../archives/documentation/research/Integration_Validation_Records.md).

Step 12 formalizes source identity, draft versus reviewed labels, physical end/side anchors, unknown venue dimensions and independent line/geometry checks. It blocks unsupported metric fitting; a one-basket view does not prove a single-basket venue. The canonical notebook has no saved outputs; separate executed copies retain the validation context. Its title describes a checking workflow, not a certified pilot result.

## The final selected pipeline

Step 13 is the current tool. It uses `CourtVisionService`, `LocalYoloDetector` and the guarded `RegistrationTracker` with manual four-corner preview/confirmation, conservative player association, causal temporal stabilization and explicit failure recovery.

Mode A retains the fixed reviewed IMG_3110 baseline. Mode B opens an authorized user video without adding it to a historical research whitelist. It starts with empty corners, retains source/protected-data checks, and does not fabricate a rights attestation. Source identity, resolution and frame bounds remain enforced.

Optional Shot Event import, the temporary automatic shot baseline and the standalone chart extend this workflow. A teammate can supply outcomes through the [integration contract](COURTVISION_SHOT_EVENT_INTEGRATION.md); this is not evidence that a learned Made/Missed model is deployed or accuracy-validated. The [Frontend API](COURTVISION_FRONTEND_API.md) remains the authoritative service/upload interface.

Court Registration and Homography is the user-facing term. The internal `court_registration_v2` package is retained because imports, research bundles and source hashes depend on it. The [package guide](../courtvision/court_registration_v2/README.md) identifies active modules versus retained research learners. Phase names, data paths and real schema/API versions keep their historical meaning.

## Separate teammate classifier track

The [Colab notebook](../notebooks/training/CourtVision_Video_Classifier_Colab.ipynb) uses a frozen ResNet18 visual encoder with MLP and temporal-CNN heads, training-only feature normalization and validation-selected checkpoints. Its saved validation means are 74.84% and 73.94% respectively. Its incomplete reserved-test extraction log is not a final test result.

This is shot-clip classification, separate from finding attempts, tracking players and mapping release locations. Recorded handoff work is `88fad2f`, October 29, and `abc8f37`, October 30. Teammate ownership, original paths and evaluation boundaries remain intact; no reserved footage is needed to read this story.

## What the evidence supports

The project demonstrates an integrated software workflow and documents why automatic court initialization and robust outcome classification remain unresolved. Mapping needs visible correctly identified corners, suitable geometry/video quality and passing tracking checks. Coordinates are local/unitless in the final backend; raw data and stabilized estimates remain separate. Failures, UNKNOWN outcomes and unsupported shooter locations remain explicit.

The evaluation document links precise methods, configurations and original records. Historical source snapshots, annotations, checkpoints, failure outputs and research gates remain in place. Reading or opening the final notebook does not authorize retraining or protected evaluation.
