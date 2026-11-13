# CourtVision Documentation

Start at the [project overview](../README.md) or [01-13 notebook guide](../notebooks/README.md). To use the current tool, open [13 - Backend Integration Walkthrough](../notebooks/backend/13_CourtVision_Backend_Integration_Walkthrough.ipynb).

| Document | Purpose |
|---|---|
| [Backend walkthrough](COURTVISION_BACKEND_NOTEBOOK_WALKTHROUGH.md) | Run the current notebook; select, calibrate, process and export |
| [Research storyline](COURTVISION_RESEARCH_STORYLINE.md) | Development chronology, alternatives and final design choices |
| [Experiments and evaluation](COURTVISION_EXPERIMENTS_AND_EVALUATION.md) | Actual splits, comparisons, results, limitations and reproduction evidence |
| [Frontend API](COURTVISION_FRONTEND_API.md) | Active upload/session/service and HTTP contracts |
| [Shot Event integration](COURTVISION_SHOT_EVENT_INTEGRATION.md) | Teammate model adapters, JSON import and standalone charts |

## Specialist research guides

- [Landmark annotation](court_landmark_annotation.md) and [registration schema](court_registration_v2/ANNOTATION_SCHEMA.md): distinct annotation workflows and physical-coordinate conventions.
- [Dataset preparation](court_landmark_training_preparation.md): release reproduction and the consumer contract used by the dataset builder.
- [Transfer learning](court_landmark_transfer_learning.md): architecture, frozen/fine-tuned comparison and the guide linked by its report builder.
- [CNN failure diagnosis](court_landmark_cnn_diagnosis.md): detailed transform, identity and visibility investigation linked by its original result bundle.
- [Hoop-crop recovery](hoop_recovery.md): optional retry/cache protocol referenced by the detection research notebook.

## Historical evidence and maintenance

Detailed [CNN experiment records](../archives/documentation/research/Court_Landmark_CNN_Records.md) and [prototype validation records](../archives/documentation/research/Integration_Validation_Records.md) retain the consolidated original methodology and results. Dated run reports under `outputs/` remain unchanged. Their historical instructions can differ from the current backend.

Older repository audits are separated in `archives/documentation/development/`; they are snapshots, not current operating instructions. The [notebook rename manifest](COURTVISION_NOTEBOOK_RENAME_MANIFEST.csv) and [documentation cleanup manifest](COURTVISION_DOCUMENTATION_CLEANUP_MANIFEST.csv) map old paths. The [cleanup report](COURTVISION_DOCUMENTATION_CLEANUP_REPORT.md) is a maintenance record, not required reading for the project.
