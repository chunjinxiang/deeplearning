# CourtVision Documentation

Start with the [notebook reading guide](../notebooks/README.md) for the research journey, or open [13 — CourtVision Backend Integration Walkthrough](../notebooks/backend/13_CourtVision_Backend_Integration_Walkthrough.ipynb) to use the integrated tool.

## Current system

| Guide | Purpose |
|---|---|
| [Backend walkthrough](COURTVISION_BACKEND_NOTEBOOK_WALKTHROUGH.md) | Local video selection, reference range, manual calibration, mapping, shots and export |
| [Frontend API](COURTVISION_FRONTEND_API.md) | Session/upload workflow and service contracts |
| [Shot Event integration](COURTVISION_SHOT_EVENT_INTEGRATION.md) | Imported outcomes, release locations, standalone charts and teammate handoff |
| [Court Registration and Homography](../courtvision/court_registration_v2/README.md) | Active geometry/tracker modules and retained internal import names |

The current system uses manual four-corner calibration and guarded homography tracking. CNN court experiments and learned video classifiers are separate research alternatives. An import API does not establish a deployed, accuracy-validated teammate Made/Missed model.

## Research and reproducibility

| Guide | Purpose |
|---|---|
| [Research storyline](COURTVISION_RESEARCH_STORYLINE.md) | Evidence, chronology, parallel alternatives and adoption boundaries |
| [Final naming review](COURTVISION_FINAL_NAMING_REVIEW.md) | Final canonical paths, retained names, migration checks and limitations |
| [Notebook rename manifest](COURTVISION_NOTEBOOK_RENAME_MANIFEST.csv) | Original, intermediate and current names with preservation hashes |
| [Court annotation schema](court_registration_v2/ANNOTATION_SCHEMA.md) | Physical feature identity, review requirements and genuine schema compatibility |
| [Landmark annotation guide](court_landmark_annotation.md) | Earlier dataset preparation and annotation tools |

## Historical records

The [repository cleanup audit](COURTVISION_REPOSITORY_CLEANUP_AUDIT.md), [cleanup inventory](COURTVISION_REPOSITORY_CLEANUP_INVENTORY.csv), [complete project audit](COURTVISION_COMPLETE_PROJECT_AUDIT.md), dated validation reports and files under `../archives/` describe their original snapshots. Resolve old notebook paths through the rename manifest. Original filenames, phase labels, metrics and recorded failures remain part of the evidence.

`data/court_registration_v2/`, `outputs/court_registration_v2/` and dated `backend_mvp_*` output paths are preserved research/runtime locations, not additional current notebook entrypoints. No dataset permission or training eligibility follows from renaming or opening a notebook.
