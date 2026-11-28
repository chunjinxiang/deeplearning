# CourtVision documentation index

Every Markdown file in the repository, grouped by what you need it for. Dated records below describe the repository as it was when they were written, so some mention old top-level paths (for example `requirements-*.txt` now lives in `requirements/`).

## Start here

| Document | Read it for |
|---|---|
| [../README.md](../README.md) | What CourtVision is, headline results, how to run it |
| [USER_GUIDE.md](USER_GUIDE.md) | **How to use the site**: Shooting analysis, Pose consultant, Court map, uploads, live camera, troubleshooting |
| [SYSTEM_OVERVIEW.md](SYSTEM_OVERVIEW.md) | Pipeline, the 32-step input, MotionBERT, homography, data, **code map** |
| [figures/architecture/courtvision_architecture.png](figures/architecture/courtvision_architecture.png) | **Architecture figure**: pipeline plus the three model stages with data shapes ([editable .pptx](figures/architecture/courtvision_architecture.pptx)) |
| [MODEL_DEVELOPMENT.md](MODEL_DEVELOPMENT.md) | **Every model we compared, and how each step improved**, with numbers and test scope |
| [LIVE_DEMO_LIMITATIONS.md](LIVE_DEMO_LIMITATIONS.md) | **Why results take ~3 s**, measured latency, and what to say about limitations |

## Running the product

| Document | Topic |
|---|---|
| [../app/README.md](../app/README.md) | Offline shooting workflow (`app/shooting`) |
| [../app/recorded/README.md](../app/recorded/README.md) | Recorded review: Shooting, Pose consultant and Court map pages |
| [../app/live/README.md](../app/live/README.md) | Live camera: shooter selection, posture feedback, room mode, court mode (dated change log) |
| [../app/uploads/README.md](../app/uploads/README.md) | Upload-a-video workflow |
| [COURT_CALIBRATION.md](COURT_CALIBRATION.md) | **Court calibration**: marking the key corners, checking them, mapped zone, troubleshooting (worked example) |
| [upload_workflow_handoff.md](upload_workflow_handoff.md) | Upload workflow validation and handoff |
| [../live-demo/README.md](../live-demo/README.md) | Standalone iPhone + Mac live page and portable bundle |
| [mac_demo_rehearsal.md](mac_demo_rehearsal.md) | Mac rehearsal checklist (also shipped as the bundle README) |
| [../tools/setup_demo_machine.md](../tools/setup_demo_machine.md) | Setting up a demo machine for the pose app |
| [../app/pose/README.md](../app/pose/README.md) | Standalone pose app: models, backends, exports, model cards |
| [../deploy/huggingface/README.md](../deploy/huggingface/README.md) | Hosted dashboard (Hugging Face Space card); deployment steps are in the main README under *Run on the cloud* |
| [../deploy/assets/ASSETS_README.txt](../deploy/assets/ASSETS_README.txt) | Unpacking the model-files download |
| [assignment/ProjectBriefing.pptx](assignment/ProjectBriefing.pptx) | Assignment brief |

## Folder guides

Each code and data folder has a short README saying what is in it and what not to move.

| Folder | Guide |
|---|---|
| `courtvision/` | [../courtvision/README.md](../courtvision/README.md): shared models and pipeline code, by stream |
| `scripts/` | [../scripts/README.md](../scripts/README.md): command-line scripts for preparation, validation and packaging |
| `tools/` | [../tools/README.md](../tools/README.md): labelling, asset setup, cloud export, figures |
| `tests/` | [../tests/README.md](../tests/README.md): Python and Node suites, and which need model files |
| `notebooks/` | [../notebooks/README.md](../notebooks/README.md): shooting, pose and integration notebooks, and how to view them without retraining |
| `data/` | [../data/README.md](../data/README.md): committed labels, splits and result records; [../data/pose/README.md](../data/pose/README.md) for pose data |
| `configs/` | [../configs/README.md](../configs/README.md): pipeline settings and frozen experiment manifests |

## Research and design records

| Document | Stream |
|---|---|
| [pose_report.md](pose_report.md) | Pose: final report with figures and progress-in-numbers charts |
| [pose_plan.md](pose_plan.md) | Pose: plan, pre-registered tests, every result and decision |
| [../integration/README.md](../integration/README.md) | Integration: recorded shooting + pose + court milestones |
| [hoop_recovery.md](hoop_recovery.md) | Shooting: optional hoop-crop ball recovery |
| [presentation/shooting_20261126/README.md](presentation/shooting_20261126/README.md) | Shooting: presentation evidence package (tables used in MODEL_DEVELOPMENT) |
| [presentation/shooting_20261126/window_completion_scope.md](presentation/shooting_20261126/window_completion_scope.md) | Shooting: bounded ending-window completion |
| [../scripts/experiments/live_rehearsal_20261124/README.md](../scripts/experiments/live_rehearsal_20261124/README.md) | Live: 24 Nov miniature-hoop rehearsal audit |
| [../third_party/motionbert/NOTICE.md](../third_party/motionbert/NOTICE.md) | MotionBERT licence notice |

The court-mapping research history (segmentation, keypoint CNNs, homography validation) lives on branch `feature/automatic-court-segmentation` (`docs/COURTVISION_EXPERIMENTS_AND_EVALUATION.md`, `docs/COURTVISION_RESEARCH_STORYLINE.md`). Its numbers are summarised in [MODEL_DEVELOPMENT.md §4](MODEL_DEVELOPMENT.md#4-court-mapping).

## Evidence records (`docs/data/`, `docs/upload_validation/`)

These are short, dated records of one check each: what was tested, the protocol, and the result files beside them. They are development evidence, not independent tests.

**Live miniature-hoop (room mode) development, 18–24 Nov**
- [room_settings_v1](data/room_settings_v1/README.md): room-setting delivery fix
- [room_tracking_recovery_v2](data/room_tracking_recovery_v2/README.md): room recovery evidence
- [room_input_profile_v1](data/room_input_profile_v1/README.md): miniature-hoop input profile
- [room_input_recovery_v2](data/room_input_recovery_v2/README.md): room CNN recovery v2
- [room_reflection_v3](data/room_reflection_v3/README.md): room CNN reflection averaging
- [room_observed_window_v4](data/room_observed_window_v4/README.md): fully observed short window
- [room_head_recovery_v1](data/room_head_recovery_v1/README.md): approach-only head recovery
- [room_basket_windows_v1](data/room_basket_windows_v1/README.md): basket windows and rim sensitivity
- [room_outcome_diagnosis_20261121](data/room_outcome_diagnosis_20261121/README.md): outcome diagnosis
- Rehearsal reviews:
  - [demo4](data/room_demo4_review_20261121/README.md)
  - [demo5](data/room_demo5_review/README.md)
  - [demo6](data/room_demo6_review/README.md)
  - [demo7](data/room_demo7_review/README.md)
  - [demo8](data/room_demo8_review/README.md)
  - [demo9](data/room_demo9_review/README.md)
  - [demo10 pose fix](data/demo10_pose_fix_v1/README.md)
  - [demo11 pose review](data/demo11_pose_review_v1/README.md)

**Live pose feedback**
- [live_select_v1](data/live_select_v1/README.md): shooter-selection continuity (pass criteria fixed before the run)
- [one_person_fallback_v1](data/one_person_fallback_v1/README.md): one-person fallback (failed; keep it off)

**Upload workflow**
- [window_completion_v1](upload_validation/window_completion_v1/README.md)
- [long_clip_v1](upload_validation/long_clip_v1/README.md) and its [findings](upload_validation/long_clip_v1/findings.md)
- [source_label_correction](upload_validation/source_label_correction.md)

## Figures

`docs/figures/` holds the figures used by the notebooks, READMEs and presentation. `figures/figures.json` and `figures/gifs/gifs.json` record each figure's data source.

## History

`../archive/` keeps earlier notebooks and READMEs unchanged. See [../archive/README.md](../archive/README.md). The root README before the 26 November reorganisation is [../archive/documentation/README_before_reorganisation_2026-11-26.md](../archive/documentation/README_before_reorganisation_2026-11-26.md).
