# Development archive

Historical notebooks and documents are retained, not deleted. All moved notebooks are byte-for-byte originals, including comments, execution counts and saved outputs. Their internal old-path references and descriptions are historical; use this index to find the current file. Do not Run All on these mixed historical workflows.

The six active notebooks live directly under `notebooks/`. The current shooting workflow imports the same model definitions as the application skeleton. This archive remains available for the original Colab workflow, YOLO development, full geometric history and one-time preparation/recovery cells.

## Original-to-current locations

| Previous location | Current archive location |
|---|---|
| `notebooks/archive/CourtVision_Early_Diagnostics.ipynb` | [CourtVision_Early_Diagnostics.ipynb](notebooks/CourtVision_Early_Diagnostics.ipynb) |
| `notebooks/archive/detection/CourtVision_Detection_Data_Experiments.ipynb` | [CourtVision_Detection_Data_Experiments.ipynb](notebooks/detection/CourtVision_Detection_Data_Experiments.ipynb) |
| `notebooks/archive/detection/CourtVision_YOLO_Training_History.ipynb` | [CourtVision_YOLO_Training_History.ipynb](notebooks/detection/CourtVision_YOLO_Training_History.ipynb) |
| `notebooks/archive/scoring/CourtVision_Geometric_Evaluation_History.ipynb` | [CourtVision_Geometric_Evaluation_History.ipynb](notebooks/scoring/CourtVision_Geometric_Evaluation_History.ipynb) |
| `notebooks/archive/scoring/CourtVision_Scoring_Tracking_Experiments.ipynb` | [CourtVision_Scoring_Tracking_Experiments.ipynb](notebooks/scoring/CourtVision_Scoring_Tracking_Experiments.ipynb) |
| `notebooks/training/CourtVision_Video_Classifier_Colab.ipynb` | [CourtVision_Video_Classifier_Colab.ipynb](notebooks/training/CourtVision_Video_Classifier_Colab.ipynb) |
| `archives/datasets/courtvision_grouped_train_val.zip` | [courtvision_grouped_train_val.zip](datasets/courtvision_grouped_train_val.zip) |
| `archives/documentation/Phase5_README.md` | [Phase5_README.md](documentation/Phase5_README.md) |
| `archives/documentation/Previous_Notebook_Guide.txt` | [Previous_Notebook_Guide.txt](documentation/Previous_Notebook_Guide.txt) |
| `archives/documentation/README_before_workflow_cleanup_2026-10-29.md` | [README_before_workflow_cleanup_2026-10-29.md](documentation/README_before_workflow_cleanup_2026-10-29.md) |
| `archives/unfinished_phase6_draft.zip` | [unfinished_phase6_draft.zip](unfinished_phase6_draft.zip) |

The README immediately before this change is in [documentation](documentation/README_before_six_notebooks_2026-10-30.md). A full pre-change recovery ZIP and preservation hashes are in the ignored `outputs/project_structure_backup_2026-10-30/` directory. Data, caches, model weights and configurations stayed at their existing paths.

## November 14 notebook housekeeping

The [former shooting milestone summaries](documentation/shooting_milestones_before_cleanup_20261114.md) are retained as historical notes. Active shooting notebooks keep their experiment cells and useful static outputs; their current introductions and summaries now cover the later GRU and live-replay work.
## Pose pilot notebooks

Earlier pose/form pilots, archived on 2026-10-30 when the pose work moved to `notebooks/pose_0*.ipynb` (plan: [docs/pose_plan.md](../docs/pose_plan.md)).

- [CourtVision_Pose_Consistency_SPL.ipynb](notebooks/pose/CourtVision_Pose_Consistency_SPL.ipynb): SPL autoencoder consistency pilot. It uses SPL 3D coordinates for P0001 and compares a joint-angle template + DTW baseline with small temporal conv autoencoders (angles, wrist channels, then direct coordinates). Training used the 2024-08-28 session, and the frozen model was evaluated on the 2025-12-18 session.
- [CourtVision_Pose_Stage1_Videos.ipynb](notebooks/pose/CourtVision_Pose_Stage1_Videos.ipynb): 10-shot own-video pose pilot. It covers manually annotated shot windows and shooter crops for the red and navy players, pretrained YOLO11 pose and geometric measurements.

| Previous location | Current location |
|---|---|
| `notebooks/pose/CourtVision_Pose_Consistency_SPL.ipynb` | `archive/notebooks/pose/CourtVision_Pose_Consistency_SPL.ipynb` |
| `notebooks/pose/CourtVision_Pose_Stage1_Videos.ipynb` | `archive/notebooks/pose/CourtVision_Pose_Stage1_Videos.ipynb` |
| `notebooks/pose/spl_source_manifest.json` | `data/pose/spl_source_manifest.json` |
| `notebooks/pose/spl_session_evaluation_plan.json` | `data/pose/spl_session_evaluation_plan.json` |
| `notebooks/pose/spl_session_evaluation_source.json` | `data/pose/spl_session_evaluation_source.json` |
| `notebooks/pose/stage1_shots.json` | `data/pose/stage1_shots.json` |

Unlike the notebooks above, these two are not byte-for-byte originals. Only their path constants were updated to the new locations. Saved outputs, execution counts, markdown and metadata are unchanged; their prose may still describe files as sitting "beside this notebook". The provenance JSON contents are unchanged, so their recorded hashes still match.
