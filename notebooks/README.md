# notebooks/

Research notebooks. Open them with the matching kernel (`.venv-video` for shooting, `.venv-pose` for pose). Run the setup cell, and keep `RUN_EXPERIMENTS = False` to **view saved results without retraining**. Reproduction cells train or write caches, so don't *Run All* in reproduction mode.

| Notebook | Stream | Contents |
|---|---|---|
| `shot_01_data_and_eda.ipynb` | Shooting | Sources, labelling, class balance, public footage, visit-2 paired cameras |
| `shot_02_modelling.ipynb` | Shooting | Rule baseline → image classifiers → trajectory GRU; ablations; MLP / 1D CNN / GRU comparison |
| `shot_03_evaluation.ipynb` | Shooting | Frozen tests, visit-2 results, live-pipeline replay, sparse input |
| `shooting_presentation_20261126.ipynb` | Shooting | Presentation evidence; tables in `docs/presentation/shooting_20261126/` |
| `pose_01_data_and_eda.ipynb` | Pose | SPL and own-footage pose data, preprocessing, fault injection |
| `pose_02_modelling.ipynb` | Pose | Baselines → deep models → MotionBERT → upper-body scoring; course-techniques table (cell 3) |
| `pose_03_evaluation.ipynb` | Pose | Frozen final tests, deployment speed, outcome-from-pose test |
| `integration/recorded_pipeline_evaluation.ipynb` | Integration | Shooting + pose + court on the recorded session; live rehearsal audits |
| `integration/upload_workflow_evaluation.ipynb` | Integration | Upload workflow evaluation |

The numbers from these notebooks are summarised in [../docs/MODEL_DEVELOPMENT.md](../docs/MODEL_DEVELOPMENT.md). Older notebooks are kept unchanged in `../archive/notebooks/`.
