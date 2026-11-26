# scripts/

Command-line scripts for preparation, validation and packaging. Each file's docstring says what it does. Run them from the repository root, e.g. `python scripts/<name>.py`.

| Group | Scripts |
|---|---|
| **Data preparation** | `prepare_basketball51.py`, `validate_basketball51.py`, `fetch_spl_data.py`, `prepare_live_sample_profile.py` |
| **Training helpers** | `train_video_classifier.py`, `colab_video.py`, `build_video_colab_bundle.py` (image classifier, Colab) |
| **Live dashboard validation** | `validate_dashboard_live.py`, `validate_live_*.py`, `validate_one_person_fallback.py`, `audit_live_*_browser.py` |
| **Upload workflow** | `validate_upload_workflow.py`, `run_upload_checks.py`, `audit_upload*.py`, `diagnose_upload_inputs.py`, `evaluate_long_upload.py`, `render_long_upload_review.py`, `check_upload_preservation.py`, `build_upload_evaluation.py`, `upload_long_clip_notebook.py` |
| **Shooting regressions** | `check_window_regression_44.py`, `compare_window_completion.py`, `window_completion_notebook.py`, `verify_hoop_recovery.py` |
| **Packaging** | `build_live_dashboard_bundle.py` (Mac/Windows dashboard ZIP) |
| **One-off experiments** | `experiments/`: room-mode (miniature hoop) replays and ablations, and the 24 Nov rehearsal audit (`experiments/live_rehearsal_20261124/README.md`) |

Validation scripts replay saved detections through the frozen models. They never train or replace weights.
