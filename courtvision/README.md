# courtvision/

Shared Python package used by the notebooks, the dashboard (`app/`) and the live engine (`live-demo/`). Module paths are imported, pinned in manifests and copied into bundles, so **don't rename or move modules**. Each module's docstring says what it does.

| Area | Modules |
|---|---|
| **Detection and tracking** | `core.py` (YOLO11 adapter, ball / hoop trackers, geometric shot proposer), `retry.py`, `hoop_recovery.py` |
| **Live shot lifecycle** | `live_recovery.py` (shot windows, recovery tracker, the 3 s / +3 s waits), `room_inputs.py`, `room_tracking.py` (miniature-hoop mode) |
| **Made / missed models** | `trajectory_classifier.py` (Combined GRU, deployed), `trajectory_cnn.py` (1D CNN option), `video_classifier.py` (earlier image classifier), `models.py` + `features.py` + `pipeline.py` (first trajectory models) |
| **Evaluation and review** | `evaluation.py`, `scoring.py`, `review.py`, `practice_candidate.py` |
| **Pose** | `pose/`: data, baselines, deep models, MotionBERT, frozen scorers (`live.py` builds the posture cue), exports |
| **Court mapping** | `court_registration_v2/` (paint calibration, homography, floor tracking), `backend/` (court-mapping service), `court_utils.py`, `camera_alignment.py`, `player_mapping.py`, `player_identity.py`, `shooter_association.py`, `shot_chart.py` |
| **Court experiments (not deployed)** | `landmark_cnn.py`, `landmark_transfer.py`, `landmark_augmentation.py`, `landmark_annotations.py`, `mask_geometry.py`, `corner_identity.py`, `basic_detector.py` |
| **Uploads** | `uploads/`: storage, jobs, offline pipeline, profiles |
| **Video utilities** | `video_paths.py`, `video_rendering.py`, `video_workflow.py` |

For how these fit together, see [../docs/SYSTEM_OVERVIEW.md](../docs/SYSTEM_OVERVIEW.md).
