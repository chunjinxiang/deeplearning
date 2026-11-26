# data/

Small, committed records: labels, splits, manifests, provenance and result tables. Raw videos, model weights and caches stay local (`data/raw/` and `data/processed/` are git-ignored). Many files are referenced by SHA-256 elsewhere, so **don't edit or move them**. Add a new versioned folder instead.

| Folder | Contents |
|---|---|
| `custom_yolo/`, `detector_training_batch_v1/`, `detection_audit_v1/` | Detector frames we labelled (185 + 60) and the 44-frame audit |
| `fixed_camera/`, `annotations/`, `independent_test/` | Early shot labels for the practice recordings. `independent_test` is a historical name: that footage later became development data |
| `same_session_holdout_v1/`, `practice_mlp_test_v1/`, `practice_training_extension_v1/` | Shot labels for validation, test and the training extension from practice visit 1 |
| `trajectory_training_batch_v1/`, `trajectory_training_batch_v2/` | Additional practice shots for trajectory training: selection, reviewed labels and provenance |
| `new_visit_20261106/` | Visit 2: two synchronised iPhones, 88 labelled shots, frozen evaluation records |
| `trackid3x3_review/`, `trackid_outdoor_batch_v1/`, `trackid_outdoor_transfer_v1/`, `trackid3x3_drone_test/` | Public TrackID3x3 footage: our outcome labels, ball prompts and the Drone transfer test |
| `basketball51/`, `basketball51_trajectory_batch_v1/` | Basketball-51 manifest (game-grouped split) and a trajectory candidate batch |
| `public_practice_review/`, `public_tripod15_v1/` | Public practice clips and the 16-shot tripod check |
| `automatic_gru_pilot_v1/`, `automatic_gru_review_v1/`, `shooting_workflow_smoke_v1/` | Automatic-window pilots and the offline workflow smoke test |
| `live_development_replay_v1/`, `live_sparse_sampling_v1/` | Live-engine replays on the 44-shot recording, including `emitted_seconds` used for the latency numbers |
| `court_registration_v2/` | Court calibration batches and registries |
| `pose/` | Pose manifests, splits, frozen-model records, calibrations and results; see `pose/README.md` |
| `synthetic_shots/` | Early synthetic fixtures (not real performance) |
