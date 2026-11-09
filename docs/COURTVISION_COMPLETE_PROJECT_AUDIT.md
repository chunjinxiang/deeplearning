# CourtVision complete project audit

Audit date: **10 November 2026**, Asia/Singapore. This is a source/artifact audit, not a new model evaluation or a fresh HTTP test.

## 1. Executive summary

**The working MVP uses manual initialization, guarded homography tracking and a local YOLO person detector. Running it does not train a model.** The detector is `notebooks/analytics/yolo11n.pt`. None of the earlier four-corner CNN, segmentation, KaliCalib or court-pose checkpoints supplies its calibration.

The CLI is `tools/run_backend_demo.py`; the HTTP factory is `courtvision.backend.http_api:create_app`. The saved successful run uses **IMG_3110.MOV, frames0–150 inclusive**, not the full recording:151 frame results,171 person observations,151 extrapolated mappings and20 unstable-projection rejections. Separate saved HTTP evidence records198 real TCP requests and28 passing checks, including invalid input, camera-cut rejection and reinitialization.

**No current notebook provides the complete latest backend workflow.** The15-step shot-chart notebook calls a different pipeline; the v2 ground-truth notebook handles static calibration review.

Open this existing result first:

`outputs/backend_mvp_20261110/demo/court_players_demo.mp4`

It shows camera and normalized local paint coordinates side by side. Successful projection is not proof of metric player-location accuracy.

Evidence: `tools/run_backend_demo.py:74–146`; `courtvision/backend/detection.py:41–70`; `courtvision/backend/service.py:106–139,187–270`; `courtvision/backend/processor.py:29–130`; `outputs/backend_mvp_20261110/demo/summary.json`; `outputs/backend_http_validation_20261110/summary.json`.

## 2. Root, scope and evidence rules

Project root:

`D:\SIT\SIT_Y2\TRI1\AAI-3001-CVandDL\AAI_PROJECT\deeplearning`

Paths are relative to this root unless explicitly absolute. The JSON supplies filenames, absolute paths, extension, size, purpose, classification, import/reference evidence and function locations.

Git HEAD: `0b6e5f7c3443c1c90065d20d05f81f7f35106299` (Backend MVP commit). Pre-existing untracked files: `tools/validate_backend_http.py` and `tools/report_backend_mapping_validation.py`; preserved.

- Source proves implemented behavior; imports prove static dependencies, not that every function executes.
- Configuration proves intent; saved histories, metrics, requests/results and checkpoint lineage support execution.
- Notebook execution counts alone do not prove current reproducibility. Saved text outputs are historical evidence; embedded images were not opened.
- A checkpoint on disk is not necessarily active. Four-point fit residual is not independent accuracy.
- **UNVERIFIED** means evidence is insufficient. No reference found does not prove a file is unused.
- No media, protected held-out image or checkpoint tensor was loaded during this audit. No training, inference, HTTP replay or expensive test was repeated. Licensing statements describe recorded evidence, not a new legal determination.
- Only these two audit documents were written.

The Markdown is the readable map; the JSON is the exhaustive file-level index. Important keys: `files`, `import_edges`, `call_sites`, `reference_evidence`, `video_mentions`, `video_reference_index`, `source_video_inventory`, `video_usage_matrix`, `dataset_releases`, `notebooks`, `models`, `experiments`, `v2_annotation_inventory`, `execution_evidence` and `environment`. Resolve file `reference_ids` into `reference_evidence`. `imported_by` lists importers; calls are static syntax, not a profiler trace.

| Inventory definition | Count |
| --- | --- |
| files at initial scan | 9411 |
| maintained notebooks | 13 |
| all notebook files including snapshots and external examples | 65 |
| unique available source video filenames | 18 |
| loose source video instances including duplicate | 14 |
| zip source video members | 5 |
| all loose video assets | 49 |
| derived or fixture videos | 35 |
| checkpoint files | 49 |
| reference only basketball51 clips | 10279 |

The18 available source recordings are13 loose filenames in `data/videos/` plus5 MOV members of `season2.zip`. IMG_3110 also has a duplicate copy in `data/court_mapping/`. The49 loose video assets include35 exports/proxies/fixtures. Basketball51 has10,279 additional referenced clip paths, not locally available videos. There are13 maintained notebooks and65 including backups, executed copies and external examples. The two audit documents themselves are omitted from the initial file count.

## 3. Relevant folder tree

```text
deeplearning/
├── courtvision/
│   ├── backend/                    CURRENT MVP
│   │   ├── __init__.py, contracts.py
│   │   ├── service.py, processor.py
│   │   └── detection.py, http_api.py
│   ├── court_registration_v2/
│   │   ├── core.py, half_court.py  annotation/template/static geometry
│   │   ├── video_tracking.py       CURRENT guarded tracker
│   │   ├── workflow_policy.py      exclusion policy
│   │   ├── gui.py, examples.py, suggestions.py
│   │   ├── propagation.py, court_plane_registration.py, registration_assistance.py
│   │   └── learning.py, phase4.py, memorization.py, augmentation.py
│   ├── video_paths.py              shared root-relative resolution
│   ├── core.py, shot_chart.py      selected helpers reused, legacy pipeline otherwise
│   ├── camera_alignment.py, player_mapping.py, player_identity.py
│   ├── shooter_association.py, video_workflow.py, video_rendering.py
│   ├── pipeline.py, scoring.py, basic_detector.py, hoop_recovery.py
│   └── landmark_*.py, mask_geometry.py, corner_identity.py, …
├── tools/
│   ├── run_backend_demo.py
│   ├── validate_backend_http.py, report_backend_mapping_validation.py
│   ├── annotate_court_geometry.py, annotate_court_landmarks.py
│   ├── court_registration_v2/      preparation/diagnostics/research runners
│   └── train/run/evaluate/report_* old landmark experiments
├── notebooks/
│   ├── analytics/                 4 older notebooks + yolo11n.pt
│   ├── integration/               15-step shot chart + diagnostics
│   ├── court_registration_v2/01_ground_truth_calibration.ipynb
│   ├── training/CourtVision_Video_Classifier_Colab.ipynb
│   └── archive/                   5 historical notebooks
├── data/
│   ├── videos/                    13 videos + season2.zip
│   ├── court_mapping/             old H, CVAT examples, duplicate IMG_3110
│   ├── court_registration_v2/
│   │   ├── annotations/, drafts/, history/, suggestions/, previews/
│   │   ├── batches/phase3a_20261108/
│   │   ├── batches/phase3b_new_videos_20261109/
│   │   ├── batches/phase3b_five_videos_20261109/
│   │   ├── batches/test1_plane_proposals_20261109/
│   │   └── manifests/, provenance/, templates/, workflow_policy.json
│   ├── court_landmarks/            original27 + separate14-image batch
│   ├── court_landmark_training/
│   │   ├── first_experiment_20261102/   frozen63
│   │   └── expanded75_20261108/         frozen75
│   ├── court_keypoints_external/, court_keypoints_outdoor/
│   ├── court_segmentation_external/, court_segmentation_processed/
│   └── basketball51/, custom_yolo/, fixed_camera/, trajectory_*/, …
├── models/court_keypoints/, models/court_segmentation/
├── configs/, scripts/, tests/
├── docs/COURTVISION_FRONTEND_API.md
├── outputs/
│   ├── backend_mvp_20261110/
│   ├── backend_http_validation_20261110/
│   ├── court_registration_v2/
│   ├── integration/, player_mapping/
│   ├── court_landmark_cnn/, court_landmark_diagnostics/
│   ├── court_*_audit_*/, pretrained_court_models_20261108/, …
│   └── new_basketball_dataset_preview/
└── requirements*.txt, README.md, .gitignore
```

Repetitive image/label/output leaves are individually indexed in JSON. Installed runtimes, site-packages, Git internals and bytecode are grouped/excluded. Notebook backups in `.cache/court_refactor/` are included. General diagrams/presentation material and archived third-party snapshots are not backend entrypoints.

## 4. Complete video/data usage

### 4.1 Available source recordings

Metadata below comes from saved container/decode audits, not a new full-file decode. Duration is frames/FPS where recorded. ZIP syntax `archive::member` does not denote a directly openable loose video path.

| Exact storage path | Bytes | Native size | FPS | Frames | Seconds | Court group / status |
| --- | --- | --- | --- | --- | --- | --- |
| `data/videos/all(angle2) (2).MOV` | 1629875723 | 1920x1080 | 29.999210 | 41766 | 1392.237 | local_court_recordings_unverified; historical/Court A roles below |
| `data/videos/all(angle2).MOV` | 2035485443 | 1920x1080 | 29.977101 | 52232 | 1742.397 | local_court_recordings_unverified; historical/Court A roles below |
| `data/videos/IMG_3110.MOV` | 1907796842 | 3840x2160 | 30.001842 | 17916 | 597.163 | local_court_recordings_unverified; historical/Court A roles below |
| `data/videos/IMG_3111.MOV` | 4715821656 | 3840x2160 | 30.001794 | 44311 | 1476.945 | local_court_recordings_unverified; historical/Court A roles below |
| `data/videos/justinjx(angle1).MOV` | 1146437940 | 1920x1080 | 29.975764 | 29560 | 986.13 | local_court_recordings_unverified; historical/Court A roles below |
| `data/videos/random(angle2).MOV` | 1287233623 | 1920x1080 | 29.975806 | 33143 | 1105.658 | local_court_recordings_unverified; historical/Court A roles below |
| `data/videos/random.MOV` | 144603276 | 1920x1080 | 29.975715 | 3703 | 123.533 | local_court_recordings_unverified; historical/Court A roles below |
| `data/videos/season2.zip::3ppl.MOV` | 69004089 | 1920x1080 | 29.975568 | 1779 | 59.348 | local_court_recordings_unverified; historical/Court A roles below |
| `data/videos/season2.zip::4ppl_part1.MOV` | 1990712575 | 1920x1080 | 29.975266 | 51809 | 1728.392 | local_court_recordings_unverified; historical/Court A roles below |
| `data/videos/season2.zip::4ppl_part2.MOV` | 1607164384 | 1920x1080 | 29.975253 | 41850 | 1396.152 | local_court_recordings_unverified; historical/Court A roles below |
| `data/videos/season2.zip::individual_justin_jx.MOV` | 1114327824 | 1920x1080 | 29.975252 | 29009 | 967.765 | local_court_recordings_unverified; historical/Court A roles below |
| `data/videos/season2.zip::individual_xc_jy.MOV` | 1271388489 | 1920x1080 | 29.975269 | 33089 | 1103.877 | local_court_recordings_unverified; historical/Court A roles below |
| `data/videos/video_test_5.mp4` | 33887200 | 960x540 | 29.970030 | 3378 | 112.713 | unverified_external_video_test_5; historical/Court A roles below |
| `data/videos/test1.mp4` | 16837667 | 3840x2160 | 29.970030 | 190 | 6.34 | provisional_pexels_5192155_court; train |
| `data/videos/test2.mp4` | 3258970 | 1280x720 | 23.976024 | 260 | 10.844 | provisional_mixkit_44444_court; quarantine |
| `data/videos/test3.mp4` | 111770716 | 3840x2160 | 59.940060 | 2140 | 35.702 | provisional_pexels_18397369_court; test |
| `data/videos/test4.mp4` | 4633968 | 1920x1056 | 30.000000 | 208 | 6.933 | provisional_pexels_10721054_court; excluded_by_user |
| `data/videos/test5.mp4` | 3631976 | 1920x1080 | 59.940060 | 259 | 4.321 | provisional_pexels_18884168_court; validation |

Evidence: `outputs/new_basketball_dataset_preview/video_metadata.json`; `outputs/court_registration_v2/phase3b_new_videos_20261109/video_metadata.json`; `data/court_registration_v2/batches/phase3b_five_videos_20261109/learning_registry.json`. Absolute paths and per-video provenance are in JSON `source_video_inventory`.

`data/court_mapping/IMG_3110.MOV` and `data/videos/IMG_3110.MOV` have the same recorded SHA256 `9d5cefded6059f305db22fc9f94e9ac706e7778f3e2efd6a6db5fa1c9dde12c2`. They are duplicate storage, not independent courts. Angle2/random/justinjx/season2 files remain distinct recordings grouped with Court A. The legacy alias `new_collection_same_physical_court` maps to `local_court_recordings_unverified`; that old group name remains despite later user confirmation. Same court does not mean identical camera geometry. Evidence: `outputs/court_registration_v2/phase3b_audit_20261109_001517/video_inventory.json#duplicate_video_sha256` and registry `groups`.

Stock URL filenames are aliases: Pexels5192155→test1; Mixkit44444→test2; Pexels18397369→test3; Pexels10721054→test4; Pexels18884168→test5.

### 4.2 Provenance and protected status

- **Court A:** user-attested self-recorded footage and private university diagnostic authorization; hashes and five reviewed inputs recorded in `data/court_registration_v2/provenance/court_a_user_attestation_20261109.json`. No public redistribution licence is inferred.
- **test1/test5:** latest recorded physical-independence review passes based on distinct fixed structures and source evidence, without invented addresses. ML training/evaluation usage remains **UNVERIFIED**. The review distinguishes scraping restrictions from individually downloaded content; private education alone is not permission. See `data/court_registration_v2/provenance/phase4b_source_review_20261109.json`.
- **test2:** quarantined; Mixkit AI-development authorization requirement recorded. Existing extracted drafts do not make it eligible.
- **test3:** protected provisional holdout. Prior selection preview is disclosed; it is not selection-untouched data. No content accessed in this audit.
- **test4:** `excluded_by_user`, reason “Grayscale source; excluded by project scope decision”. Retained files are not active model/annotation/propagation inputs.
- **test5:** NBA-style appearance is not verified NBA regulation geometry. Annotations retain unknown dimensions.
- **video_test_5.mp4 is different from test5.mp4.** The former belongs to old workflow/release evaluation.

Locked v2 selection:8 training (Court A five + test1 frames0/52/86),3 validation (test5 frames70/141/235). test1 frame137 and test5 frame0 are reviewed but explicitly excluded. The official multi-court run has not trained because usage gates remain unresolved. That does not block the permitted Court A backend demo.

### 4.3 Video usage matrix

Experiment IDs join Section5 and JSON `experiments` for model, loader, outputs and execution results. Frames are zero-based. Each role is separate; selected-but-blocked data is not reported as trained.

| Recording | Experiment | Role | Frames | Evidence | Status |
| --- | --- | --- | --- | --- | --- |
| IMG_3110.MOV | landmark_v1 | train | 0, 1885, 5280, 5657, 17160 | `data/court_landmark_training/first_experiment_20261102/splits/train.json` | confirmed_manifest_and_execution_metrics |
| IMG_3110.MOV | landmark_v2 | train | 0, 1885, 5280, 5657, 17160 | `data/court_landmark_training/first_experiment_20261102/splits/train.json` | confirmed_manifest_and_execution_metrics |
| IMG_3111.MOV | landmark_v1 | train | 0 | `data/court_landmark_training/first_experiment_20261102/splits/train.json` | confirmed_manifest_and_execution_metrics |
| IMG_3111.MOV | landmark_v2 | train | 0 | `data/court_landmark_training/first_experiment_20261102/splits/train.json` | confirmed_manifest_and_execution_metrics |
| video_test_5.mp4 | landmark_v1 | test | 0 | `data/court_landmark_training/first_experiment_20261102/splits/test.json` | confirmed_manifest_and_execution_metrics |
| video_test_5.mp4 | landmark_v2 | test | 0 | `data/court_landmark_training/first_experiment_20261102/splits/test.json` | confirmed_manifest_and_execution_metrics |
| IMG_3110.MOV | resnet18_transfer | train | 0, 1885, 5280, 5657, 17160 | `data/court_landmark_training/expanded75_20261108/splits/train.json` | confirmed_manifest_and_execution_metrics |
| IMG_3111.MOV | resnet18_transfer | train | 0 | `data/court_landmark_training/expanded75_20261108/splits/train.json` | confirmed_manifest_and_execution_metrics |
| all(angle2) (2).MOV | resnet18_transfer | train | 37588 | `data/court_landmark_training/expanded75_20261108/splits/train.json` | confirmed_manifest_and_execution_metrics |
| all(angle2).MOV | resnet18_transfer | train | 24026 | `data/court_landmark_training/expanded75_20261108/splits/train.json` | confirmed_manifest_and_execution_metrics |
| justinjx(angle1).MOV | resnet18_transfer | train | 12415, 28968 | `data/court_landmark_training/expanded75_20261108/splits/train.json` | confirmed_manifest_and_execution_metrics |
| random(angle2).MOV | resnet18_transfer | train | 1989 | `data/court_landmark_training/expanded75_20261108/splits/train.json` | confirmed_manifest_and_execution_metrics |
| random.MOV | resnet18_transfer | train | 666 | `data/court_landmark_training/expanded75_20261108/splits/train.json` | confirmed_manifest_and_execution_metrics |
| 3ppl.MOV | resnet18_transfer | train | 676, 960 | `data/court_landmark_training/expanded75_20261108/splits/train.json` | confirmed_manifest_and_execution_metrics |
| 4ppl_part1.MOV | resnet18_transfer | train | 50772 | `data/court_landmark_training/expanded75_20261108/splits/train.json` | confirmed_manifest_and_execution_metrics |
| 4ppl_part2.MOV | resnet18_transfer | train | 14229 | `data/court_landmark_training/expanded75_20261108/splits/train.json` | confirmed_manifest_and_execution_metrics |
| individual_justin_jx.MOV | resnet18_transfer | train | 13344, 26107 | `data/court_landmark_training/expanded75_20261108/splits/train.json` | confirmed_manifest_and_execution_metrics |
| video_test_5.mp4 | resnet18_transfer | test | 0 | `data/court_landmark_training/expanded75_20261108/splits/test.json` | split_configured_not_evaluated_in_transfer_run |
| IMG_3110.MOV | real_court_memorization | training | 0, 60, 150 | `outputs/court_registration_v2/real_court_memorization_20261109/training_manifest.json` | confirmed_saved_artifacts |
| IMG_3110.MOV | kalicalib_reproduction | pretrained_inference_and_independent_evaluation | 0, 60, 150 | `outputs/court_registration_v2/real_court_memorization_20261109/training_manifest.json` | confirmed_saved_artifacts |
| IMG_3110.MOV | court_a_aug_ON | training | 0, 60, 150 | `outputs/court_registration_v2/phase4b_evidence_and_diagnostic_20261109/court_a_augmented_diagnostic/manifest.json` | confirmed_saved_artifacts |
| IMG_3110.MOV | court_a_aug_OFF | training | 0, 60, 150 | `outputs/court_registration_v2/phase4b_evidence_and_diagnostic_20261109/court_a_augmented_diagnostic/manifest.json` | confirmed_saved_artifacts |
| all(angle2) (2).MOV | real_court_memorization | training | 37588 | `outputs/court_registration_v2/real_court_memorization_20261109/training_manifest.json` | confirmed_saved_artifacts |
| all(angle2) (2).MOV | kalicalib_reproduction | pretrained_inference_and_independent_evaluation | 37588 | `outputs/court_registration_v2/real_court_memorization_20261109/training_manifest.json` | confirmed_saved_artifacts |
| all(angle2) (2).MOV | court_a_aug_ON | training | 37588 | `outputs/court_registration_v2/phase4b_evidence_and_diagnostic_20261109/court_a_augmented_diagnostic/manifest.json` | confirmed_saved_artifacts |
| all(angle2) (2).MOV | court_a_aug_OFF | training | 37588 | `outputs/court_registration_v2/phase4b_evidence_and_diagnostic_20261109/court_a_augmented_diagnostic/manifest.json` | confirmed_saved_artifacts |
| random.MOV | real_court_memorization | training | 666 | `outputs/court_registration_v2/real_court_memorization_20261109/training_manifest.json` | confirmed_saved_artifacts |
| random.MOV | kalicalib_reproduction | pretrained_inference_and_independent_evaluation | 666 | `outputs/court_registration_v2/real_court_memorization_20261109/training_manifest.json` | confirmed_saved_artifacts |
| random.MOV | court_a_aug_ON | diagnostic_holdout | 666 | `outputs/court_registration_v2/phase4b_evidence_and_diagnostic_20261109/court_a_augmented_diagnostic/manifest.json` | confirmed_saved_artifacts |
| random.MOV | court_a_aug_OFF | diagnostic_holdout | 666 | `outputs/court_registration_v2/phase4b_evidence_and_diagnostic_20261109/court_a_augmented_diagnostic/manifest.json` | confirmed_saved_artifacts |
| random.MOV | player_masking | exploratory_inference_on_previously_inspected_holdout | 666 | `outputs/court_registration_v2/phase4b_player_masking_sensitivity_20261109/summary.json` | confirmed_saved_artifacts |
| random.MOV | top5_heatmaps | exploratory_inference_on_previously_inspected_holdout | 666 | `outputs/court_registration_v2/phase4b_top5_heatmap_analysis_20261109/analysis/summary.json` | confirmed_saved_artifacts |
| IMG_3110.MOV | automatic_continuous | inference/tracking/demo | 0–150 inclusive | `outputs/court_registration_v2/research_registration_baseline_20261109/automatic_video/summary.json` | confirmed_saved_artifacts |
| IMG_3110.MOV | manual_tracking | inference/tracking/demo | 0–150 inclusive | `outputs/court_registration_v2/research_registration_baseline_20261109/video_tracking/summary.json` | confirmed_saved_artifacts |
| IMG_3110.MOV | backend_demo | inference/tracking/demo | 0–150 inclusive | `outputs/backend_mvp_20261110/demo/summary.json` | confirmed_saved_artifacts |
| IMG_3110.MOV | backend_http | HTTP integration inference/tracking | 0–150 inclusive | `outputs/backend_http_validation_20261110/summary.json` | confirmed_saved_artifacts |
| IMG_3111.MOV | legacy_shot_identity | shot/person inference and mapping | 0–1799 inclusive | `outputs/integration/shooter_identity_validation/validation_summary.json` | confirmed_saved_artifacts |
| IMG_3110.MOV | official_8_3_preparation | train_selected_NOT_trained | 0 | `outputs/court_registration_v2/phase4b_selection_lock_20261109/selection_lock.json` | prepared_only_usage_gates_unmet |
| all(angle2) (2).MOV | official_8_3_preparation | train_selected_NOT_trained | 37588 | `outputs/court_registration_v2/phase4b_selection_lock_20261109/selection_lock.json` | prepared_only_usage_gates_unmet |
| IMG_3110.MOV | official_8_3_preparation | train_selected_NOT_trained | 60 | `outputs/court_registration_v2/phase4b_selection_lock_20261109/selection_lock.json` | prepared_only_usage_gates_unmet |
| IMG_3110.MOV | official_8_3_preparation | train_selected_NOT_trained | 150 | `outputs/court_registration_v2/phase4b_selection_lock_20261109/selection_lock.json` | prepared_only_usage_gates_unmet |
| random.MOV | official_8_3_preparation | train_selected_NOT_trained | 666 | `outputs/court_registration_v2/phase4b_selection_lock_20261109/selection_lock.json` | prepared_only_usage_gates_unmet |
| test1.mp4 | official_8_3_preparation | train_selected_NOT_trained | 0 | `outputs/court_registration_v2/phase4b_selection_lock_20261109/selection_lock.json` | prepared_only_usage_gates_unmet |
| test1.mp4 | official_8_3_preparation | train_selected_NOT_trained | 52 | `outputs/court_registration_v2/phase4b_selection_lock_20261109/selection_lock.json` | prepared_only_usage_gates_unmet |
| test1.mp4 | official_8_3_preparation | train_selected_NOT_trained | 86 | `outputs/court_registration_v2/phase4b_selection_lock_20261109/selection_lock.json` | prepared_only_usage_gates_unmet |
| test5.mp4 | official_8_3_preparation | validation_selected_NOT_trained | 70 | `outputs/court_registration_v2/phase4b_selection_lock_20261109/selection_lock.json` | prepared_only_usage_gates_unmet |
| test5.mp4 | official_8_3_preparation | validation_selected_NOT_trained | 141 | `outputs/court_registration_v2/phase4b_selection_lock_20261109/selection_lock.json` | prepared_only_usage_gates_unmet |
| test5.mp4 | official_8_3_preparation | validation_selected_NOT_trained | 235 | `outputs/court_registration_v2/phase4b_selection_lock_20261109/selection_lock.json` | prepared_only_usage_gates_unmet |
| IMG_3110.MOV | nolan_kalicalib_pretrained | pretrained_inference/evaluation | 0, 17160 | `outputs/pretrained_court_models_20261108/evaluation_protocol.json` | confirmed_saved_artifacts |
| IMG_3111.MOV | nolan_kalicalib_pretrained | pretrained_inference/evaluation | 0 | `outputs/pretrained_court_models_20261108/evaluation_protocol.json` | confirmed_saved_artifacts |
| all(angle2) (2).MOV | nolan_kalicalib_pretrained | pretrained_inference/evaluation | 37588 | `outputs/pretrained_court_models_20261108/evaluation_protocol.json` | confirmed_saved_artifacts |
| justinjx(angle1).MOV | nolan_kalicalib_pretrained | pretrained_inference/evaluation | 12415 | `outputs/pretrained_court_models_20261108/evaluation_protocol.json` | confirmed_saved_artifacts |
| random.MOV | nolan_kalicalib_pretrained | pretrained_inference/evaluation | 666 | `outputs/pretrained_court_models_20261108/evaluation_protocol.json` | confirmed_saved_artifacts |
| 3ppl.MOV | nolan_kalicalib_pretrained | pretrained_inference/evaluation | 960 | `outputs/pretrained_court_models_20261108/evaluation_protocol.json` | confirmed_saved_artifacts |
| 4ppl_part2.MOV | nolan_kalicalib_pretrained | pretrained_inference/evaluation | 14229 | `outputs/pretrained_court_models_20261108/evaluation_protocol.json` | confirmed_saved_artifacts |
| IMG_3110.MOV | yolo11_openhoop_pretrained | pretrained_inference/evaluation | 0, 17160 | `outputs/yolo11_court_feasibility_20261108/sample_manifest.json` | confirmed_saved_artifacts |
| IMG_3111.MOV | yolo11_openhoop_pretrained | pretrained_inference/evaluation | 0 | `outputs/yolo11_court_feasibility_20261108/sample_manifest.json` | confirmed_saved_artifacts |
| all(angle2) (2).MOV | yolo11_openhoop_pretrained | pretrained_inference/evaluation | 37588 | `outputs/yolo11_court_feasibility_20261108/sample_manifest.json` | confirmed_saved_artifacts |
| justinjx(angle1).MOV | yolo11_openhoop_pretrained | pretrained_inference/evaluation | 12415 | `outputs/yolo11_court_feasibility_20261108/sample_manifest.json` | confirmed_saved_artifacts |
| random.MOV | yolo11_openhoop_pretrained | pretrained_inference/evaluation | 666 | `outputs/yolo11_court_feasibility_20261108/sample_manifest.json` | confirmed_saved_artifacts |
| 3ppl.MOV | yolo11_openhoop_pretrained | pretrained_inference/evaluation | 960 | `outputs/yolo11_court_feasibility_20261108/sample_manifest.json` | confirmed_saved_artifacts |
| 4ppl_part2.MOV | yolo11_openhoop_pretrained | pretrained_inference/evaluation | 14229 | `outputs/yolo11_court_feasibility_20261108/sample_manifest.json` | confirmed_saved_artifacts |
| video_test_5.mp4 | yolo11_openhoop_pretrained | pretrained_inference/evaluation | 0 | `outputs/yolo11_court_feasibility_20261108/sample_manifest.json` | confirmed_saved_artifacts |
| all(angle2).MOV | yolo11_openhoop_pretrained | pretrained_inference/evaluation | 24026 | `outputs/yolo11_court_feasibility_20261108/sample_manifest.json` | confirmed_saved_artifacts |
| all(angle2) (2).MOV | new14_annotation_batch | annotation_source | 37588 | `data/court_landmarks/batches/new_recordings_20261108/manifest.json` | confirmed_saved_artifacts |
| all(angle2).MOV | new14_annotation_batch | annotation_source | 24026 | `data/court_landmarks/batches/new_recordings_20261108/manifest.json` | confirmed_saved_artifacts |
| justinjx(angle1).MOV | new14_annotation_batch | annotation_source | 12415, 28968 | `data/court_landmarks/batches/new_recordings_20261108/manifest.json` | confirmed_saved_artifacts |
| random(angle2).MOV | new14_annotation_batch | annotation_source | 1989 | `data/court_landmarks/batches/new_recordings_20261108/manifest.json` | confirmed_saved_artifacts |
| random.MOV | new14_annotation_batch | annotation_source | 666, 3628 | `data/court_landmarks/batches/new_recordings_20261108/manifest.json` | confirmed_saved_artifacts |
| 3ppl.MOV | new14_annotation_batch | annotation_source | 676, 960 | `data/court_landmarks/batches/new_recordings_20261108/manifest.json` | confirmed_saved_artifacts |
| 4ppl_part1.MOV | new14_annotation_batch | annotation_source | 50772 | `data/court_landmarks/batches/new_recordings_20261108/manifest.json` | confirmed_saved_artifacts |
| 4ppl_part2.MOV | new14_annotation_batch | annotation_source | 14229 | `data/court_landmarks/batches/new_recordings_20261108/manifest.json` | confirmed_saved_artifacts |
| individual_justin_jx.MOV | new14_annotation_batch | annotation_source | 13344, 26107 | `data/court_landmarks/batches/new_recordings_20261108/manifest.json` | confirmed_saved_artifacts |
| individual_xc_jy.MOV | new14_annotation_batch | annotation_source | 19191 | `data/court_landmarks/batches/new_recordings_20261108/manifest.json` | confirmed_saved_artifacts |
| all(angle2) (2).MOV | new_video_preview | preview_only | 7518, 14200, 20882, 25894, 37588 | `outputs/new_basketball_dataset_preview/frame_samples.json` | confirmed_saved_artifacts |
| all(angle2).MOV | new_video_preview | preview_only | 9402, 13580, 24026, 34472, 51186 | `outputs/new_basketball_dataset_preview/frame_samples.json` | confirmed_saved_artifacts |
| justinjx(angle1).MOV | new_video_preview | preview_only | 4138, 7685, 12415, 19509, 28968 | `outputs/new_basketball_dataset_preview/frame_samples.json` | confirmed_saved_artifacts |
| random(angle2).MOV | new_video_preview | preview_only | 1989, 12594, 19222, 23199, 31153 | `outputs/new_basketball_dataset_preview/frame_samples.json` | confirmed_saved_artifacts |
| random.MOV | new_video_preview | preview_only | 666, 963, 1703, 2739, 3628 | `outputs/new_basketball_dataset_preview/frame_samples.json` | confirmed_saved_artifacts |
| 3ppl.MOV | new_video_preview | preview_only | 320, 676, 960, 1102, 1742 | `outputs/new_basketball_dataset_preview/frame_samples.json` | confirmed_saved_artifacts |
| 4ppl_part1.MOV | new_video_preview | preview_only | 9325, 19687, 25904, 36266, 50772 | `outputs/new_basketball_dataset_preview/frame_samples.json` | confirmed_saved_artifacts |
| 4ppl_part2.MOV | new_video_preview | preview_only | 4185, 14229, 20924, 30968, 39338 | `outputs/new_basketball_dataset_preview/frame_samples.json` | confirmed_saved_artifacts |
| individual_justin_jx.MOV | new_video_preview | preview_only | 2901, 6382, 13344, 19145, 26107 | `outputs/new_basketball_dataset_preview/frame_samples.json` | confirmed_saved_artifacts |
| individual_xc_jy.MOV | new_video_preview | preview_only | 4632, 7279, 19191, 25809, 31103 | `outputs/new_basketball_dataset_preview/frame_samples.json` | confirmed_saved_artifacts |
| test1.mp4 | v2_multicourt_preparation | manual_annotation_and_propagation | 0, 52, 86, 137 | `data/court_registration_v2/batches/phase3b_five_videos_20261109/learning_registry.json` | prepared_only; not_model_training |
| test2.mp4 | v2_multicourt_preparation | quarantined | 0, 71, 141, 212 | `data/court_registration_v2/batches/phase3b_five_videos_20261109/learning_registry.json` | prepared_only; not_model_training |
| test3.mp4 | v2_multicourt_preparation | protected_provisional_holdout | none used/extracted | `data/court_registration_v2/batches/phase3b_five_videos_20261109/learning_registry.json` | prepared_only; not_model_training |
| test4.mp4 | v2_multicourt_preparation | excluded_by_user | 0, 113, 188 | `data/court_registration_v2/batches/phase3b_five_videos_20261109/learning_registry.json` | prepared_only; not_model_training |
| test5.mp4 | v2_multicourt_preparation | manual_annotation_provisional_validation | 0, 70, 141, 235 | `data/court_registration_v2/batches/phase3b_five_videos_20261109/learning_registry.json` | prepared_only; not_model_training |

Other connections: the old IMG_3110 static calibration records **324 seconds**, despite historical `323s` filenames; IMG_3111 records240 seconds. Neither is the v2 frame0 anchor. Phase3A same-recording proposals to IMG_3110 frames60/150 became reviewed annotations. all(angle2)(2)37588/random666 were independent manual drafts. Later consecutive-frame tracking is a separate experiment. test1 frame52 propagation accepted2/17 features;86/137 failed checks. Subsequent reviewed coordinates are human work, not successful automatic transfer.

Referenced historical videos **absent locally** include `3pthrows_indoors_ground_1.mp4`, `practice_session_01_camera_a.MOV`, `practice_session_01_camera_a_first_330s.mov`, `practice_session_01_camera_a_training_360_540_cfr30.mp4`, `practice_session_01_camera_a_holdout_1020_1200_cfr30.mp4`, `practice_session_02_camera_A.MOV`, `practice_session_02_camera_a_first_180s_cfr30.mp4` and `practice_session_02_camera_b.mp4`. Evidence: `configs/scoring_candidate_v1_manifest.json`; `configs/hoop_crop_candidate_v1.json`; `data/custom_yolo/frame_metadata.csv`; `data/detector_training_batch_v1/frame_manifest.csv`; archived detection/scoring notebooks. Subclip names alone do not prove completed training. Exact textual references are retained in JSON.

`my_basketball_video.mp4`, `your_video.mp4`, `game.mp4`, `missing.mp4` and fixture names are examples or test inputs where source identifies them, not extra physical courts. Broad regex references may contain prose; they are not all genuine missing files. `data/basketball51/manifest.csv` contains10,279 exact clip paths/groups/splits, preserved in JSON `reference_only_video_collections`; none is currently a local video file.

### 4.4 Other datasets

| Collection | Count/scope | Meaning | Evidence |
| --- | --- | --- | --- |
| data/court_keypoints_external/court-detection.v11i.coco.zip | 1,155 images;33 keypoint names | External COCO; use explicit schema mapping, never assume numeric IDs equal physical v2 identities. | data/court_landmark_training/first_experiment_20261102/mapping_evidence.json |
| data/court_segmentation_external/court segmentation.v1i.coco-segmentation.zip | 1,294=903/255/136 | Broadcast segmentation, regions not four-point labels. | outputs/court_segmentation_audit_20261108/archives.json#broadcast_v1 |
| data/court_segmentation_external/Basketball_Court_Segmentation.v2i.coco-segmentation.zip | 631=555/50/26 | Mixed courts; source/augmentation overlap must be considered. | outputs/court_segmentation_audit_20261108/archives.json#mixed_v2 |
| data/court_segmentation_processed/ | train/valid/test masks | Derived three-channel masks; original images remain in archive. Audit flags duplicates/ambiguous masks. | outputs/court_segmentation_audit_20261108/REPORT.html |
| data/court_mapping/court_segmentation_pilot/; data/court_mapping/court_segmentation_IMG3110_323s/ | 2 local CVAT examples | Explicit lines, not filled-paint or automatically verified corner labels. | outputs/court_segmentation_audit_20261108/local_masks.json |
| data/court_keypoints_outdoor/ | candidates/train/valid/test/baseline | Older curated photos and candidate-ID labels. | notebooks/analytics/CourtVision_Court_Keypoint_Detection.ipynb cells47–54 |
| data/court_landmarks/ | 27 original annotations | A/B/C/D labels; source sampling manifests retained. | data/court_landmarks/validation.json |
| data/court_landmarks/batches/new_recordings_20261108/ | 14 reviewed;12 promoted to expanded75 | Same physical court, multiple recordings. | data/court_landmark_training/expanded75_20261108/freeze.json |
| data/court_landmark_training/first_experiment_20261102/ | 63=54/5/4 | V1/V2; only2 test images have coordinate targets. | splits/*.json |
| data/court_landmark_training/expanded75_20261108/ | 75=66/5/4 | Old transfer dataset, not the v2 official8/3 bundle. | splits/*.json |
| data/court_registration_v2/ | schema2 geometry/provenance/templates | Reviewed geometry plus drafts/history; unknown standards supported. | outputs/court_registration_v2/phase4b_selection_lock_20261109/selection_lock.json |
| data/basketball51/; data/raw/; data/processed/ | clip metadata/preprocessing references | Teammate outcome-classifier scope; raw clip payload absent. | data/basketball51/manifest.csv |
| data/custom_yolo/; data/detector_training_batch_v1/; data/detection_audit_v1/ | legacy detector labels/manifests | Person/ball/hoop detection work, not active court registration. | notebooks/archive/detection/ |
| data/trajectory_training_batch_v1/; data/trajectory_training_batch_v2/; data/synthetic_shots/; data/same_session_holdout_v1/; data/independent_test/ | shot/trajectory collections | Teammate/legacy scoring, preserved without evaluation. | notebooks/archive/scoring/CourtVision_Scoring_Tracking_Experiments.ipynb |

| Frozen old release | Split | Images | Recorded-video frames | Other/external |
| --- | --- | --- | --- | --- |
| data/court_landmark_training/first_experiment_20261102 | train | 54 | 6 | 48 |
| data/court_landmark_training/first_experiment_20261102 | validation | 5 | 0 | 5 |
| data/court_landmark_training/first_experiment_20261102 | test | 4 | 1 | 3 |
| data/court_landmark_training/expanded75_20261108 | train | 66 | 18 | 48 |
| data/court_landmark_training/expanded75_20261108 | validation | 5 | 0 | 5 |
| data/court_landmark_training/expanded75_20261108 | test | 4 | 1 | 3 |

Both old five-image validation splits are external, not Court A. Expanded training contains18 recorded-video frames and48other/external images. Exact paths/groups/labels are in JSON `dataset_releases`. External source groups do not prove independent venue identity. Saved overlap audits: `outputs/resnet18_split_diagnosis_20261108/split_leakage.json` and `outputs/court_segmentation_audit_20261108/exact_pixel_duplicates.json` / `near_duplicate_candidates.json`. No full downloaded APIDIS video/image collection was found in the project inventory; research references are not a downloaded dataset.

## 5. Experiment history

**Training** updates weights; **inference** applies saved weights; **evaluation** compares predictions with evidence; **tracking** propagates state; **demo** renders output. Dates in output names are run labels, not necessarily UTC dates. Configuration is not proof of execution.

| Experiment / output directory | Entrypoint | Architecture / optimizer evidence | Inputs and configuration | Result / execution evidence |
| --- | --- | --- | --- | --- |
| legacy_8paint_notebook<br>`models/court_keypoints` | `notebooks/analytics/CourtVision_Court_Keypoint_Detection.ipynb` | ImageNet ResNet18 CourtKeypointNet, 8 heatmaps<br>Optimizer: updates confirmed in saved cells; exact step count not independently audited | <br>10 epochs AdamW lr=1e-4; 320 px input/160 heatmaps; external split/augmentation leakage caveats | Saved cell 17: 73 test images, 286 keypoints, 1.94 px and PCK@10 px=100% on resized image grid; not native-pixel PCK@5% or independent court proof. cells 16/50 contain training logs.<br>`notebooks/analytics/CourtVision_Court_Keypoint_Detection.ipynb#cells16-17` |
| legacy_outdoor_4paint_notebook<br>`models/court_keypoints` | `notebooks/analytics/CourtVision_Court_Keypoint_Detection.ipynb` | Transfer from 8paint to 4paint head<br>Optimizer: updates confirmed in saved cell50 | <br>20 max epochs, patience5, AdamW1e-4; head fine-tuning | 13 train, 3 validation candidates; saved own-court comparison 1595.44 px mean error. Not backend.<br>`notebooks/analytics/CourtVision_Court_Keypoint_Detection.ipynb#cells47-54` |
| legacy_deeplab_segmentation<br>`models/court_segmentation` | `notebooks/analytics/CourtVision_Court_Segmentation_CNN.ipynb` | DeepLabV3 MobileNetV3Large, three mask channels<br>Optimizer: UNVERIFIED | <br>Configured 5 epochs at384 input; current training completion history unavailable | Checkpoint exists. Saved cell13 skips training and reports missing history CSV; do NOT infer optimizer steps in this saved execution. Cell14 recorded court/paint/three-point-region IoU .9121/.2855/.8620.<br>`notebooks/analytics/CourtVision_Court_Segmentation_CNN.ipynb#cells11-14` |
| landmark_v1<br>`outputs/court_landmark_cnn/first_20261102` | `tools/train_court_landmarks.py` | LandmarkUNet + visibility head<br>Optimizer: updates confirmed; exact count not asserted | `data/court_landmark_training/first_experiment_20261102/manifest.json`<br>{'seed': 20261102, 'input_size': 192, 'base_channels': 12, 'sigma': 1.75, 'batch_size': 6, 'epochs': 60, 'patience': 12, 'min_delta': 0.0001, 'learning_rate': 0.001, 'weight_decay': 0.0001, 'visibility_loss_weight': 0.25, 'visibility_threshold': 0.5, 'max_negative_weight': 10.0, 'cpu_threads': 4} | 54/5/4; train/validation/test PCK@5%=80.37/10/12.5%; only 8 coordinate test points on 2 images.<br>`outputs/court_landmark_cnn/first_20261102/selection.json`<br>`outputs/court_landmark_cnn/first_20261102/test_metrics.json` |
| v1_diagnosis_overfit<br>`outputs/court_landmark_diagnostics/first_20261103` | `tools/diagnose_court_landmark_cnn.py` | Same small U-Net<br>Optimizer: small sanity training; see sanity.json | `data/court_landmark_training/first_experiment_20261102/manifest.json`<br>No training / saved protocol | Coordinate pipeline/small-image overfit passed; generalization and visibility supervision poor.<br>`outputs/court_landmark_diagnostics/first_20261103/sanity.json` |
| landmark_v2<br>`outputs/court_landmark_cnn/v2_20261103` | `tools/run_court_landmark_v2.py` | Same LandmarkUNet; three augmentation seeds plus matched controls<br>Optimizer: updates confirmed; per-run history files | `data/court_landmark_training/first_experiment_20261102/manifest.json`<br>{'seed': 20261102, 'input_size': 192, 'base_channels': 12, 'sigma': 1.75, 'batch_size': 6, 'epochs': 60, 'patience': 12, 'min_delta': 0.0001, 'learning_rate': 0.001, 'weight_decay': 0.0001, 'visibility_loss_weight': 0.25, 'visibility_threshold': 0.5, 'max_negative_weight': 10.0, 'cpu_threads': 4, 'augmentation': {'translation_fraction': 0.05, 'scale_min': 0.9, 'scale_max': 1.1}} | Selected seed20261103: val20% PCK@5%, NME.1944; test0%, NME.3183. Validation improvement alone did not establish useful generalization.<br>`outputs/court_landmark_cnn/v2_20261103/comparison_summary.json` |
| resnet18_transfer<br>`outputs/court_landmark_cnn/resnet18_transfer_20261108` | `tools/run_court_landmark_transfer.py` | ImageNet ResNet18 + spatial decoder; frozen 3 seeds, layer4 fine-tune, 3 matched U-Net controls<br>Optimizer: updates confirmed; per-run histories | `data/court_landmark_training/expanded75_20261108/manifest.json`<br>{'seeds': [20261108, 20261109, 20261110], 'input_size': 192, 'base_channels': 12, 'decoder_channels': 16, 'sigma': 1.75, 'batch_size': 6, 'epochs': 60, 'patience': 12, 'min_delta': 0.0001, 'learning_rate': 0.001, 'weight_decay': 0.0001, 'visibility_loss_weight': 0.25, 'visibility_threshold': 0.5, 'max_negative_weight': 10.0, 'cpu_threads': 4, 'augmentation': 'none for both models; isolate architecture/pretraining comparison', 'normalization': 'ImageNet RGB mean/std for both models', 'selection_metric': 'minimum validation diagonal NME; PCK reported separately', 'test_policy': 'No test prediction or metric computation in this experiment', 'fine_tuning': {'trigger': 'Frozen ResNet mean validation NME beats U-Net by >=0.005 and wins >=2 of 3 paired seeds', 'minimum_mean_nme_improvement': 0.005, 'minimum_paired_wins': 2, 'epochs': 12, 'patience': 5, 'decoder_learning_rate': 0.0001, 'layer4_learning_rate': 1e-05, 'batchnorm_running_statistics': 'frozen, including layer4'}} | 66/5/4 manifest; training/validation only in this experiment. Selected val NME .13807, PCK5 .20; U-Net control NME .18199 PCK5 .05.<br>`outputs/court_landmark_cnn/resnet18_transfer_20261108/comparison_summary.json` |
| resnet18_spatial_diagnosis<br>`outputs/court_landmark_cnn/resnet18_spatial_diagnosis_20261108` | `tools/diagnose_landmark_spatial_localization.py` | Frozen and selected fine-tuned ResNet18<br>Optimizer: 0 | `data/court_landmark_training/expanded75_20261108/splits/validation.json`<br>No training / saved protocol | Five validation heatmaps, decoder resolution and A/C identity/collapse audit; no new training.<br> |
| resnet18_split_diagnosis<br>`outputs/resnet18_split_diagnosis_20261108` | `outputs/resnet18_split_diagnosis_20261108/evaluate.py` | Selected transfer ResNet18<br>Optimizer: 0 | `outputs/resnet18_split_diagnosis_20261108/exact_image_inventory.json`<br>No training / saved protocol | Train149.80 px/PCK5 .5077, validation124.97 px/.20; two unused same-court near-duplicate frames180.14 px/.625. No complete four-corner success; exact manifest preserved.<br>`outputs/resnet18_split_diagnosis_20261108/group_metrics.json` |
| mask_geometry<br>`outputs/court_mask_geometry_benchmark_20261108` | `tools/benchmark_court_mask_geometry.py` | OpenCV ground-truth-mask geometry, no CNN<br>Optimizer: 0 | `outputs/court_mask_geometry_benchmark_20261108/benchmark_manifest.json`<br>No training / saved protocol | 19 examples, oracle/human-orientation geometry can succeed; arbitrary vertex order fails identity.<br>`outputs/court_mask_geometry_benchmark_20261108/summary.json` |
| automatic_corner_identity<br>`outputs/court_corner_identity_20261108` | `tools/run_court_corner_identity.py` | Mask geometry + contextual identity, no CNN training<br>Optimizer: 0 | <br>No training / saved protocol | Oracle binary PCK5=1 and full11/11; automatic binary returned no named visible points (abstention). Oracle is not automatic performance.<br>`outputs/court_corner_identity_20261108/summary.json` |
| nolan_kalicalib_pretrained<br>`outputs/pretrained_court_models_20261108` | `tools/evaluate_pretrained_court_models.py` | Nolan court YOLO keypoints and KaliCalib<br>Optimizer: 0 | `outputs/pretrained_court_models_20261108/evaluation_protocol.json`<br>No training / saved protocol | 8 personal images; Nolan1 detected court,0 selected basket,0/29 matched named landmarks; schema/orientation abstention, not fabricated matches.<br>`outputs/pretrained_court_models_20261108/metrics.json` |
| yolo11_openhoop_pretrained<br>`outputs/yolo11_court_feasibility_20261108` | `outputs/yolo11_court_feasibility_20261108/run_local_inference.py` | 48-keypoint YOLO11n Pose and OpenHoop MobileNetV4 court checkpoint<br>Optimizer: 0 | `outputs/yolo11_court_feasibility_20261108/sample_manifest.json`<br>No training / saved protocol | 10 local images +5 old validation +4 publisher controls; local both0/37 mapped targets/10 identity abstentions. No automatic four-corner calibration.<br>`outputs/yolo11_court_feasibility_20261108/metrics.json` |
| roboflow_access<br>`outputs/roboflow_v22_access_check_20261108` | `outputs/roboflow_v22_access_check_20261108` | Basketball-v22 checkpoint access investigation<br>Optimizer: 0 | <br>No training / saved protocol | No accessible basketball-trained checkpoint/inference result established; generic COCO pose is not this model.<br> |
| phase4_preflight<br>`outputs/court_registration_v2/phase4_diagnostic_preflight_20261109` | `tools/court_registration_v2/diagnose_phase4_preflight.py` | ImageNet ResNet18 multiscale four heatmaps<br>Optimizer: 0 | <br>No training / saved protocol | Forward/backward gradient checks only; no optimizer steps. Official gates retained.<br> |
| synthetic_memorization<br>`outputs/court_registration_v2/memorization_diagnostic_20261109_verified` | `tools/court_registration_v2/run_memorization_diagnostic.py` | ImageNet ResNet18 frozen + multiscale decoder<br>Optimizer: 50 | <br>No training / saved protocol | 2 synthetic images PASS,2.093 px/PCK1=1/PCK5=1; initial separate50-step attempt had checkpoint-metadata reload failure;100 session optimizer steps across attempts.<br>`outputs/court_registration_v2/memorization_diagnostic_20261109_verified/summary.json` |
| real_court_memorization<br>`outputs/court_registration_v2/real_court_memorization_20261109` | `tools/court_registration_v2/run_court_a_memorization.py` | ImageNet ResNet18 frozen + same multiscale decoder<br>Optimizer: 130 | `outputs/court_registration_v2/real_court_memorization_20261109/training_manifest.json`<br>seed42,384 input,16 decoder channels, no augmentation; exact configuration.json | 1/2/5 images:60+30+40 steps; selected errors8.754/8.618/6.957 px, all PCK1/PCK5=1. Continuing stages; training-only memorization.<br>`outputs/court_registration_v2/real_court_memorization_20261109/summary.json` |
| official_8_3_preparation<br>`outputs/court_registration_v2/phase4b_selection_lock_20261109` | `tools/court_registration_v2/prepare_phase4_baseline.py` | Planned ImageNet ResNet18 multiscale<br>Optimizer: 0 | `outputs/court_registration_v2/phase4b_selection_lock_20261109/selection_lock.json`<br>No training / saved protocol | Locked8 train/3 validation. Geometry/masks/mechanics passed; test1/test5 ML usage unverified; official training did not run.<br>`data/court_registration_v2/provenance/phase4b_source_review_20261109.json` |
| court_a_aug_ON<br>`outputs/court_registration_v2/phase4b_evidence_and_diagnostic_20261109/court_a_augmented_diagnostic` | `tools/court_registration_v2/run_court_a_augmented_holdout.py` | ImageNet ResNet18 frozen + multiscale heatmap decoder<br>Optimizer: 80 | `outputs/court_registration_v2/phase4b_evidence_and_diagnostic_20261109/court_a_augmented_diagnostic/manifest.json`<br>Matched seed42,384 input,batch2,40 epochs,AdamW1e-3 wd1e-4; lowest deterministic train loss; augmentation ON | Training-only selected epoch40. Train15.853 px; random666 holdout452.097 px/NME.20523/PCK1&5=0. Holdout was used earlier in memorization; not unbiased testing.<br>`outputs/court_registration_v2/phase4b_no_augmentation_control_20261109/comparison/comparison.json` |
| court_a_aug_OFF<br>`outputs/court_registration_v2/phase4b_no_augmentation_control_20261109/no_augmentation` | `tools/court_registration_v2/run_court_a_augmented_holdout.py` | ImageNet ResNet18 frozen + multiscale heatmap decoder<br>Optimizer: 80 | `outputs/court_registration_v2/phase4b_evidence_and_diagnostic_20261109/court_a_augmented_diagnostic/manifest.json`<br>Matched seed42,384 input,batch2,40 epochs,AdamW1e-3 wd1e-4; lowest deterministic train loss; augmentation OFF | Training-only selected epoch40. Train8.490 px; random666 holdout333.705 px/NME.15148/PCK1&5=0. Holdout was used earlier in memorization; not unbiased testing.<br>`outputs/court_registration_v2/phase4b_no_augmentation_control_20261109/comparison/comparison.json` |
| player_masking<br>`outputs/court_registration_v2/phase4b_player_masking_sensitivity_20261109` | `tools/court_registration_v2/run_player_masking_sensitivity.py` | Frozen ON/OFF diagnostic checkpoints<br>Optimizer: 0 | <br>No training / saved protocol | 18 evaluations: original/player mask/7 equal-area background controls. Player-mask errorON453.396 px/OFF437.849 px; neither improves. Inconclusive causal player dependence.<br>`outputs/court_registration_v2/phase4b_player_masking_sensitivity_20261109/summary.json` |
| top5_heatmaps<br>`outputs/court_registration_v2/phase4b_top5_heatmap_analysis_20261109` | `tools/court_registration_v2/analyze_top5_court_heatmaps.py` | Frozen ON/OFF diagnostic checkpoints<br>Optimizer: 0 | <br>No training / saved protocol | Top1PCK5=0; same-channel Top5 oracle recall5=.25 for both; no all-four recovery. Oracle recall is not deployable accuracy.<br>`outputs/court_registration_v2/phase4b_top5_heatmap_analysis_20261109/analysis/summary.json` |
| kalicalib_reproduction<br>`outputs/court_registration_v2/research_registration_baseline_20261109/kalicalib` | `tools/court_registration_v2/run_kalicalib_reproduction.py` | Official KaliCalib ResNet/non-local spatial model,91 planar+2 basket classes<br>Optimizer: 0 | `outputs/court_registration_v2/research_registration_baseline_20261109/kalicalib/input_manifest.json`<br>No training / saved protocol | Both checkpoints on3 official-public samples +5 reviewedCourtA. CourtA0/5 each; full published benchmark NOT reproduced. CeCILL2.1 source; unverified metricFIBA compatibility.<br>`outputs/court_registration_v2/research_registration_baseline_20261109/decision.json` |
| automatic_continuous<br>`outputs/court_registration_v2/research_registration_baseline_20261109/automatic_video` | `tools/court_registration_v2/evaluate_continuous_automatic.py` | KaliCalib2 + frozen ON/OFF ResNet<br>Optimizer: 0 | <br>No training / saved protocol | IMG3110frames0..150. KaliCalib151/151 fallbacks both; ResNet geometry-valid flags alone not independent accuracy.<br>`outputs/court_registration_v2/research_registration_baseline_20261109/automatic_video/summary.json` |
| manual_tracking<br>`outputs/court_registration_v2/research_registration_baseline_20261109/video_tracking` | `tools/court_registration_v2/track_manual_court_baseline.py` | Manual H + LK/RANSAC; pretrained YOLO person exclusion<br>Optimizer: 0 | <br>No training / saved protocol | Anchor0;150/150 transitions; independent GTframe60=6.475 px,150=6.917 px; both all-fourPCK1. Short5.03s only; cuts reject.<br>`outputs/court_registration_v2/research_registration_baseline_20261109/video_tracking/summary.json` |
| backend_demo<br>`outputs/backend_mvp_20261110/demo` | `tools/run_backend_demo.py` | Current service + same manual tracking + local YOLO11n person detector<br>Optimizer: 0 | <br>No training / saved protocol | 151 frames,171 observations,151mapped_extrapolated/20unstable_projection rejects; normalized local paint only.<br>`outputs/backend_mvp_20261110/demo/summary.json` |
| backend_http<br>`outputs/backend_http_validation_20261110` | `tools/validate_backend_http.py; tools/report_backend_mapping_validation.py` | Same backend over real local TCP HTTP<br>Optimizer: 0 | <br>No training / saved protocol | 198 requests,28/28 checks PASS; same151 frame real run; syntheticcut rejects and explicitreinit succeeds;225protectedinputs unchanged.<br>`outputs/backend_http_validation_20261110/summary.json` |
| legacy_shot_identity<br>`outputs/integration/shooter_identity_validation` | `notebooks/integration/CourtVision_Video_to_2D_Shot_Chart.ipynb` | Existing ball/shot scorer + YOLO people + identity association<br>Optimizer: 0 | <br>No training / saved protocol | IMG3111frames0..1799;8automatic events; independent association improvement3/8 to6/8. This is NOT the backend homography/player service.<br>`outputs/integration/q11_range_validation/actual_run.json`<br>`outputs/integration/shooter_identity_validation/validation_summary.json` |
| legacy_other_training<br>`historical referenced output folders; see notebook cells` | `notebooks/archive/; notebooks/training/CourtVision_Video_Classifier_Colab.ipynb` | YOLO detector fine-tuning; trajectory MLP/1D-CNN; ImageNet ResNet18 features plus video classifiers<br>Optimizer: UNVERIFIED | <br>No training / saved protocol | Training code/old saved outputs exist; named practice recordings and output runs mostly absent locally. No claim of complete current runnable training or backend dependence.<br> |

**Direct backend influence:** local YOLO weights determine person boxes. Reviewed IMG_3110 frame0 provides demo initialization; independently reviewed frames60/150 supplied tracking evaluation. Old learned court models do not execute in the backend. Legacy modules imported transitively by video-I/O helpers do not imply execution of shot scoring or training.

The old transfer ResNet18 and newer v2 multiscale diagnostic are different experiments: the former had A/C collapse even on training images; the latter memorized1/2/5 real images but failed random666's different viewpoint. ON/OFF PCK@5% both0; masking did not repair predictions; Top5 oracle recall recovered only1/4 points.

KaliCalib source is **CeCILL2.1**, not MIT (official `README.md:6` and `LICENSE.txt`). Both official models were evaluated on3 public samples and5reviewedCourtA images. Full published benchmark results were **not reproduced**. CourtA success0/5 each;151/151 continuous fallbacks each. FIBA-style physical geometry is unverified for Court A. Evidence: `outputs/court_registration_v2/research_registration_baseline_20261109/decision.json` and `kalicalib/checkpoint_compatibility.json` within that directory.

The guarded MVP/research sequence verified here is only0–150. Older1800-frame shot-analysis runs do not establish full17916-frame backend reliability or live-camera support.

## 6. Notebook inventory

**Which notebook should you open for the latest complete backend? None currently exists.** Open the existing MP4 and HTTP report first. `notebooks/court_registration_v2/01_ground_truth_calibration.ipynb` is appropriate for understanding static v2 geometry, but it is not the complete player/video service and running its cells can write outputs.

All65 notebook files were parsed for source/cell/import information, including the59.7 MB keypoint notebook and its snapshot. No notebook was executed for this audit. JSON `notebooks` preserves each cell's source, one-based index, execution count, error, kernel, imports, video/weight references and output-producing lines. All13 maintained notebooks lack a `courtvision.backend` import.

**Confirmed fresh-kernel issue:** from `notebooks/integration/`, a fresh project-venv interpreter returns `importlib.util.find_spec('courtvision') == None`. Both integration notebooks import `courtvision` before their project-root helper can run. Existing saved executions may have a root-initialized kernel. A notebook-local fresh run needs project-root bootstrap or kernel working directory set to the repository root; this audit does not edit it.

The current15-step notebook has a saved error at **cell19/Q9** for `video_test_5.mp4`: court references missing for0–3377. This is the intended calibration gate, not a failure of independent Q4–Q5 player detection.

| Exact maintained notebook | Sections/cells | Actual imports/data | Weights and outputs | Status / standalone / recommendation |
| --- | --- | --- | --- | --- |
| `notebooks/analytics/CourtVision_Court_Keypoint_Detection.ipynb` | 55cells; external8paint, manual outdoor4paint fine-tune, comparisons; cells14–18,47–54 | court_utils.image_to_court; torchvision ResNet18; external COCO archive and outdoor candidates; own IMG_3110 image | models/court_keypoints/resnet18_8paint_v1.pth; resnet18_4paint_outdoor_v1.pth; *_state.pth | Historical training: conditionally trains when weights absent; resized-grid metrics not backend accuracy. Uses prior cell state; not safe as a latest-demo Run All. |
| `notebooks/analytics/CourtVision_Court_Segmentation_CNN.ipynb` | 23cells; archive conversion, three-channel segmentation, contour/corner inspection | torchvision DeepLabV3 MobileNetV3Large; CVAT/segmentation ZIPs; processed masks | models/court_segmentation/deeplabv3_best.pth; data/court_segmentation_processed/ masks; figures | Historical experiment; saved cell13 skips training, history CSV missing. Run All can regenerate masks/train if missing. Not a ResNet34 U-Net or backend. |
| `notebooks/analytics/CourtVision_Player_Court_Tracking.ipynb` | 22cells; static H, YOLO detections/footpoints, mapping/export; cells6,11–17 | court_utils; video_paths; shot_chart; ultralytics; IMG_3110/IMG_3111 calibration JSON | YOLO("yolo11n.pt") depends on CWD; outputs/player_mapping/ previews/results | Legacy static mapping. Bootstrap/kernel state and bare weight path require care; no current service/tracker. |
| `notebooks/analytics/CourtVision_Shooting_Analytics.ipynb` | 44cells; shot CSV, manual homography, court-pose trial, person overlays | court_utils; ultralytics; huggingface_hub; data/court_mapping/IMG_3110.MOV | Nolan download in cell18; yolo11n person model; H_court_IMG3110.json; shot/player outputs | Historical exploratory pipeline. May download weights/write calibration. Same video duplicate, not the backend. |
| `notebooks/archive/CourtVision_Early_Diagnostics.ipynb` | 20cells; model/data checks, trajectory learning, detection previews | courtvision.models/pipeline; old videos/ or root paths; practice video labels | MLP/CNN state outputs and YOLO references; some absent | Archive; missing legacy media/weights. Do not Run All to test current backend. |
| `notebooks/archive/detection/CourtVision_Detection_Data_Experiments.ipynb` | 35cells; detection audit, CVAT preparation, custom detector/tracking experiments | courtvision.pipeline,core,practice_candidate; practice_session_01 sources | Legacy detection caches/checkpoints/manifests | Archive; extensive external/missing video paths and state dependencies. No current backend. |
| `notebooks/archive/detection/CourtVision_YOLO_Training_History.ipynb` | 18cells; earlier YOLO training/data setup | ultralytics; legacy custom detection YAML/data | Historical best.pt/best_custom.pt/run references; root weights absent | Archive training code, not latest inference entrypoint; full old run reproducibility unverified. |
| `notebooks/archive/scoring/CourtVision_Geometric_Evaluation_History.ipynb` | 11cells; legacy geometric shot evaluation | courtvision.pipeline/evaluation and saved old detections/labels | Historical evaluation reports, practice/test footage references | Archive; not normalized court registration. Prerequisite historical artifacts may be missing. |
| `notebooks/archive/scoring/CourtVision_Scoring_Tracking_Experiments.ipynb` | 93cells; ball/hoop/scoring trials, trajectory MLP/1D-CNN; cells88–93 training | pipeline/core/scoring/practice_candidate/features/models; practice recordings and old CSVs | Historical candidate checkpoints/reports; many absent; C:\Users\zisty paths | Archive, merged experiments with mutable state. Do not Run All. No backend activation; preserve teammate logic. |
| `notebooks/court_registration_v2/01_ground_truth_calibration.ipynb` | 20cells; image/annotation, half-court template, geometry validation, static homography/projection | v2.core and half_court; reviewed pilot/worklist/template JSON | No model loaded; writes isolated v2 calibration/diagnostic outputs | Current v2 static review only. Has root bootstrap; unknown metric geometry can intentionally block metric calibration. Not video/person/backend workflow. |
| `notebooks/integration/CourtVision_Integration_Diagnostics.ipynb` | 8cells; independent old alignment/shot diagnostics | shot_chart, camera_alignment,video_paths; IMG_3111 selected | Existing legacy alignment/analysis artifacts | Legacy pipeline; fresh notebook-directory import issue; not the service. |
| `notebooks/integration/CourtVision_Video_to_2D_Shot_Chart.ipynb` | 32cells preserving Q1–Q15: metadata, detection, identity, footpoints, reference setup, mapping, shots, export | shot_chart,camera_alignment,player_mapping,player_identity,video_workflow,video_rendering,basic_detector,court_utils; video_test_5 currently | notebooks/analytics/yolo11n.pt; old hoop/court refs; outputs/integration/ | Legacy shot pipeline. FRAME_COUNT=full selection unless MAX_TEST_FRAMES set; Q4–Q5 independent; Q9–Q10 court gate; Q11 hoop gate. Saved Q9 court gap error. No backend import. |
| `notebooks/training/CourtVision_Video_Classifier_Colab.ipynb` | 14cells; Drive setup, clip data, frozen features, model training/evaluation | google.colab; scripts.colab_video/train_video_classifier; Basketball51/practice clips | Classifier run paths e.g. outputs/video_classifier_local/runs/df16007108f5 absent | Colab/teammate outcome classification, not court mapping. Local .venv cannot run google.colab workflow unchanged; old source clips absent. |

### Other52 notebook files

These are execution snapshots, before-change backups or vendored research examples. Their complete cell/import/output evidence is in JSON. They are not additional current backend interfaces.

| Exact notebook path | Cells | Classification |
| --- | --- | --- |
| `.cache/court_refactor/original_analytics.ipynb` | 46 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `.cache/court_refactor/tracking_executed.ipynb` | 10 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/court_registration_v2/half_court/executed_notebook_directory.ipynb` | 20 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/court_registration_v2/half_court/executed_project_root.ipynb` | 20 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/court_registration_v2/phase1/executed_notebook_directory.ipynb` | 20 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/court_registration_v2/phase1/executed_project_root.ipynb` | 20 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/ball_debug/notebook_execution.ipynb` | 25 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/ball_debug/source_before/notebooks/integration/CourtVision_Video_to_2D_Shot_Chart.ipynb` | 24 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/basic_validation/notebook_execution.ipynb` | 23 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/full_segment_validation/before/notebooks/integration/CourtVision_Video_to_2D_Shot_Chart.ipynb` | 3 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/new_video_validation/full_preflight_executed.ipynb` | 4 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/new_video_validation/new_calibrated_executed.ipynb` | 17 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/new_video_validation/new_complete_executed.ipynb` | 19 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/new_video_validation/notebook_before.ipynb` | 32 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/new_video_validation/regression_1800_executed.ipynb` | 17 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/notebook_rebuild_validation/IMG3110_300_executed.ipynb` | 32 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/notebook_rebuild_validation/IMG3110_60_executed.ipynb` | 32 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/notebook_rebuild_validation/IMG3111_1851_executed.ipynb` | 32 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/notebook_rebuild_validation/IMG3111_300_executed.ipynb` | 32 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/notebook_rebuild_validation/IMG3111_60_executed.ipynb` | 32 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/notebook_rebuild_validation/before/notebooks/analytics/CourtVision_Court_Keypoint_Detection.ipynb` | 55 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/notebook_rebuild_validation/before/notebooks/analytics/CourtVision_Court_Segmentation_CNN.ipynb` | 23 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/notebook_rebuild_validation/before/notebooks/analytics/CourtVision_Player_Court_Tracking.ipynb` | 22 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/notebook_rebuild_validation/before/notebooks/analytics/CourtVision_Shooting_Analytics.ipynb` | 44 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/notebook_rebuild_validation/before/notebooks/archive/CourtVision_Early_Diagnostics.ipynb` | 20 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/notebook_rebuild_validation/before/notebooks/archive/detection/CourtVision_Detection_Data_Experiments.ipynb` | 35 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/notebook_rebuild_validation/before/notebooks/archive/detection/CourtVision_YOLO_Training_History.ipynb` | 18 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/notebook_rebuild_validation/before/notebooks/archive/scoring/CourtVision_Geometric_Evaluation_History.ipynb` | 11 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/notebook_rebuild_validation/before/notebooks/archive/scoring/CourtVision_Scoring_Tracking_Experiments.ipynb` | 93 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/notebook_rebuild_validation/before/notebooks/integration/CourtVision_Integration_Diagnostics.ipynb` | 24 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/notebook_rebuild_validation/before/notebooks/integration/CourtVision_Video_to_2D_Shot_Chart.ipynb` | 3 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/notebook_rebuild_validation/before/notebooks/training/CourtVision_Video_Classifier_Colab.ipynb` | 14 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/notebook_rebuild_validation/diagnostics_executed.ipynb` | 8 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/q11_range_validation/Q11_executed.ipynb` | 7 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/q11_range_validation/notebook_before.ipynb` | 32 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/shooter_identity_validation/CourtVision_Video_to_2D_Shot_Chart.ipynb` | 32 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/shooter_identity_validation/Q1_to_Q13_executed.ipynb` | 14 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/stage_prerequisites_validation/new_video_executed.ipynb` | 13 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/stage_prerequisites_validation/notebook_before.ipynb` | 32 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/stage_prerequisites_validation/regression_executed.ipynb` | 16 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/validation/notebook_execution.ipynb` | 21 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/video_paths_validation/CourtVision_Integration_Diagnostics_before.ipynb` | 8 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/video_paths_validation/CourtVision_Player_Court_Tracking_before.ipynb` | 22 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/video_paths_validation/CourtVision_Video_to_2D_Shot_Chart_before.ipynb` | 32 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/video_paths_validation/diagnostics_executed.ipynb` | 9 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/video_paths_validation/missing_video_test_5_executed.ipynb` | 2 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/video_paths_validation/preflight_root_executed.ipynb` | 4 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/video_paths_validation/regression_notebook_executed.ipynb` | 16 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/viewer_validation/executed_final_notebook.ipynb` | 4 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/integration/viewer_validation/source_before/notebooks/integration/CourtVision_Video_to_2D_Shot_Chart.ipynb` | 23 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/pretrained_court_models_20261108/sources/roboflow_basketball_notebook.ipynb` | 74 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |
| `outputs/pretrained_court_models_20261108/sources/roboflow_keypoint_notebook.ipynb` | 45 | output/execution snapshot, backup or vendored reference; not maintained backend entrypoint |

## 7. Active implementation and exact call graph

The graph below is based on code calls, not naming similarity. It excludes old scoring/training functions that happen to be transitively imported.

```text
tools/run_backend_demo.py:main
  ├─ read_json(ANCHOR, PERMISSION); check reviewed source SHA/dimensions
  └─ CourtVisionService(storage, player_weights=explicit_local_path)
       ├─ optional_local_detector -> LocalYoloDetector
       ├─ create_session(video_source)
       │    └─ resolve_video_path -> inspect_video -> source/hash/policy checks
       ├─ get_frame -> read_frame -> encoded_image
       ├─ preview_calibration
       │    └─ named_calibration -> fit_homography -> projected paint overlay
       ├─ confirm_calibration -> active immutable calibration snapshot
       ├─ save_calibration / load_calibration -> source validation + re-confirm
       ├─ process_video -> _execute -> FrameProcessor.process_frame
       │    ├─ detector.detect -> native person boxes
       │    ├─ floor_mask -> exclude person boxes from court support
       │    ├─ RegistrationTracker.advance -> estimate_step
       │    │    └─ goodFeaturesToTrack / LK forward-backward / RANSAC / validity gates
       │    ├─ accumulate H_local_to_image; invert -> H_image_to_local
       │    └─ map_player -> Detection.floor_contact -> project -> reject/warn/status
       └─ get_frame_results -> JSON-compatible per-frame object / JSONL
tools/run_backend_demo.py:render + cv2.VideoWriter -> court_players_demo.mp4

courtvision.backend.http_api:create_app
  └─ HTTP request models/routes -> SAME CourtVisionService methods
       (does not duplicate CV geometry or train a model)
```

| Stage | Source evidence | Function/class | Inputs -> outputs | Configuration/failure behavior |
| --- | --- | --- | --- | --- |
| Video location | courtvision/video_paths.py:19,29,39 | get_project_root,available_videos,resolve_video_path | Filename/legacy path -> actual project data/videos path | Missing/unsupported files raise with available choices; legacy basename fallback where implemented |
| Metadata/native frame | courtvision/shot_chart.py:84,119 | inspect_video,read_frame | Path -> VideoInfo; index -> native BGR pixels | Shared helpers only; does not call run_analysis/scoring |
| Session | courtvision/backend/service.py:74 | CourtVisionService.create_session | video_source -> session_id,video metadata | Workflow exclusion policy/source identity; errors remain structured |
| Frame endpoint | courtvision/backend/service.py:99; contracts.py:63 | get_frame,encoded_image | Frame -> encoded image + original/display dimensions and transform | Resized preview is not native coordinate grid |
| Four named corners | courtvision/backend/contracts.py:33 | named_calibration | Exactly4named{x,y,visibility:visible} + orientation -> fit | Finite native pixel bounds, convex semantic ordering/nondegeneracy; hidden corners not invented |
| Homography fit | courtvision/court_registration_v2/core.py:218 | fit_homography | Corresponding image/local plane points -> matrices/diagnostics | Reject invalid/degenerate fit; fitted residual is not independent semantic accuracy |
| Preview | courtvision/backend/service.py:106 | preview_calibration | Frame/points/orientation -> preview_id,overlay,confirmation_required | No active calibration yet; orientation conflict with session rejected |
| Confirm/persist | courtvision/backend/service.py:129,141,154 | confirm_calibration,save_calibration,load_calibration | Preview ID + reviewer + true orientation confirmation -> calibration | Saved source hash,dimensions,FPS,framecount,referenceframe+decodedhash; load same video then re-preview/reconfirm |
| Process/range | courtvision/backend/service.py:187,215 | process_video,_execute | Anchor..inclusive end -> progress/job status and JSONL | Default end=last frame; no silent frame cap; forward only, single executor; failure stops/reinitialize |
| Tracking | courtvision/court_registration_v2/video_tracking.py:26,45,96,113 | TrackerRules,estimate_step,RegistrationTracker,floor_mask | Consecutive grayscale working frames/floor masks -> checked H update | FB1 px,RANSAC2 px,min25inliers/.65,median1 px,support1%,motion/area/cut gates; units refer to working grid |
| Person inference | courtvision/backend/detection.py:41,61 | LocalYoloDetector.detect | Native BGR -> native xyxy/confidence, null player_id | 1280wide working frame then640 inference,CPU,.25confidence,person/player classes only; errors/unavailable explicit |
| Frame contract | courtvision/backend/processor.py:79 | FrameProcessor.process_frame | Index,strictly increasing timestamp, native uint8BGR -> frame result | Resolution/index/timestamp gaps reject; no silent tracking past failure |
| Footpoint/mapping | courtvision/core.py:27; backend/processor.py:29 | Detection.floor_contact,map_player | BBox bottomcenter -> unitless[u,v] or null | 2 px perturbation sensitivity>.1 rejected; support u[-.45,1.45],v[0,1.8]; no coordinate clipping |
| Result/HTTP | courtvision/backend/service.py:250; http_api.py:147–179 | get_frame_results and route wrappers | Frame object -> schema1.0 JSON | Registration initialized/accepted/rejected/reinitialization_required; mapped/mapped_extrapolated/rejected players |
| Render/export | tools/run_backend_demo.py:27,135 | render,cv2.VideoWriter | Native frame+result ->1500x540 two-panelMP4 and snapshots | Renderer labels detection order, not persistent identities; service itself has no automatic MP4 or CSV export |

### Homography direction and coordinate semantics

`H_local_to_image` maps the local paint reference into native image pixels; `H_image_to_local` maps native footpoints into that reference. Working-frame scale is explicitly removed before native matrices/results are returned (`processor.py:74–76,114–127`). Composition direction is checked by regression against the previous successful tracker, not guessed from variable names.

| Required frontend name | Local coordinate |
| --- | --- |
| `paint_baseline.side_0` | (0,0) |
| `paint_baseline.side_1` | (1,0) |
| `paint_freethrow.side_0` | (0,1) |
| `paint_freethrow.side_1` | (1,1) |

These names have no `end_0.` prefix in the backend request. End choice and stable physical side anchors live in `orientation`. They are not screen-left/right labels. The plane is `local_paint_unit_v1`, **not metres**, an NBA/FIBA court or a distance/speed coordinate system. See `contracts.py:10–15` and `video_tracking.py` constants.

All151 accepted demo detections lie beyond the free-throw edge: u≈.5011–.7818, v≈1.0762–1.2576. Thus all require extrapolation beyond the four-point rectangle even though they remain inside the allowed tracking support. No clipping to[0,1] hides this. Accepted2 px-sensitivity radii≈.0112–.0143 local units. The20 rejects occur on background people near the projective horizon: native horizon distance≈5.18–12.51 px and perturbation sensitivity≈12.38–98.60 local units. These are stable-projection checks, not player-location ground truth. An airborne shooter at frame118 also demonstrates why bounding-box bottomcenter is not always physical floor contact.

Evidence: `outputs/backend_http_validation_20261110/mapping_quality.json`, `mapping_observations.json`, `visuals/frame_118_mapping.png`; mapping implementation `processor.py:29–60`.

### Runtime import caveat and duplicate implementations

A fresh `import courtvision.backend` also imports `courtvision.core`, `courtvision.shot_chart`, `courtvision.court_utils`, `courtvision.pipeline`, `courtvision.scoring`, `courtvision.hoop_recovery` and `courtvision.retry` transitively. This is not evidence that shot detection, Made/Miss scoring or training runs. Actual reused operations are video inspection/frame I/O, Detection.floor_contact, path resolution and generic geometry/JSON helpers.

Do not substitute `camera_alignment.py`/`player_mapping.py` for the MVP tracker, `player_identity.py` for current null-ID semantics, or `court_utils.py`'s old metric template for unitless local coordinates. Those modules remain relevant to the old shot-chart pipeline. The generic `core.YOLODetector` is an optional existing-detector adapter interface; the demo uses `LocalYoloDetector` and its explicit safe local loader. No stable identity tracker is called by the current backend.

## 8. Model and weight inventory

There are49 project checkpoint files (.pt/.pth), no local ONNX checkpoint in the scanned project files. Installed caches are separate. Only the explicitly configured person model below is required for the complete person-mapping demo. Missing detector weights degrade to `detector_unavailable` while court tracking remains usable; do not mistake an empty player list for successful person detection.

Local YOLO SHA256: `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`. Loader checks allowed checkpoint globals, loads with `weights_only=True`, then `eval()`, `requires_grad_(False)` and `inference_mode()` (`detection.py:49–65`). It does not download weights or optimize them.

| Exact checkpoint path | Bytes | Architecture / origin | Loader evidence | Current backend / required demo |
| --- | --- | --- | --- | --- |
| `models/court_keypoints/resnet18_4paint_outdoor_v1.pth` | 11549064 | Notebook CourtKeypointNet ResNet18: 8paint or outdoor4paint; custom_training | notebooks/analytics/CourtVision_Court_Keypoint_Detection.ipynb cells15,17,48,50-54 | No; historical/diagnostic |
| `models/court_keypoints/resnet18_4paint_outdoor_v1_state.pth` | 12284094 | Notebook CourtKeypointNet ResNet18: 8paint or outdoor4paint; custom_training | notebooks/analytics/CourtVision_Court_Keypoint_Detection.ipynb cells15,17,48,50-54 | No; historical/diagnostic |
| `models/court_keypoints/resnet18_8paint_v1.pth` | 11549152 | Notebook CourtKeypointNet ResNet18: 8paint or outdoor4paint; custom_training | notebooks/analytics/CourtVision_Court_Keypoint_Detection.ipynb cells15,17,48,50-54 | No; historical/diagnostic |
| `models/court_segmentation/deeplabv3_best.pth` | 44319753 | DeepLabV3 MobileNetV3Large,3 mask outputs; existing_custom_weights; original optimizer history unverified | notebooks/analytics/CourtVision_Court_Segmentation_CNN.ipynb cells13,14,20 | No; historical/diagnostic |
| `notebooks/analytics/yolo11n.pt` | 5613764 | Ultralytics YOLO11n COCO object detector (person class used); pretrained_local | courtvision/backend/detection.py:41; tools/run_backend_demo.py:106 | YES, person inference |
| `outputs/court_landmark_cnn/first_20261102/best.pt` | 1120305 | LandmarkUNet four heatmaps + visibility; custom_training | courtvision/landmark_cnn.py:200; tools/train_court_landmarks.py; tools/run_court_landmark_v2.py | No; historical/diagnostic |
| `outputs/court_landmark_cnn/first_20261102/last.pt` | 3366125 | LandmarkUNet four heatmaps + visibility; custom_training | courtvision/landmark_cnn.py:200; tools/train_court_landmarks.py; tools/run_court_landmark_v2.py | No; historical/diagnostic |
| `outputs/court_landmark_cnn/resnet18_transfer_20261108/controls/20261108/best.pt` | 1121137 | LandmarkUNet four heatmaps + visibility; custom_training | courtvision/landmark_cnn.py:200; tools/train_court_landmarks.py; tools/run_court_landmark_v2.py | No; historical/diagnostic |
| `outputs/court_landmark_cnn/resnet18_transfer_20261108/controls/20261109/best.pt` | 1121137 | LandmarkUNet four heatmaps + visibility; custom_training | courtvision/landmark_cnn.py:200; tools/train_court_landmarks.py; tools/run_court_landmark_v2.py | No; historical/diagnostic |
| `outputs/court_landmark_cnn/resnet18_transfer_20261108/controls/20261110/best.pt` | 1121137 | LandmarkUNet four heatmaps + visibility; custom_training | courtvision/landmark_cnn.py:200; tools/train_court_landmarks.py; tools/run_court_landmark_v2.py | No; historical/diagnostic |
| `outputs/court_landmark_cnn/resnet18_transfer_20261108/fine_tuned/best.pt` | 44955769 | ResNet18Heatmaps (frozen/fine-tuned/selected copy by directory); custom_training | courtvision/landmark_transfer.py:155; tools/run_court_landmark_transfer.py | No; historical/diagnostic |
| `outputs/court_landmark_cnn/resnet18_transfer_20261108/frozen/20261108/best.pt` | 44955769 | ResNet18Heatmaps (frozen/fine-tuned/selected copy by directory); custom_training | courtvision/landmark_transfer.py:155; tools/run_court_landmark_transfer.py | No; historical/diagnostic |
| `outputs/court_landmark_cnn/resnet18_transfer_20261108/frozen/20261109/best.pt` | 44955769 | ResNet18Heatmaps (frozen/fine-tuned/selected copy by directory); custom_training | courtvision/landmark_transfer.py:155; tools/run_court_landmark_transfer.py | No; historical/diagnostic |
| `outputs/court_landmark_cnn/resnet18_transfer_20261108/frozen/20261110/best.pt` | 44955769 | ResNet18Heatmaps (frozen/fine-tuned/selected copy by directory); custom_training | courtvision/landmark_transfer.py:155; tools/run_court_landmark_transfer.py | No; historical/diagnostic |
| `outputs/court_landmark_cnn/resnet18_transfer_20261108/selected/resnet18_best.pt` | 44955769 | ResNet18Heatmaps (frozen/fine-tuned/selected copy by directory); custom_training | courtvision/landmark_transfer.py:155; tools/run_court_landmark_transfer.py | No; historical/diagnostic |
| `outputs/court_landmark_cnn/resnet18_transfer_20261108/selected/unet_control_best.pt` | 1121137 | LandmarkUNet four heatmaps + visibility; custom_training | courtvision/landmark_cnn.py:200; tools/train_court_landmarks.py; tools/run_court_landmark_v2.py | No; historical/diagnostic |
| `outputs/court_landmark_cnn/v2_20261103/controls/20261103/best.pt` | 1120305 | LandmarkUNet four heatmaps + visibility; custom_training | courtvision/landmark_cnn.py:200; tools/train_court_landmarks.py; tools/run_court_landmark_v2.py | No; historical/diagnostic |
| `outputs/court_landmark_cnn/v2_20261103/controls/20261103/last.pt` | 3366125 | LandmarkUNet four heatmaps + visibility; custom_training | courtvision/landmark_cnn.py:200; tools/train_court_landmarks.py; tools/run_court_landmark_v2.py | No; historical/diagnostic |
| `outputs/court_landmark_cnn/v2_20261103/controls/20261104/best.pt` | 1120305 | LandmarkUNet four heatmaps + visibility; custom_training | courtvision/landmark_cnn.py:200; tools/train_court_landmarks.py; tools/run_court_landmark_v2.py | No; historical/diagnostic |
| `outputs/court_landmark_cnn/v2_20261103/controls/20261104/last.pt` | 3366125 | LandmarkUNet four heatmaps + visibility; custom_training | courtvision/landmark_cnn.py:200; tools/train_court_landmarks.py; tools/run_court_landmark_v2.py | No; historical/diagnostic |
| `outputs/court_landmark_cnn/v2_20261103/seeds/20261102/best.pt` | 1120433 | LandmarkUNet four heatmaps + visibility; custom_training | courtvision/landmark_cnn.py:200; tools/train_court_landmarks.py; tools/run_court_landmark_v2.py | No; historical/diagnostic |
| `outputs/court_landmark_cnn/v2_20261103/seeds/20261102/last.pt` | 3366253 | LandmarkUNet four heatmaps + visibility; custom_training | courtvision/landmark_cnn.py:200; tools/train_court_landmarks.py; tools/run_court_landmark_v2.py | No; historical/diagnostic |
| `outputs/court_landmark_cnn/v2_20261103/seeds/20261103/best.pt` | 1120433 | LandmarkUNet four heatmaps + visibility; custom_training | courtvision/landmark_cnn.py:200; tools/train_court_landmarks.py; tools/run_court_landmark_v2.py | No; historical/diagnostic |
| `outputs/court_landmark_cnn/v2_20261103/seeds/20261103/last.pt` | 3366253 | LandmarkUNet four heatmaps + visibility; custom_training | courtvision/landmark_cnn.py:200; tools/train_court_landmarks.py; tools/run_court_landmark_v2.py | No; historical/diagnostic |
| `outputs/court_landmark_cnn/v2_20261103/seeds/20261104/best.pt` | 1120433 | LandmarkUNet four heatmaps + visibility; custom_training | courtvision/landmark_cnn.py:200; tools/train_court_landmarks.py; tools/run_court_landmark_v2.py | No; historical/diagnostic |
| `outputs/court_landmark_cnn/v2_20261103/seeds/20261104/last.pt` | 3366253 | LandmarkUNet four heatmaps + visibility; custom_training | courtvision/landmark_cnn.py:200; tools/train_court_landmarks.py; tools/run_court_landmark_v2.py | No; historical/diagnostic |
| `outputs/court_landmark_cnn/v2_20261103/selected/best.pt` | 1120433 | LandmarkUNet four heatmaps + visibility; custom_training | courtvision/landmark_cnn.py:200; tools/train_court_landmarks.py; tools/run_court_landmark_v2.py | No; historical/diagnostic |
| `outputs/court_landmark_cnn/v2_20261103/selected/last.pt` | 3366253 | LandmarkUNet four heatmaps + visibility; custom_training | courtvision/landmark_cnn.py:200; tools/train_court_landmarks.py; tools/run_court_landmark_v2.py | No; historical/diagnostic |
| `outputs/court_landmark_diagnostics/first_20261103/sanity_only.pt` | 1123883 | LandmarkUNet four heatmaps + visibility; custom_training | courtvision/landmark_cnn.py:200; tools/train_court_landmarks.py; tools/run_court_landmark_v2.py | No; historical/diagnostic |
| `outputs/court_registration_v2/memorization_diagnostic_20261109/tiny_subset/best_diagnostic.pt` | 45344863 | ImageNet ResNet18 frozen + multiscale4 heatmaps, diagnostic weights; custom_training | courtvision/court_registration_v2/learning.py:220; courtvision/court_registration_v2/memorization.py; tools/court_registration_v2/run_player_masking_sensitivity.py | No; historical/diagnostic |
| `outputs/court_registration_v2/memorization_diagnostic_20261109/tiny_subset/last_diagnostic.pt` | 45344863 | ImageNet ResNet18 frozen + multiscale4 heatmaps, diagnostic weights; custom_training | courtvision/court_registration_v2/learning.py:220; courtvision/court_registration_v2/memorization.py; tools/court_registration_v2/run_player_masking_sensitivity.py | No; historical/diagnostic |
| `outputs/court_registration_v2/memorization_diagnostic_20261109_verified/tiny_subset/best_diagnostic.pt` | 45344479 | ImageNet ResNet18 frozen + multiscale4 heatmaps, diagnostic weights; custom_training | courtvision/court_registration_v2/learning.py:220; courtvision/court_registration_v2/memorization.py; tools/court_registration_v2/run_player_masking_sensitivity.py | No; historical/diagnostic |
| `outputs/court_registration_v2/memorization_diagnostic_20261109_verified/tiny_subset/last_diagnostic.pt` | 45344479 | ImageNet ResNet18 frozen + multiscale4 heatmaps, diagnostic weights; custom_training | courtvision/court_registration_v2/learning.py:220; courtvision/court_registration_v2/memorization.py; tools/court_registration_v2/run_player_masking_sensitivity.py | No; historical/diagnostic |
| `outputs/court_registration_v2/phase4b_evidence_and_diagnostic_20261109/court_a_augmented_diagnostic/best_diagnostic.pt` | 44969799 | ImageNet ResNet18 frozen + multiscale4 heatmaps, diagnostic weights; custom_training | courtvision/court_registration_v2/learning.py:220; courtvision/court_registration_v2/memorization.py; tools/court_registration_v2/run_player_masking_sensitivity.py | No; historical/diagnostic |
| `outputs/court_registration_v2/phase4b_evidence_and_diagnostic_20261109/court_a_augmented_diagnostic/last_diagnostic.pt` | 45342367 | ImageNet ResNet18 frozen + multiscale4 heatmaps, diagnostic weights; custom_training | courtvision/court_registration_v2/learning.py:220; courtvision/court_registration_v2/memorization.py; tools/court_registration_v2/run_player_masking_sensitivity.py | No; historical/diagnostic |
| `outputs/court_registration_v2/phase4b_no_augmentation_control_20261109/no_augmentation/best_diagnostic.pt` | 44969799 | ImageNet ResNet18 frozen + multiscale4 heatmaps, diagnostic weights; custom_training | courtvision/court_registration_v2/learning.py:220; courtvision/court_registration_v2/memorization.py; tools/court_registration_v2/run_player_masking_sensitivity.py | No; historical/diagnostic |
| `outputs/court_registration_v2/phase4b_no_augmentation_control_20261109/no_augmentation/last_diagnostic.pt` | 45342367 | ImageNet ResNet18 frozen + multiscale4 heatmaps, diagnostic weights; custom_training | courtvision/court_registration_v2/learning.py:220; courtvision/court_registration_v2/memorization.py; tools/court_registration_v2/run_player_masking_sensitivity.py | No; historical/diagnostic |
| `outputs/court_registration_v2/real_court_memorization_20261109/stage_01_images/best_diagnostic.pt` | 45344095 | ImageNet ResNet18 frozen + multiscale4 heatmaps, diagnostic weights; custom_training | courtvision/court_registration_v2/learning.py:220; courtvision/court_registration_v2/memorization.py; tools/court_registration_v2/run_player_masking_sensitivity.py | No; historical/diagnostic |
| `outputs/court_registration_v2/real_court_memorization_20261109/stage_01_images/last_diagnostic.pt` | 45344095 | ImageNet ResNet18 frozen + multiscale4 heatmaps, diagnostic weights; custom_training | courtvision/court_registration_v2/learning.py:220; courtvision/court_registration_v2/memorization.py; tools/court_registration_v2/run_player_masking_sensitivity.py | No; historical/diagnostic |
| `outputs/court_registration_v2/real_court_memorization_20261109/stage_02_images/best_diagnostic.pt` | 45344671 | ImageNet ResNet18 frozen + multiscale4 heatmaps, diagnostic weights; custom_training | courtvision/court_registration_v2/learning.py:220; courtvision/court_registration_v2/memorization.py; tools/court_registration_v2/run_player_masking_sensitivity.py | No; historical/diagnostic |
| `outputs/court_registration_v2/real_court_memorization_20261109/stage_02_images/last_diagnostic.pt` | 45344671 | ImageNet ResNet18 frozen + multiscale4 heatmaps, diagnostic weights; custom_training | courtvision/court_registration_v2/learning.py:220; courtvision/court_registration_v2/memorization.py; tools/court_registration_v2/run_player_masking_sensitivity.py | No; historical/diagnostic |
| `outputs/court_registration_v2/real_court_memorization_20261109/stage_05_images/best_diagnostic.pt` | 45346463 | ImageNet ResNet18 frozen + multiscale4 heatmaps, diagnostic weights; custom_training | courtvision/court_registration_v2/learning.py:220; courtvision/court_registration_v2/memorization.py; tools/court_registration_v2/run_player_masking_sensitivity.py | No; historical/diagnostic |
| `outputs/court_registration_v2/real_court_memorization_20261109/stage_05_images/last_diagnostic.pt` | 45346463 | ImageNet ResNet18 frozen + multiscale4 heatmaps, diagnostic weights; custom_training | courtvision/court_registration_v2/learning.py:220; courtvision/court_registration_v2/memorization.py; tools/court_registration_v2/run_player_masking_sensitivity.py | No; historical/diagnostic |
| `outputs/court_registration_v2/research_registration_baseline_20261109/official/models/model_challenge.pth` | 58264589 | Official KaliCalib ResNet/non-local spatial court model; basketball_pretrained; CeCILL2.1 source | tools/court_registration_v2/run_kalicalib_reproduction.py; tools/evaluate_pretrained_court_models.py | No; historical/diagnostic |
| `outputs/court_registration_v2/research_registration_baseline_20261109/official/models/model_test.pth` | 58264589 | Official KaliCalib ResNet/non-local spatial court model; basketball_pretrained; CeCILL2.1 source | tools/court_registration_v2/run_kalicalib_reproduction.py; tools/evaluate_pretrained_court_models.py | No; historical/diagnostic |
| `outputs/pretrained_court_models_20261108/weights/kalicalib_model_test.pth` | 58264589 | Official KaliCalib ResNet/non-local spatial court model; basketball_pretrained; CeCILL2.1 source | tools/court_registration_v2/run_kalicalib_reproduction.py; tools/evaluate_pretrained_court_models.py | No; historical/diagnostic |
| `outputs/pretrained_court_models_20261108/weights/nolan_court_keypoints.pt` | 139407080 | Nolan basketball court YOLO keypoints; basketball_pretrained | tools/evaluate_pretrained_court_models.py | No; historical/diagnostic |
| `outputs/yolo11_court_feasibility_20261108/weights/openhoop_court_mobilenetv4_896x512.pt` | 5668267 | OpenHoop court MobileNetV4; basketball_pretrained | outputs/yolo11_court_feasibility_20261108/inference_provenance.json | No; historical/diagnostic |
| `outputs/yolo11_court_feasibility_20261108/weights/yolo11n_best.pt` | 7934664 | koppolusameer YOLO11n Pose 48 court keypoints; basketball_pretrained | outputs/yolo11_court_feasibility_20261108/inference_provenance.json | No; historical/diagnostic |

The pretrained ImageNet ResNet18 initialization is resolved by `courtvision/landmark_transfer.py:36` from the torchvision cache, not a court-trained checkpoint and not a backend runtime input. Selected/best/last files can be copies or separate optimization states;49files does not mean49 independent model designs. Old bare `best.pt` / `best_custom.pt` root references are absent, but the explicit demo YOLO path exists.

## 9. Annotations and calibration

These four concepts are separate:

1. **Ground-truth annotations:** human-reviewed features for learning or independent evaluation. Visibility and confirmation are separate. Existing v2 geometry includes optional lines/arcs/context; uncertain/occluded/out-of-frame features are not confident coordinate targets.
2. **Manual initialization:** the user supplies four visible named corners and confirms physical orientation for the chosen video/frame. This is not model training. The demo substitutes the existing reviewed Court A frame0 fixture after source/dimension checks.
3. **Saved calibration:** a confirmed service snapshot tied to the same source identity/native grid/reference frame. Loading it creates a new preview and requires confirmation; arbitrary other videos do not inherit it.
4. **Tracked homography:** estimated state at subsequent consecutive frames. It can be valid, rejected or require reinitialization. It is not automatically new verified annotation.

The backend does not require the old27/63/75-image datasets or optional annotation lines/arcs. User-supplied frontend corners replace the demo fixture. It does require all four initialization corners to be visible; a dataset label that legitimately omits an out-of-frame corner is valid annotation but insufficient for this four-point initialization method.

| Current v2 annotation JSON | Video/frame | Document metadata | Geometry / role |
| --- | --- | --- | --- |
| `data/court_registration_v2/annotations/img_7e6dd54e9e1526bb877c.json` | IMG_3110.MOV / 0 | reviewed; reviewer=xc; orientation.confirmed=True | unknown / unverified; exact selection governs use |
| `data/court_registration_v2/annotations/multicourt_test5_f000000.json` | test5.mp4 / 0 | reviewed; reviewer=xc; orientation.confirmed=True | unknown / unverified; exact selection governs use |
| `data/court_registration_v2/annotations/multicourt_test5_f000070.json` | test5.mp4 / 70 | reviewed; reviewer=xc; orientation.confirmed=True | unknown / unverified; exact selection governs use |
| `data/court_registration_v2/annotations/multicourt_test5_f000141.json` | test5.mp4 / 141 | reviewed; reviewer=xc; orientation.confirmed=True | unknown / unverified; exact selection governs use |
| `data/court_registration_v2/annotations/multicourt_test5_f000235.json` | test5.mp4 / 235 | reviewed; reviewer=xc; orientation.confirmed=True | unknown / unverified; exact selection governs use |
| `data/court_registration_v2/annotations/phase3a_all_angle2_2_f037588.json` | all(angle2) (2).MOV / 37588 | reviewed; reviewer=xc; orientation.confirmed=True | unknown / unverified; exact selection governs use |
| `data/court_registration_v2/annotations/phase3a_img3110_f000060.json` | IMG_3110.MOV / 60 | reviewed; reviewer=xc; orientation.confirmed=True | unknown / unverified; exact selection governs use |
| `data/court_registration_v2/annotations/phase3a_img3110_f000150.json` | IMG_3110.MOV / 150 | reviewed; reviewer=xc; orientation.confirmed=True | unknown / unverified; exact selection governs use |
| `data/court_registration_v2/annotations/phase3a_random_f000666.json` | random.MOV / 666 | reviewed; reviewer=xc; orientation.confirmed=True | unknown / unverified; exact selection governs use |
| `data/court_registration_v2/annotations/phase3b_test1_f000000.json` | test1.mp4 / 0 | reviewed; reviewer=xc; orientation.confirmed=True | unknown / unverified; exact selection governs use |
| `data/court_registration_v2/annotations/phase3b_test1_f000052_plane_20261109.json` | test1.mp4 / 52 | reviewed; reviewer=xc; orientation.confirmed=True | unknown / unverified; exact selection governs use |
| `data/court_registration_v2/annotations/phase3b_test1_f000086_plane_20261109.json` | test1.mp4 / 86 | reviewed; reviewer=xc; orientation.confirmed=True | unknown / unverified; exact selection governs use |
| `data/court_registration_v2/annotations/phase3b_test1_f000137_plane_20261109.json` | test1.mp4 / 137 | reviewed; reviewer=xc; orientation.confirmed=True | unknown / unverified; exact selection governs use |

**The locked frame52 and86 files are** `data/court_registration_v2/annotations/phase3b_test1_f000052_plane_20261109.json` and `phase3b_test1_f000086_plane_20261109.json` in the same folder. Do not replace them with an earlier draft inferred from a filename. Thirteen reviewed documents are present, but only11are in the locked8/3 bundle. A reviewed document is not automatically usage-cleared or sufficient for all-four evaluation. Inspect masks in the locked prepared bundle.

- Current anchor: `data/court_registration_v2/annotations/img_7e6dd54e9e1526bb877c.json`, IMG_3110 frame0; reviewer xc; physical end0 dark-blue padded basket, side0 the venue side that was foreground in the pilot. Do not globally swap labels for a new camera angle.
- Phase3A: IMG_3110 frames60/150, all(angle2)(2)37588, random666 in the table. Independently reviewed destination frames60/150 are the tracker accuracy evidence.
- Old metric H: `data/court_mapping/H_court_IMG3110.json`/`.npy` and `H_court_IMG_3111.json`/`.npy`. Their A/B/C/D order is baseline-upper, free-throw-upper, free-throw-lower, baseline-lower in the recorded view; they assume a15m-wide template. This is not the newer venue-relative normalized schema. IMG_3111 JSON still records a historical Downloads path. Backend does not load these.
- Old hoop/court references and analysis caches live in `data/fixed_camera/` and `outputs/integration/`, consumed by legacy `camera_alignment`/`shot_chart` workflows, not the new manual calibration service.
- Original A/B/C/D label tools/schema: `courtvision/landmark_annotations.py` and `data/court_landmarks/landmark_schema.json`. V2 geometry tool/schema: `tools/annotate_court_geometry.py`, `courtvision/court_registration_v2/core.py:63,141,148`, `half_court.py`.
- Nominal standards: `data/court_registration_v2/templates/FIBA_2024.json` and `NBA_2025_26.json` are templates, not measurement evidence for Court A/test5.
- Successful saved service calibration: `outputs/backend_mvp_20261110/demo/service/calibrations/c_d5b4929521ef4b039e74da12bc910197.json`. It is a service calibration record, not a training label.
- Per-frame tracked matrices: `outputs/backend_mvp_20261110/demo/frame_results.jsonl` and research `video_tracking/frame_registrations.json`.

Review/source confirmation and all hash matching remain enforced in `tools/run_backend_demo.py:91–116` and `service.py:64,106–185`. No annotation or gate was changed by this audit.

## 10. Output inventory and what to open

The full file list records every output file and producer/reference evidence. The table below selects the artifacts needed to inspect current behavior and the major historical experiments. “Producer” identifies verified source or saved execution evidence; where a historical shell invocation is not recorded, its exact arguments are **UNVERIFIED**, not invented.

| Artifact path(s) | Producer / command family | Source | Content / how to view |
| --- | --- | --- | --- |
| outputs/backend_mvp_20261110/demo/court_players_demo.mp4 | tools/run_backend_demo.py --video IMG_3110.MOV --end-frame 150 --weights notebooks/analytics/yolo11n.pt --output <new-dir> | IMG_3110 0–150 | Open in Windows video player;1500x540, camera + local court. Current result. |
| outputs/backend_mvp_20261110/demo/contact_sheet.jpg | same demo | IMG_3110 0/60/150 | Open image for quick current result. |
| outputs/backend_mvp_20261110/demo/frame_results.jsonl | same demo | IMG_3110 0–150 | One JSON/frame: H,footpoints,boxes,local positions,statuses. VSCode/Python; not CSV. |
| outputs/backend_mvp_20261110/demo/frame_000000.json; frame_000060.json; frame_000150.json | same demo | representative frames | Files share preceding demo directory; inspect JSON beside .jpg snapshots. |
| outputs/backend_mvp_20261110/demo/requests.json; summary.json; calibration_preview.jpg | same demo | anchor0 and run | Exact fixture requests and totals; names after semicolon share demo folder. |
| outputs/backend_mvp_20261110/implementation_report.html | implementation validation artifacts | Court A + synthetic tests | Browser report; integrity_check.json,baseline_regression.json,tracker_extraction.json alongside. |
| outputs/backend_http_validation_20261110/validation_report.html | tools/validate_backend_http.py + report_backend_mapping_validation.py | Court A + synthetic_cut.avi | Real TCP28 checks/198 requests; current frontend handoff evidence. |
| outputs/backend_http_validation_20261110/http_index.json; checks.json; http/ | tools/validate_backend_http.py | same | Recorded request/response pairs and endpoint checks; paths share validation directory. |
| outputs/backend_http_validation_20261110/frontend_handoff.html; replay_court_a.ps1 | same HTTP validation | Court A fixture | Browser checklist/PowerShell example; recorded session IDs are expired process-local state. |
| outputs/backend_http_validation_20261110/mapping_contact_sheet.jpg | tools/report_backend_mapping_validation.py | 0,43,60,74,118,150 | Accept/reject markers and court positions; compare near-horizon people/jumping footpoint. |
| outputs/backend_http_validation_20261110/visuals/frame_000_mapping.png; frame_060_mapping.png; frame_150_mapping.png | same mapping report | 0,60,150 | Open source/2D comparison; filenames share visuals directory. |
| outputs/backend_http_validation_20261110/mapping_quality.json; mapping_observations.json; court_a_frame_results.json | same HTTP/mapping tools | 0–150 | Numerical projection/extrapolation evidence; no independently measured player GT. |
| outputs/court_registration_v2/research_registration_baseline_20261109/REPORT.html | tools/court_registration_v2/report_research_registration.py | public samples + Court A | Research approach comparison and provenance. |
| outputs/court_registration_v2/research_registration_baseline_20261109/video_tracking/normalized_registration_demo.mp4 | tools/court_registration_v2/track_manual_court_baseline.py | IMG_3110 0–150 | Earlier baseline video; independent frame60/150 overlays and summary beside it. |
| outputs/court_registration_v2/research_registration_baseline_20261109/kalicalib/results.json | tools/court_registration_v2/run_kalicalib_reproduction.py | 3 public +5 CourtA, two models | Predicted keypoints,H,diagnostics; keypoints/overlay JPGs in same folder. |
| outputs/court_registration_v2/phase4b_no_augmentation_control_20261109/comparison/comparison.json | tools/court_registration_v2/compare_court_a_controls.py | 4 train +random666 | Matched ON/OFF metrics; no generalization claim. |
| outputs/court_registration_v2/phase4b_player_masking_sensitivity_20261109/summary.json | tools/court_registration_v2/run_player_masking_sensitivity.py | random666 | Mask/control sensitivity; visual artifacts in directory. |
| outputs/court_registration_v2/phase4b_top5_heatmap_analysis_20261109/analysis/summary.json | tools/court_registration_v2/analyze_top5_court_heatmaps.py | random666 | Top5 oracle recall; figures/peak records alongside. |
| outputs/court_landmark_cnn/first_20261102/; v2_20261103/; resnet18_transfer_20261108/ | respective train/run scripts in Section5 | old frozen63/75 releases | Checkpoints,history/config,train/validation/test metrics as applicable,overlays. Paths share court_landmark_cnn parent. |
| outputs/resnet18_split_diagnosis_20261108/REPORT.html | outputs/resnet18_split_diagnosis_20261108/report.py | old transfer splits +2unused same-court images | Exact-image inventory,group/angle errors,collapse evidence. |
| outputs/pretrained_court_models_20261108/REPORT.html; outputs/yolo11_court_feasibility_20261108/REPORT.html | local inference/report scripts | recorded local/public samples | Historical court-model feasibility, schema/identity failures. |
| outputs/court_mask_geometry_benchmark_20261108/; outputs/court_corner_identity_20261108/ | tools/benchmark_court_mask_geometry.py; tools/run_court_corner_identity.py | 19 mask examples | Oracle-vs-automatic geometry/identity; not a trained segmentation model. |
| outputs/integration/shooter_identity_validation/validation_summary.json | old shot-chart pipeline/validation | IMG_3111 0–1799 | 6/8shotmapping evidence, separate from backend171person observations. |
| outputs/integration/notebook_exports/; outputs/player_mapping/ | legacy notebook export/render code | IMG_3110,IMG_3111 and synthetic clips | Earlier MP4/CSV/JSON, not latest backend. Exact filenames in derivative table below. |
| outputs/new_basketball_dataset_preview/ | preview frame_samples/video_metadata manifests | 10 new CourtA recordings inclZIP | Native frames/contact sheets/CSV/JSON; no automated labels. |

### All35 derived/proxy/fixture video files

These are outputs, not additional physical-court recordings. Size and reference evidence are in JSON `video_files` / `files`. HTTP synthetic upload is a copied test fixture; format variants are resolver tests.

| Exact video path | Type/parent evidence |
| --- | --- |
| `outputs/backend_http_validation_20261110/synthetic_cut.avi` | HTTP synthetic fixture |
| `outputs/backend_http_validation_20261110/server_storage/uploads/fd443e12492646ca867a59668c88b31d_synthetic_cut.avi` | HTTP synthetic fixture |
| `outputs/backend_mvp_20261110/demo/court_players_demo.mp4` | Current demo |
| `outputs/court_registration_v2/research_registration_baseline_20261109/video_tracking/normalized_registration_demo.mp4` | Research tracking demo |
| `outputs/integration/new_video_validation/new_complete_clip.MOV` | Legacy export/proxy or generated workflow/path fixture |
| `outputs/integration/notebook_exports/IMG_3110_20261101T164334Z_a22ed2f87a/export_20261101T164336Z_e20cec8d90/video_and_court.mp4` | Legacy export/proxy or generated workflow/path fixture |
| `outputs/integration/notebook_exports/IMG_3110_20261101T164647Z_8c7664d8c7/export_20261101T164647Z_dc59201987/video_and_court.mp4` | Legacy export/proxy or generated workflow/path fixture |
| `outputs/integration/notebook_exports/IMG_3110_20261101T165006Z_8ff690b4ca/export_20261101T165006Z_0f1b8170e3/video_and_court.mp4` | Legacy export/proxy or generated workflow/path fixture |
| `outputs/integration/notebook_exports/IMG_3111_20261101T164418Z_8a8e5c209a/export_20261101T164420Z_09cefec5a2/video_and_court.mp4` | Legacy export/proxy or generated workflow/path fixture |
| `outputs/integration/notebook_exports/IMG_3111_20261101T164744Z_4e869cd35c/export_20261101T164751Z_4b94ba78ac/video_and_court.mp4` | Legacy export/proxy or generated workflow/path fixture |
| `outputs/integration/notebook_exports/IMG_3111_20261101T165016Z_bf96ee37fb/export_20261101T165016Z_ed7ed24033/video_and_court.mp4` | Legacy export/proxy or generated workflow/path fixture |
| `outputs/integration/notebook_exports/IMG_3111_20261101T171254Z_8202dd35f7/export_20261101T171254Z_fca781ef80/video_and_court.mp4` | Legacy export/proxy or generated workflow/path fixture |
| `outputs/integration/notebook_exports/IMG_3111_20261102T061649Z_5baeaa347f/export_20261102T061723Z_f673e3bbb5/video_and_court.mp4` | Legacy export/proxy or generated workflow/path fixture |
| `outputs/integration/notebook_exports/IMG_3111_20261102T065044Z_277169e634/export_20261102T065044Z_2ca677e7ec/video_and_court.mp4` | Legacy export/proxy or generated workflow/path fixture |
| `outputs/integration/notebook_exports/IMG_3111_20261102T082951Z_171ced475e/export_20261102T082951Z_349f767648/video_and_court.mp4` | Legacy export/proxy or generated workflow/path fixture |
| `outputs/integration/notebook_exports/IMG_3111_20261102T083640Z_400770ef04/export_20261102T083640Z_e72b8dfa51/video_and_court.mp4` | Legacy export/proxy or generated workflow/path fixture |
| `outputs/integration/notebook_exports/IMG_3111_20261102T105851Z_3cb7a5194e/export_20261102T105851Z_04e95320ab/video_and_court.mp4` | Legacy export/proxy or generated workflow/path fixture |
| `outputs/integration/notebook_exports/IMG_3111_20261102T114000Z_458c1ceb9e/export_20261102T114000Z_b3f780f28a/video_and_court.mp4` | Legacy export/proxy or generated workflow/path fixture |
| `outputs/integration/notebook_exports/new_complete_clip_20261102T083040Z_306fd10c59/export_20261102T083043Z_80f069b022/video_and_court.mp4` | Legacy export/proxy or generated workflow/path fixture |
| `outputs/integration/notebook_exports/new_complete_clip_20261102T083808Z_71b50ed1cf/export_20261102T083809Z_0c61fb82df/video_and_court.mp4` | Legacy export/proxy or generated workflow/path fixture |
| `outputs/integration/notebook_exports/new_complete_clip_20261102T083941Z_6842b56d34/export_20261102T083941Z_d30d9a818f/video_and_court.mp4` | Legacy export/proxy or generated workflow/path fixture |
| `outputs/integration/video_paths_validation/formats/actual.AVI` | Legacy export/proxy or generated workflow/path fixture |
| `outputs/integration/video_paths_validation/formats/actual.MOV` | Legacy export/proxy or generated workflow/path fixture |
| `outputs/integration/video_paths_validation/formats/actual.MP4` | Legacy export/proxy or generated workflow/path fixture |
| `outputs/integration/video_paths_validation/formats/actual.mpeg` | Legacy export/proxy or generated workflow/path fixture |
| `outputs/integration/video_paths_validation/formats/actual.mpg` | Legacy export/proxy or generated workflow/path fixture |
| `outputs/integration/video_proxies/855ec052ccf78923/frames_0_179.mp4` | Legacy export/proxy or generated workflow/path fixture |
| `outputs/integration/video_proxies/9d5cefded6059f30/frames_0_299.mp4` | Legacy export/proxy or generated workflow/path fixture |
| `outputs/integration/video_proxies/9d5cefded6059f30/frames_0_59.mp4` | Legacy export/proxy or generated workflow/path fixture |
| `outputs/integration/video_proxies/e6536106024e41e9/frames_0_1799.mp4` | Legacy export/proxy or generated workflow/path fixture |
| `outputs/integration/video_proxies/e6536106024e41e9/frames_0_1850.mp4` | Legacy export/proxy or generated workflow/path fixture |
| `outputs/integration/video_proxies/e6536106024e41e9/frames_0_299.mp4` | Legacy export/proxy or generated workflow/path fixture |
| `outputs/integration/video_proxies/e6536106024e41e9/frames_0_59.mp4` | Legacy export/proxy or generated workflow/path fixture |
| `outputs/player_mapping/IMG3110_player_mapping_preview.mp4` | Legacy export/proxy or generated workflow/path fixture |
| `outputs/player_mapping/IMG_3111_player_mapping_preview.mp4` | Legacy export/proxy or generated workflow/path fixture |

## 11. Environment and exact commands

CLI interpreter:

`D:\SIT\SIT_Y2\TRI1\AAI-3001-CVandDL\AAI_PROJECT\deeplearning\.venv\Scripts\python.exe`

Verified Python: **3.14.0, Windows AMD64**. Historical notebook CUDA logs do not describe the current CPU PyTorch environment. Versions below are installed-package metadata; no checkpoint was loaded during the audit.

| Package in project .venv | Verified version |
| --- | --- |
| numpy | 2.5.4 |
| opencv-python | 4.14.0.94 |
| torch | 2.15.0 |
| torchvision | 0.29.2 |
| ultralytics | 8.4.197 |
| matplotlib | 3.11.2 |
| pandas | 2.3.3 |
| ipykernel | 7.4.0 |
| jupyter-client | 8.10.0 |
| ipywidgets | 8.1.9 |
| ipympl | NOT INSTALLED |
| notebook | NOT INSTALLED |
| jupyterlab | NOT INSTALLED |
| jsonschema | 4.26.0 |
| httpx | 0.28.1 |

Separate HTTP interpreter: `outputs/backend_mvp_20261110/runtime/Scripts/python.exe`. It has FastAPI0.162.2, Uvicorn0.54.0, Pydantic2.14.3, Starlette1.10.0. FastAPI is absent from the base .venv. This runtime links project dependencies through a .pth file; copying it alone to another computer is not portable.

Requirements: `requirements.txt` (CV/common), `requirements-backend.txt` (HTTP), `requirements-video.txt` (separate classifier). Use the explicit interpreters rather than global python/uvicorn.

### 11.1 View the current output immediately

In VSCode PowerShell:

```powershell
Set-Location 'D:\SIT\SIT_Y2\TRI1\AAI-3001-CVandDL\AAI_PROJECT\deeplearning'
Invoke-Item '.\outputs\backend_mvp_20261110\demo\court_players_demo.mp4'
Invoke-Item '.\outputs\backend_http_validation_20261110\validation_report.html'
Invoke-Item '.\outputs\backend_http_validation_20261110\mapping_contact_sheet.jpg'
Get-Content '.\outputs\backend_mvp_20261110\demo\frame_000060.json'
```

### 11.2 Reproduce the existing demo

The actual CLI permits only reviewed IMG_3110 and end-frame0–150. It uses the verified anchor's coordinates/reviewer, source hash and permission record. It is not a generic new-video CLI.

```powershell
Set-Location 'D:\SIT\SIT_Y2\TRI1\AAI-3001-CVandDL\AAI_PROJECT\deeplearning'
$demoOutput = 'outputs/backend_demo_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
& .\.venv\Scripts\python.exe -B .\tools\run_backend_demo.py --video IMG_3110.MOV --end-frame 150 --weights notebooks/analytics/yolo11n.pt --output $demoOutput
Invoke-Item (Join-Path $demoOutput 'court_players_demo.mp4')
```

An existing output directory is rejected; choose a new name if rerunning in the same second. Outputs include video/contact sheet, preview, requests, summary, frame JSON/JPG, JSONL and `service/` calibration/run storage. The CLI bootstraps ROOT. Omitting `--weights` means no configured person detector. The short fixture cap is explicit; the general service has no silent frame cap. Argument evidence: `tools/run_backend_demo.py:75–85`.

### 11.3 Start the FastAPI backend

```powershell
Set-Location 'D:\SIT\SIT_Y2\TRI1\AAI-3001-CVandDL\AAI_PROJECT\deeplearning'
$env:COURTVISION_PLAYER_WEIGHTS = (Resolve-Path '.\notebooks\analytics\yolo11n.pt').Path
& .\outputs\backend_mvp_20261110\runtime\Scripts\python.exe -X utf8 -B -m uvicorn courtvision.backend.http_api:create_app --factory --host 127.0.0.1 --port 8000 --workers 1
```

Use a second terminal for HTTP requests; Ctrl+C stops the server. Default storage: `outputs/backend_sessions/`; optional `COURTVISION_BACKEND_STORAGE` overrides it. Service output is JSON/JSONL and calibrations, not automatic MP4/CSV. A single worker is required for process-local session state.

Swagger: `http://127.0.0.1:8000/docs`. Contract: `docs/COURTVISION_FRONTEND_API.md`. Actual routes (`http_api.py:116–180`):

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | /health | health/version |
| GET | /schemas/frame-result | result JSON schema |
| POST | /videos?filename=... | raw binary upload, not multipart;8 GiB configured cap |
| POST | /sessions | video_source |
| GET | /sessions/{sid} | metadata/calibration/progress |
| GET | /sessions/{sid}/frames/{frame_index} | encoded image + native/display grid |
| POST | /sessions/{sid}/calibration/preview | frame_index,four_points,orientation,max_width |
| POST | /sessions/{sid}/calibration/confirm | preview_id,reviewer,orientation_confirmed:true |
| POST | /sessions/{sid}/process | end_frame inclusive;202background job; optional external detections |
| GET | /sessions/{sid}/results/{frame_index} | per-frame H/players/status |
| POST | /sessions/{sid}/calibrations | persist confirmed calibration |
| POST | /sessions/{sid}/calibrations/{calibration_id}/load | same-video verification; new preview/confirmation |

HTTP reads are restricted to configured roots (default `data/videos/` and upload storage); local CORS supports ports3000/5173. No production authentication/durable queue/multiworker session guarantee is established.

Verified example bodies: `outputs/backend_mvp_20261110/demo/requests.json`. Recorded request/response pairs: `outputs/backend_http_validation_20261110/http_index.json` and `http/`. Existing replay: `outputs/backend_http_validation_20261110/replay_court_a.ps1`. Old session IDs are ephemeral; obtain new IDs.

```powershell
$api = 'http://127.0.0.1:8000'
$session = Invoke-RestMethod -Method Post -Uri "$api/sessions" -ContentType 'application/json' -Body '{"video_source":"IMG_3110.MOV"}'
$session.session_id
```

Preview must precede confirmation; processing follows confirmation. On tracking failure, stop showing current coordinates, choose a suitable new reference frame, supply new four-point geometry with the same physical anchors, preview and explicitly confirm. A new run starts there; the uncalibrated prefix is disclosed.

Use `registration.valid` and `reinitialization_required` before drawing H. Player states are `mapped` / `mapped_extrapolated` / `rejected`. Rejected `court_xy` is null, not(0,0). Actual detector identity is per-frame `detection.source`; the saved job summary can retain the default `detection_source="external"` despite local YOLO inference. This known reporting discrepancy is documented by HTTP validation.

### 11.4 Existing test evidence

Saved MVP evidence records26 passing tests (20 backend +6 registration), five unchanged extracted tracker definitions and maximum regression difference≈1.525e-12 px. Saved HTTP evidence records28/28 checks,198actual TCPrequests and225 protected files unchanged. These are **previous execution results**, not tests rerun in this audit.

Suites: `tests/test_backend_mvp.py`, `tests/court_registration_v2/test_research_registration.py`. Producers: `tools/validate_backend_http.py`, `tools/report_backend_mapping_validation.py`. Running these can create fixtures/results; this audit did not do so.

## 12. VSCode/Jupyter testing guide

### What you can do now

1. Open the repository root in VSCode.
2. View the existing video/contact sheet/HTML report using Section11.1; no kernel needed.
3. Inspect frame0/60/150JSON beside the JPGs. Compare native footpoint, tracked paint corners, normalized position and extrapolation/rejection reason.
4. Reproduce the pipeline with Section11.2. That command uses reviewed Court A calibration, not four new clicks.
5. For API exploration, use Section11.3, Swagger and the saved replay. A new video requires its **own** four visible corners and physical orientation; never copy Court A's numerical points.
6. For static geometry only, inspect `notebooks/court_registration_v2/01_ground_truth_calibration.ipynb`. Avoid Run All on old training notebooks.

VSCode kernel: select exact `.venv\Scripts\python.exe`. ipykernel is installed; VSCode can use it without a browser Jupyter server. notebook/jupyterlab are absent, so do not assume `jupyter notebook` works. ipywidgets is installed; ipympl is absent. A saved kernel display name is not proof of interpreter resolution.

### Proposed notebook — not created

Proposed path: `notebooks/backend/CourtVision_Backend_MVP_Walkthrough.ipynb`.

No such file was created. It should wrap existing backend functions:

| Section | Existing operation | Interaction/output |
| --- | --- | --- |
| Root/kernel | Find ROOT from cwd/parents; add sys.path **before** courtvision imports | Print interpreter/root |
| Video picker | video_paths.available_videos/resolve_video_path | One allowed filename, metadata/range |
| Service | CourtVisionService(storage_directory,player_weights=...) | New output directory, detector availability |
| Reference frame | create_session; get_frame(sid,index,max_width=None) | Native image/dimensions |
| Manual points | Proposed4-click UI with exact backend names | Physical end/side anchors; no guessed semantic identity |
| Preview | preview_calibration(sid,index,points,orientation) | Show returned overlay; wait for human review |
| Confirmation | confirm_calibration; save_calibration | Explicit reviewer/true confirmation, never automatic |
| Processing | process_video(...background=True); poll get_session | Explicit short range first; stop on failure |
| Results | get_frame_results; optional FRAME_RESULT_SCHEMA validation | H/boxes/footpoints/positions/warnings |
| Render | tools.run_backend_demo.render + OpenCV VideoWriter | Reuse existing2-panel drawing; no duplicate geometry |
| Tables/export | pandas.json_normalize on player rows | Optional new CSV preserving null/status/frame/time/IDs |
| Replay/close | File links/optional IPython Video; service.close | Output paths, executor cleanup, explicit failures |

Verified API sketch for this **future** wrapper; not an executed notebook:

```python
from pathlib import Path
import sys
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
            if (p / "courtvision" / "backend" / "service.py").is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from courtvision import video_paths
from courtvision.backend import CourtVisionService
from tools.run_backend_demo import render

# Variables below come from user selection, not copied across videos.
service = CourtVisionService(storage_directory,
    player_weights=ROOT / "notebooks/analytics/yolo11n.pt")
session = service.create_session(video_paths.resolve_video_path(video_name))
sid = session["session_id"]
reference = service.get_frame(sid, reference_index, max_width=None)
preview = service.preview_calibration(sid, reference_index, points, orientation)
# Display the preview and WAIT for explicit human confirmation.
service.confirm_calibration(sid, preview_id=preview["preview_id"],
    reviewer=reviewer, orientation_confirmed=True)
service.save_calibration(sid)
service.process_video(sid, end_frame=end_frame, background=True)
# Poll get_session(sid); retrieve available get_frame_results(sid,index).
# Reinitialize at a new reviewed frame on failure.
# render(frame,result) supplies the existing side-by-side image.
# service.close() when finished.
```

The missing notebook glue is manual-point interaction. A future Matplotlib-widget callback needs ipympl (not installed), or a small OpenCV desktop click collector can use installed OpenCV. Neither is claimed to exist as a backend notebook widget. `tools/annotate_court_geometry.py` is the existing general v2 desktop annotator, not this proposed interface.

**Coordinate scaling:** use returned native/display metadata (`contracts.py:63`). Encoded display pixel-centre→native: x=(display_x+.5)*scale_x−.5, likewise y. Browser edge-relative click→native: subtract actual image-content offset including letterbox, multiply native/content scale, then−.5. Do not send panel coordinates. Native encoded resolution avoids encoder resize, not CSS scaling.

Plot local square[0,1]² and wider permitted support separately. u=side0→side1; v=baseline→free-throw; renderer flips screen y only. Do not clip extrapolated positions into the square.

Current backend returns JSON/JSONL. CSV export is proposed notebook glue, not an existing HTTP endpoint. IPython Video playback of OpenCV mp4v is browser-dependent; external Windows playback/file links are the fallback. No Jupyter playback test is claimed.

## 13. Current versus historical

| Concern | Current backend | Historical/research |
| --- | --- | --- |
| Calibration | Human4named visible corners + confirmation | Metric A/B/C/D files, CNN/court-pose hypotheses |
| Units | Unitless local paint reference | Some old court_utils outputs assume15m/FIBA geometry |
| Tracking | Guarded LK/RANSAC; reject/reinitialize | camera_alignment anchors, annotation propagation, learned H |
| Players | Explicit local YOLO; bbox bottomcenter | Legacy identity and shooter association |
| Identity | Null unless external ID supplied | Separate stable-ID experiment |
| Shots/scoring | Not executed | Teammate pipeline/core/scoring/shot_chart |
| Training | None at runtime | U-Net/ResNet/DeepLab/trajectory/video-classifier history |
| Rendering | run_backend_demo.render | Legacy video_rendering/notebook viewers |
| Interface | Python service/FastAPI/fixture CLI | Old shot chart and training notebooks |

Importing shared I/O is not integrating the whole historical pipeline. No code was removed or refactored.

## 14. Blockers and limitations

### Confirmed practical gaps

- No latest end-to-end backend notebook; CLI/API work without one.
- Integration fresh-kernel import fails from notebook directory without root bootstrap; CLI inserts ROOT.
- Saved shot-notebook Q9 fails for missing video_test_5 court references, as intended. This is not a new-backend failure.
- HTTP needs the existing isolated runtime and one worker; bare base-venv Uvicorn is not the verified command.
- Person detection needs explicit existing YOLO weights; root best.pt/best_custom.pt references are absent. Honest degraded mode is detector_unavailable.
- Official8/3CNN training remains blocked by test1/test5 ML usage evidence. Court independence was resolved from existing evidence; no need to request exact addresses again.
- Old practice media/classifier outputs are missing, blocking historical replays rather than the current demo.
- README's “only active Colab/six notebooks” guidance predates the backend/current13 notebooks.

### Accuracy/scope limits

- Four fitted points can fit tightly with incorrect identities; confirmation remains essential.
- Court dimensions are unverified: no metres, physical speed/distance or regulation full-court claim.
- All151 accepted demo projections extrapolate beyond paint; expected for footpoints beyond free throw, not proof of accuracy.
- Bboxes include bystanders; bottomcenter is imperfect for jumps/occlusion. No independent player-position ground truth.
-20near-horizon rejection cases are deliberate safety behavior; do not fill them with fabricated coordinates.
- No stable player IDs in the active path; rendered detection numbers are per-frame.
- Only5.03 seconds of guarded continuous real video are established. Long-video/live-camera reliability is unverified.
- FrameProcessor accepts timestamped frames, but live acquisition/latency is untested.
- Session state is per-process; no production authentication/durable queue/multiworker support claimed.
- KaliCalib failed the local domain. CNN training loss/memorization is not automatic calibration proof.
- Stock usage, external augmentation/venue overlap and previously inspected old test sets remain limitations. Protected held-out content was not opened.

### Nonblocking reporting/history issues

- Run-summary detection_source may retain default external; actual per-frame detection.source is authoritative.
- Old anchor description text can retain “pending” language despite true review/confirmation fields; use actual metadata.
- Downloads/another developer's C: paths remain in historical calibration/notebooks; current resolver does not rewrite provenance.
- `outputs/video_classifier_local/runs/df16007108f5` and `outputs/colab_video_classifier_setup/courtvision_video_colab_setup.zip` are absent. JSON unresolved-literal hits also include dynamic/examples, not all genuine errors.

**No confirmed missing local asset prevents the existing Court A demo.** No fixes were attempted in this audit.

## 15. Recommended next action

**Open `outputs/backend_mvp_20261110/demo/court_players_demo.mp4`**, with `outputs/backend_http_validation_20261110/mapping_contact_sheet.jpg` beside it. Inspect frame60JSON to connect the native footpoint, normalized coordinates and extrapolation warning.

After reviewing that result, the smallest useful implementation task is the thin notebook wrapper proposed in Section12. Reuse the service/tracker/detector/renderer and add only selection/manual-point/preview controls. No new architecture, training or data collection is needed to inspect this MVP.

Only the two requested audit documents were created/updated; no implementation, annotation, checkpoint, existing output, gate or teammate module changed. No commit/push.

## Appendix A. Maintained source/configuration inventory

Every data/output leaf is indexed in JSON. Below are maintained Python files. Up to4direct static importers are shown; complete import/reference locations are in JSON. No importer does not prove unused: scripts/tests may execute directly. Purpose uses module docstrings where available.

| Exact Python path | Purpose | Runtime role/classification | Direct static importers |
| --- | --- | --- | --- |
| `shotannotation.py` | Project support file; not established as current backend runtime | other_project_support | Direct entrypoint/test or no resolved importer; see references |
| `courtvision/basic_detector.py` | Explicit COCO demo adapter; the team's detector and scorers remain unchanged. | legacy_or_separate_pipeline | courtvision/player_mapping.py; courtvision/shot_chart.py; courtvision/video_workflow.py; notebooks/integration/CourtVision_Video_to_2D_Shot_Chart.ipynb … JSON |
| `courtvision/camera_alignment.py` | Reviewed half-court anchors and conservative, bidirectional planar alignment. | legacy_or_separate_pipeline | courtvision/landmark_annotations.py; courtvision/video_workflow.py; notebooks/integration/CourtVision_Integration_Diagnostics.ipynb; notebooks/integration/CourtVision_Video_to_2D_Shot_Chart.ipynb … JSON |
| `courtvision/core.py` | Thin adapter around the user's fine-tuned YOLO11 checkpoint. | Only Detection validation/floor_contact; not ball/hoop/shot algorithms | courtvision/basic_detector.py; courtvision/hoop_recovery.py; courtvision/pipeline.py; courtvision/player_mapping.py … JSON |
| `courtvision/corner_identity.py` | Experimental contextual identity resolver; no landmark labels or manual cues. | experimental | tests/test_corner_identity.py; tools/run_court_corner_identity.py |
| `courtvision/court_utils.py` | Shared half-court drawing and fixed-camera calibration utilities. | Imported via shared I/O; no backend calls to processing/training functions | .cache/court_refactor/tracking_executed.ipynb; courtvision/camera_alignment.py; courtvision/landmark_annotations.py; courtvision/shot_chart.py … JSON |
| `courtvision/evaluation.py` | Evaluate manually aligned shot IDs; never infer labels from predictions. | legacy_or_separate_pipeline | notebooks/archive/scoring/CourtVision_Scoring_Tracking_Experiments.ipynb; outputs/integration/notebook_rebuild_validation/before/notebooks/archive/scoring/CourtVision_Scoring_Tracking_Experiments.ipynb; outputs/integration/notebook_rebuild_validation/before/tests/test_courtvision.py; tests/test_courtvision.py |
| `courtvision/features.py` | Hoop-relative shot sequences and session-level dataset integrity checks. | legacy_or_separate_pipeline | notebooks/archive/detection/CourtVision_Detection_Data_Experiments.ipynb; notebooks/archive/scoring/CourtVision_Scoring_Tracking_Experiments.ipynb; outputs/integration/notebook_rebuild_validation/before/notebooks/archive/detection/CourtVision_Detection_Data_Experiments.ipynb; outputs/integration/notebook_rebuild_validation/before/notebooks/archive/scoring/CourtVision_Scoring_Tracking_Experiments.ipynb … JSON |
| `courtvision/hoop_recovery.py` | Optional tracking-aware, two-stage ball recovery near the hoop. | Imported via shared I/O; no backend calls to processing/training functions | courtvision/pipeline.py; outputs/integration/notebook_rebuild_validation/before/tests/test_hoop_recovery.py; tests/test_hoop_recovery.py |
| `courtvision/landmark_annotations.py` | Versioned landmark datasets and annotation state, independent of inference. | experimental | courtvision/landmark_cnn.py; courtvision/landmark_transfer.py; data/court_landmarks/batches/new_recordings_20261108/prepare_batch.py; outputs/court_landmarks_validation/20261102_preparation/record_findings.py … JSON |
| `courtvision/landmark_augmentation.py` | Conservative TRAIN-only augmentation for the isolated landmark experiment. | experimental | courtvision/court_registration_v2/augmentation.py; outputs/court_landmark_cnn/resnet18_transfer_20261108/source/train_court_landmarks.py; outputs/court_landmark_cnn/v2_20261103/controls/20261103/source/train_court_landmarks.py; outputs/court_landmark_cnn/v2_20261103/controls/20261104/source/train_court_landmarks.py … JSON |
| `courtvision/landmark_cnn.py` | Small experimental A/B/C/D heatmap CNN, independent of CourtVision inference. | experimental | courtvision/landmark_augmentation.py; courtvision/landmark_transfer.py; courtvision/court_registration_v2/augmentation.py; courtvision/court_registration_v2/learning.py … JSON |
| `courtvision/landmark_transfer.py` | Isolated ImageNet ResNet18 landmark experiment; no pipeline integration. | experimental | courtvision/court_registration_v2/augmentation.py; courtvision/court_registration_v2/learning.py; courtvision/court_registration_v2/memorization.py; courtvision/court_registration_v2/phase4.py … JSON |
| `courtvision/mask_geometry.py` | Experimental mask geometry, independent of the integration pipeline. | experimental | tests/test_mask_geometry.py; tools/benchmark_court_mask_geometry.py; tools/run_court_corner_identity.py |
| `courtvision/models.py` | Small student-written trajectory classifiers. Output order: MADE, MISS. | legacy_or_separate_pipeline | notebooks/archive/CourtVision_Early_Diagnostics.ipynb; notebooks/archive/scoring/CourtVision_Scoring_Tracking_Experiments.ipynb; outputs/integration/notebook_rebuild_validation/before/notebooks/archive/CourtVision_Early_Diagnostics.ipynb; outputs/integration/notebook_rebuild_validation/before/notebooks/archive/scoring/CourtVision_Scoring_Tracking_Experiments.ipynb … JSON |
| `courtvision/pipeline.py` | Fixed-camera shot windows built on the preserved tracker/geometric baseline. | Imported via shared I/O; no backend calls to processing/training functions | courtvision/basic_detector.py; courtvision/features.py; courtvision/practice_candidate.py; courtvision/review.py … JSON |
| `courtvision/player_identity.py` | Video-scoped person identities, independent of the teammate's ball tracker. | legacy_or_separate_pipeline | courtvision/player_mapping.py; courtvision/shooter_association.py; courtvision/shot_chart.py; notebooks/integration/CourtVision_Video_to_2D_Shot_Chart.ipynb … JSON |
| `courtvision/player_mapping.py` | Real player observations and original-pixel ground-contact projection. | legacy_or_separate_pipeline | courtvision/camera_alignment.py; courtvision/player_identity.py; courtvision/video_rendering.py; notebooks/integration/CourtVision_Video_to_2D_Shot_Chart.ipynb … JSON |
| `courtvision/practice_candidate.py` | Reproduce the tested practice candidate from existing caches. | legacy_or_separate_pipeline | notebooks/archive/detection/CourtVision_Detection_Data_Experiments.ipynb; notebooks/archive/scoring/CourtVision_Geometric_Evaluation_History.ipynb; notebooks/archive/scoring/CourtVision_Scoring_Tracking_Experiments.ipynb; outputs/integration/notebook_rebuild_validation/before/notebooks/archive/detection/CourtVision_Detection_Data_Experiments.ipynb … JSON |
| `courtvision/retry.py` | Selective ball-detection retries used by the video pipeline. | Imported via shared I/O; no backend calls to processing/training functions | courtvision/basic_detector.py; courtvision/hoop_recovery.py; courtvision/pipeline.py; courtvision/practice_candidate.py … JSON |
| `courtvision/review.py` | Phase 6.20 baseline audit using saved detections; no YOLO inference. | legacy_or_separate_pipeline | notebooks/archive/scoring/CourtVision_Scoring_Tracking_Experiments.ipynb; outputs/integration/notebook_rebuild_validation/before/notebooks/archive/scoring/CourtVision_Scoring_Tracking_Experiments.ipynb |
| `courtvision/scoring.py` | Development scoring candidates verified against the saved checkpoint. | Imported via shared I/O; no backend calls to processing/training functions | courtvision/pipeline.py; notebooks/archive/scoring/CourtVision_Scoring_Tracking_Experiments.ipynb; outputs/integration/notebook_rebuild_validation/before/notebooks/archive/scoring/CourtVision_Scoring_Tracking_Experiments.ipynb |
| `courtvision/shooter_association.py` | Release evidence for existing shot events; never creates or rescores a shot. | legacy_or_separate_pipeline | courtvision/shot_chart.py; outputs/integration/shooter_identity_validation/validate_actual.py; tests/test_shooter_association.py |
| `courtvision/shot_chart.py` | Join the existing pipeline's predictions to reviewed court locations. | Only inspect_video/read_frame; not run_analysis/scoring/export | courtvision/basic_detector.py; courtvision/camera_alignment.py; courtvision/player_identity.py; courtvision/player_mapping.py … JSON |
| `courtvision/video_classifier.py` | Learned shot outcome models. Label order here is 0=missed, 1=made. | legacy_or_separate_pipeline | outputs/integration/notebook_rebuild_validation/before/tests/test_video_classifier.py; scripts/train_video_classifier.py; tests/test_video_classifier.py |
| `courtvision/video_paths.py` | Project-local video discovery and resolution, independent of the working directory. | Project path resolution | shotannotation.py; courtvision/landmark_annotations.py; courtvision/shot_chart.py; courtvision/backend/http_api.py … JSON |
| `courtvision/video_rendering.py` | Standard Python rendering, reviewed-shot provenance and MP4/PNG/CSV export. | legacy_or_separate_pipeline | notebooks/integration/CourtVision_Video_to_2D_Shot_Chart.ipynb; outputs/integration/new_video_validation/full_preflight_executed.ipynb; outputs/integration/new_video_validation/new_calibrated_executed.ipynb; outputs/integration/new_video_validation/new_complete_executed.ipynb … JSON |
| `courtvision/video_workflow.py` | Full-video scope, prerequisite checks and progress for the notebook. | legacy_or_separate_pipeline | courtvision/player_mapping.py; courtvision/video_rendering.py; notebooks/integration/CourtVision_Video_to_2D_Shot_Chart.ipynb; outputs/integration/new_video_validation/full_preflight_executed.ipynb … JSON |
| `courtvision/__init__.py` | CourtVision fixed-camera basketball analytics. | Package initialization | courtvision/basic_detector.py; courtvision/player_identity.py; courtvision/player_mapping.py; courtvision/practice_candidate.py … JSON |
| `courtvision/backend/contracts.py` | Versioned JSON contracts and validation independent of HTTP/Pydantic. | Current service/adapter; Section7 source calls | courtvision/backend/http_api.py; courtvision/backend/processor.py; courtvision/backend/service.py; tests/test_backend_mvp.py … JSON |
| `courtvision/backend/detection.py` | Adapters for existing detector objects, explicit local YOLO weights, or external boxes. | Current service/adapter; Section7 source calls | courtvision/backend/processor.py; courtvision/backend/service.py; tests/test_backend_mvp.py; tools/court_registration_v2/track_manual_court_baseline.py |
| `courtvision/backend/http_api.py` | Optional localhost HTTP adapter. Computer vision remains in CourtVisionService. | Current service/adapter; Section7 source calls | tests/test_backend_mvp.py |
| `courtvision/backend/processor.py` | Timestamped-frame engine shared by file sessions and a future camera adapter. | Current service/adapter; Section7 source calls | courtvision/backend/service.py; tests/test_backend_mvp.py |
| `courtvision/backend/service.py` | Session/calibration persistence and bounded-memory video processing service. | Current service/adapter; Section7 source calls | courtvision/backend/http_api.py |
| `courtvision/backend/__init__.py` | Framework-independent CourtVision registration and player-mapping service. | Current service/adapter; Section7 source calls | tests/test_backend_mvp.py; tools/run_backend_demo.py |
| `courtvision/court_registration_v2/augmentation.py` | Phase 4B: deterministic, training-only image/coordinate augmentation. | experimental | courtvision/court_registration_v2/learning.py; courtvision/court_registration_v2/phase4.py; outputs/court_registration_v2/phase4b_no_augmentation_control_20261109/runner_before.py; tests/court_registration_v2/test_augmentation.py … JSON |
| `courtvision/court_registration_v2/core.py` | Native-pixel annotations, explicit court templates and checked homography. | Generic JSON/hash and fit_homography | courtvision/backend/contracts.py; courtvision/backend/detection.py; courtvision/backend/service.py; courtvision/court_registration_v2/augmentation.py … JSON |
| `courtvision/court_registration_v2/court_plane_registration.py` | Native-pixel image registration with explicit static-floor masks on BOTH views. | experimental | tests/court_registration_v2/test_court_plane_registration.py; tools/court_registration_v2/test1_plane_pilot.py |
| `courtvision/court_registration_v2/examples.py` | Real reviewed pixel-GT demonstration without asserting unknown court dimensions. | experimental | outputs/court_registration_v2/phase1/executed_notebook_directory.ipynb; outputs/court_registration_v2/phase1/executed_project_root.ipynb; tools/court_registration_v2/prepare_phase1.py |
| `courtvision/court_registration_v2/gui.py` | Standalone Tk desktop annotator. Stores only v2 JSON, drafts and previews. | experimental | tests/court_registration_v2/test_auto_next.py; tests/court_registration_v2/test_foundation.py; tests/court_registration_v2/test_half_court.py; tools/annotate_court_geometry.py … JSON |
| `courtvision/court_registration_v2/half_court.py` | Half-court views over the unchanged general v2 physical feature schema. | experimental | courtvision/court_registration_v2/core.py; courtvision/court_registration_v2/gui.py; notebooks/court_registration_v2/01_ground_truth_calibration.ipynb; outputs/court_registration_v2/half_court/executed_notebook_directory.ipynb … JSON |
| `courtvision/court_registration_v2/learning.py` | Reviewed v2 targets and a gated, pixel-only experiment. No metric calibration. | experimental | courtvision/court_registration_v2/augmentation.py; courtvision/court_registration_v2/memorization.py; courtvision/court_registration_v2/phase4.py; outputs/court_registration_v2/memorization_diagnostic_20261109_verified/executed_runner.py … JSON |
| `courtvision/court_registration_v2/memorization.py` | Isolated, explicitly authorized memorization diagnostic, not an official run. | experimental | outputs/court_registration_v2/memorization_diagnostic_20261109_verified/executed_runner.py; outputs/court_registration_v2/memorization_diagnostic_20261109_verified/finalize_report.py; outputs/court_registration_v2/phase4b_no_augmentation_control_20261109/runner_before.py; tests/court_registration_v2/test_memorization.py … JSON |
| `courtvision/court_registration_v2/phase4.py` | Prepare a reproducible four-paint-corner baseline without changing datasets. | experimental | outputs/court_registration_v2/memorization_diagnostic_20261109_verified/executed_runner.py; outputs/court_registration_v2/phase4b_final_readiness_20261109/audit.py; outputs/court_registration_v2/phase4b_no_augmentation_control_20261109/runner_before.py; outputs/court_registration_v2/phase4_diagnostic_preflight_20261109/executed_diagnostic.py … JSON |
| `courtvision/court_registration_v2/propagation.py` | Conservative same-recording optical-flow proposals, never ground truth. | experimental | courtvision/court_registration_v2/registration_assistance.py; tests/court_registration_v2/test_propagation.py; tests/court_registration_v2/test_workflow_policy.py; tools/court_registration_v2/prepare_phase3a.py |
| `courtvision/court_registration_v2/registration_assistance.py` | Image registration and rejected-by-default annotation assistance, not calibration. | experimental | tests/court_registration_v2/test_multicourt.py; tests/court_registration_v2/test_workflow_policy.py; tools/court_registration_v2/prepare_multicourt.py; tools/court_registration_v2/propagate_reviewed_seed.py |
| `courtvision/court_registration_v2/suggestions.py` | Classical-CV proposals only. No learned models, downloads or verified outputs. | experimental | courtvision/court_registration_v2/gui.py; courtvision/court_registration_v2/registration_assistance.py; outputs/court_registration_v2/phase1/executed_notebook_directory.ipynb; outputs/court_registration_v2/phase1/executed_project_root.ipynb … JSON |
| `courtvision/court_registration_v2/video_tracking.py` | Shared guarded floor-plane tracker, extracted unchanged from the successful baseline. | Current RegistrationTracker/project/floor_mask/LOCAL/NAMES | courtvision/backend/contracts.py; courtvision/backend/processor.py; courtvision/backend/service.py; tests/test_backend_mvp.py … JSON |
| `courtvision/court_registration_v2/workflow_policy.py` | Project-scope exclusions, including derivatives referenced by older manifests. | Input exclusion policy | courtvision/backend/service.py; courtvision/court_registration_v2/gui.py; courtvision/court_registration_v2/learning.py; courtvision/court_registration_v2/memorization.py … JSON |
| `courtvision/court_registration_v2/__init__.py` | Isolated Phase 1 court registration. No learned inference or legacy integration. | Package initialization | tests/court_registration_v2/test_auto_next.py; tests/court_registration_v2/test_workflow_policy.py; tools/annotate_court_geometry.py |
| `scripts/build_video_colab_bundle.py` | Build a small source/manifest upload, excluding videos, weights and secrets. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `scripts/colab_video.py` | Colab helpers: local video I/O, Drive feature shards and saved model runs. | experimental_or_legacy_tool | notebooks/training/CourtVision_Video_Classifier_Colab.ipynb; outputs/integration/notebook_rebuild_validation/before/notebooks/training/CourtVision_Video_Classifier_Colab.ipynb; outputs/integration/notebook_rebuild_validation/before/tests/test_colab_video.py; tests/test_colab_video.py |
| `scripts/prepare_basketball51.py` | Download Basketball-51 and create a reproducible, game-separated manifest. | experimental_or_legacy_tool | outputs/integration/notebook_rebuild_validation/before/tests/test_video_classifier.py; scripts/colab_video.py; tests/test_video_classifier.py |
| `scripts/train_video_classifier.py` | Explicit commands: cache (GPU visual features), train (learn heads). | experimental_or_legacy_tool | outputs/integration/notebook_rebuild_validation/before/tests/test_colab_video.py; scripts/colab_video.py; tests/test_colab_video.py |
| `scripts/validate_basketball51.py` | CPU-only integrity audit: decode first/middle/last frame of each clip. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `scripts/verify_hoop_recovery.py` | Verify legacy and optional recovery against saved development experiments. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tests/gui_smoke_court_landmarks.py` | Explicit desktop smoke test. Synthetic clicks stay in an isolated test fixture. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/test_backend_mvp.py` | Headless contracts and failure tests; all video fixtures are generated locally. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/test_basic_detector.py` | Controlled adapter fixtures; these are not detector accuracy measurements. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/test_colab_video.py` | Small CPU/software fixtures only; these are not basketball model results. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/test_corner_identity.py` | Software checks; not part of runtime | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/test_courtvision.py` | Analytical fixtures check behavior; they are not basketball evaluation data. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/test_court_utils.py` | Geometry and persistence checks; synthetic points are not video calibration. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/test_hoop_recovery.py` | Check recovery mechanics; these fixtures do not measure accuracy. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/test_landmark_annotations.py` | Annotation integrity and dataset leakage contracts; no model or GUI required. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/test_landmark_augmentation.py` | Geometry, crop-mask and V1 compatibility contracts for V2 augmentation. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/test_landmark_cnn.py` | Coordinate, masking, metric and checkpoint contracts for the isolated CNN. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/test_landmark_training_preparation.py` | Contracts for dataset conversion, not model training or inference changes. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/test_landmark_transfer.py` | Transfer experiment contracts; no training release or original label edits. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/test_landmark_validation.py` | Pre-training audit contracts. No actual annotations are written or changed. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/test_mask_geometry.py` | Geometry correctness, abstention and independent-evaluation safeguards. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/test_player_identity.py` | Controlled identity regressions, independent of detector/scorer accuracy. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/test_player_mapping.py` | Geometry consistency and projection tests; no fixture is a real prediction. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/test_shooter_association.py` | Release association must not guess identities, ground contacts or outcomes. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/test_shot_chart_integration.py` | Controlled fixtures test integration behavior, not model or basketball accuracy. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/test_video_classifier.py` | CPU checks for split isolation, labels and classifier inputs. No training. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/test_video_paths.py` | Video-selection contracts; fixtures verify I/O, not basketball accuracy. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/test_video_rendering.py` | Controlled viewer fixtures test provenance/timing, not real scoring accuracy. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/test_video_workflow.py` | Scope/prerequisite/long-run regressions; fixtures are not accuracy evidence. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/validate_local_landmark_assets.py` | Explicit real-asset validation, separate from portable unit tests. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/court_registration_v2/test_augmentation.py` | Coordinate/masking/RNG and gated wiring tests; no model training. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/court_registration_v2/test_augmented_holdout.py` | Recording separation and input immutability in the isolated diagnostic. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/court_registration_v2/test_auto_next.py` | Exercise real Tk controls on synthetic fixtures, never live annotations. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/court_registration_v2/test_court_plane_registration.py` | Software checks; not part of runtime | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/court_registration_v2/test_foundation.py` | Phase 1 contracts only: no training, model downloads or legacy edits. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/court_registration_v2/test_half_court.py` | Half-court scope, safe correction and original-pixel GUI regression tests. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/court_registration_v2/test_memorization.py` | Isolated diagnostic controls; no real images, official training or stock input. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/court_registration_v2/test_multicourt.py` | Software checks; not part of runtime | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/court_registration_v2/test_phase4.py` | Safety and target semantics, with synthetic coordinates and zero optimizer steps. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/court_registration_v2/test_player_masking.py` | Mask controls must preserve area, source pixels and landmark neighborhoods. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/court_registration_v2/test_propagation.py` | Safety and real optical-flow contracts for the isolated Phase 3A helper. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/court_registration_v2/test_real_memorization.py` | Real-Court-A diagnostic selection/identity checks; no training or source edits. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/court_registration_v2/test_research_registration.py` | Safety/coordinate checks for the separate manually initialized baseline. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/court_registration_v2/test_top5_heatmaps.py` | Peak extraction must be image-space only, deterministic and correctly scaled. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tests/court_registration_v2/test_workflow_policy.py` | Exclusions apply even to stale manifests and renamed source derivatives. | test-only | Direct entrypoint/test or no resolved importer; see references |
| `tools/annotate_court_geometry.py` | Launch the isolated v2 annotator with optional, group-local Auto-next. | experimental_or_legacy_tool | tests/court_registration_v2/test_auto_next.py |
| `tools/annotate_court_landmarks.py` | Local Tkinter court-landmark annotator. No inference or training is run. | experimental_or_legacy_tool | tests/gui_smoke_court_landmarks.py |
| `tools/audit_court_assets.py` | Read-only source audit; writes only the requested audit JSON, never source labels. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/audit_court_segmentation.py` | Read-only segmentation audit. Writes evidence only under outputs/. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/benchmark_court_mask_geometry.py` | Small ground-truth-mask benchmark. No training; no source data writes. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/diagnose_court_landmark_cnn.py` | Read-only diagnosis plus one bounded four-training-image memorization check. | experimental_or_legacy_tool | tools/report_court_landmark_v2.py |
| `tools/diagnose_landmark_spatial_localization.py` | Inference-only spatial diagnosis of saved ResNet18 landmark checkpoints. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/evaluate_pretrained_court_models.py` | Offline, inference-only comparison of two publisher-provided court models. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/freeze_court_landmark_expansion.py` | Verify and materialize the proposed 75 images without editing source files. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/prepare_court_landmarks.py` | Prepare native-pixel review images; never train a model or infer keypoints. | experimental_or_legacy_tool | tests/test_landmark_annotations.py; tests/validate_local_landmark_assets.py |
| `tools/prepare_court_landmark_training.py` | Build a separate, hash-verified landmark experiment dataset; never train a model. | experimental_or_legacy_tool | outputs/court_landmarks_validation/20261102_preparation/record_findings.py; tests/test_landmark_training_preparation.py |
| `tools/report_backend_mapping_validation.py` | Read saved actual HTTP results and render quantitative, non-metric mapping QA. | current_demo_or_validation | Direct entrypoint/test or no resolved importer; see references |
| `tools/report_court_landmark_experiment.py` | Summarize a completed experiment; does not rerun inference or select a model. | experimental_or_legacy_tool | outputs/court_landmark_cnn/resnet18_transfer_20261108/source/report_court_landmark_transfer.py; outputs/court_landmark_cnn/v2_20261103/source/run_court_landmark_v2.py; tools/diagnose_court_landmark_cnn.py; tools/report_court_landmark_transfer.py … JSON |
| `tools/report_court_landmark_transfer.py` | Render saved transfer-learning results, without inference or model selection. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/report_court_landmark_v2.py` | Compare completed V1/V2 artifacts without training, inference or reselection. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/report_court_mask_geometry.py` | Render the saved geometry diagnostic; does not rerun or tune algorithms. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/run_backend_demo.py` | Headless integration demo; reviewed Court A fixture, no training or label edits. | Current CLI fixture and renderer | Direct entrypoint/test or no resolved importer; see references |
| `tools/run_court_corner_identity.py` | Small no-training identity experiment with separate prediction/evaluation. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/run_court_landmark_transfer.py` | Small matched transfer-learning study. Select using validation; never infer test. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/run_court_landmark_v2.py` | Run a fixed conservative augmentation experiment with validation-only selection. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/train_court_landmarks.py` | Train one isolated landmark experiment, select on validation, then test once. | experimental_or_legacy_tool | outputs/court_landmark_cnn/resnet18_transfer_20261108/source/report_court_landmark_transfer.py; outputs/court_landmark_cnn/resnet18_transfer_20261108/source/run_court_landmark_transfer.py; outputs/court_landmark_cnn/v2_20261103/source/run_court_landmark_v2.py; tests/test_landmark_cnn.py … JSON |
| `tools/validate_backend_http.py` | Actual localhost HTTP validation; no TestClient, backend edits or training. | current_demo_or_validation | Direct entrypoint/test or no resolved importer; see references |
| `tools/validate_court_landmarks.py` | Read-only pre-training audit. Labels, manifests, images and notebooks are inputs. | experimental_or_legacy_tool | outputs/court_landmarks_validation/new_recordings_20261108/finalize_validation.py; outputs/court_landmark_cnn/first_20261102/source/train_court_landmarks.py; outputs/court_landmark_cnn/resnet18_transfer_20261108/source/freeze_court_landmark_expansion.py; outputs/court_landmark_cnn/resnet18_transfer_20261108/source/run_court_landmark_transfer.py … JSON |
| `tools/court_registration_v2/analyze_top5_court_heatmaps.py` | Fixed Top-5 peak diagnostic on the original Court A recording holdout. | experimental_or_legacy_tool | outputs/court_registration_v2/phase4b_top5_heatmap_analysis_20261109/build_report.py; tests/court_registration_v2/test_top5_heatmaps.py |
| `tools/court_registration_v2/audit_registration_geometry.py` | Independent geometry checks; FIBA is tested as a hypothesis, never asserted. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/court_registration_v2/build_notebook.py` | Build only the isolated half-court v2 notebook; never touch old notebooks. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/court_registration_v2/check_half_court.py` | Validate isolated v2 half-court changes without touching source annotations. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/court_registration_v2/check_phase1.py` | Check the new workflow using synthetic tests and read-only real-image inputs. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/court_registration_v2/compare_court_a_controls.py` | Render already selected Court A ON/OFF checkpoints; no training or selection. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/court_registration_v2/diagnose_phase4_preflight.py` | Read-only Phase 4 mechanics diagnostics when the real-data training gate blocks. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/court_registration_v2/evaluate_continuous_automatic.py` | Frozen automatic baselines on the same 151-frame permitted Court A segment. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/court_registration_v2/fetch_kalicalib_research.py` | Download only official public KaliCalib resources into an isolated output tree. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/court_registration_v2/landmark_experiment.py` | Check readiness, smoke-test mechanics, or explicitly train after all gates pass. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/court_registration_v2/prepare_half_court_pilot.py` | Read-only pilot audit; produces a guide, never modifies annotation records. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/court_registration_v2/prepare_multicourt.py` | Five-video technical preparation. Existing v2 files are immutable inputs. | experimental_or_legacy_tool | outputs/court_registration_v2/test4_exclusion_20261109/finish_report.py |
| `tools/court_registration_v2/prepare_phase1.py` | Build an eight-image reference worklist; never copy images or verify suggestions. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/court_registration_v2/prepare_phase3a.py` | Prepare exactly four isolated Phase 3A drafts; refuse to replace existing work. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/court_registration_v2/prepare_phase3b_new_videos.py` | Prepare eight independent v2 drafts from the reviewed Phase 3B previews. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/court_registration_v2/prepare_phase4_baseline.py` | Prepare/check Phase 4 without training; training requires its own command. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/court_registration_v2/preview_phase4b_augmentation.py` | Visual/gradient QA on cleared training images only; zero optimizer steps. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/court_registration_v2/propagate_reviewed_seed.py` | Create a NEW GUI batch of same-recording proposals from a reviewed seed. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/court_registration_v2/report_phase1.py` | Write a concise local Phase 1 report from actual checks and inventory. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/court_registration_v2/report_player_masking.py` | Report already completed inference; never select checkpoints or alter masks. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/court_registration_v2/report_research_registration.py` | Assemble read-only evaluation evidence and the isolated registration report. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/court_registration_v2/research_registration_common.py` | Isolated research baseline utilities. No annotation or pipeline writes. | experimental_or_legacy_tool | tests/court_registration_v2/test_research_registration.py; tools/court_registration_v2/audit_registration_geometry.py; tools/court_registration_v2/evaluate_continuous_automatic.py; tools/court_registration_v2/report_research_registration.py … JSON |
| `tools/court_registration_v2/run_court_a_augmented_holdout.py` | Permission-cleared Court A diagnostic; official multi-court gates stay intact. | experimental_or_legacy_tool | tests/court_registration_v2/test_augmented_holdout.py |
| `tools/court_registration_v2/run_court_a_memorization.py` | Court A-only 1 -> 2 -> 5 training diagnostic; no official gate overrides. | experimental_or_legacy_tool | outputs/court_registration_v2/phase4b_no_augmentation_control_20261109/runner_before.py; tests/court_registration_v2/test_real_memorization.py; tools/court_registration_v2/run_court_a_augmented_holdout.py |
| `tools/court_registration_v2/run_kalicalib_reproduction.py` | Run official KaliCalib code locally; report every fallback explicitly. | experimental_or_legacy_tool | tools/court_registration_v2/evaluate_continuous_automatic.py |
| `tools/court_registration_v2/run_memorization_diagnostic.py` | Run isolated training-only memorization; official baseline gates stay unchanged. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/court_registration_v2/run_player_masking_sensitivity.py` | Frozen Court A checkpoint sensitivity; masks/artifacts live only in outputs. | experimental_or_legacy_tool | tests/court_registration_v2/test_player_masking.py |
| `tools/court_registration_v2/test1_plane_pilot.py` | Local registration diagnostic for the reviewed test1 seed. No labels overwritten. | experimental_or_legacy_tool | Direct entrypoint/test or no resolved importer; see references |
| `tools/court_registration_v2/track_manual_court_baseline.py` | Manual-keyframe, dimensionless court-plane tracking research baseline. | experimental_or_legacy_tool | tests/court_registration_v2/test_research_registration.py |

| Configuration/dependency file | Purpose |
| --- | --- |
| `.gitignore` | Project support file; not established as current backend runtime |
| `README.md` | Documentation/archive; may contain stale references |
| `requirements-backend.txt` | Project support file; not established as current backend runtime |
| `requirements-video.txt` | Project support file; not established as current backend runtime |
| `requirements.txt` | Project support file; not established as current backend runtime |
| `configs/court_landmark_cnn_first.json` | Settings; not active unless a specific caller loads them |
| `configs/court_landmark_cnn_v2.json` | Settings; not active unless a specific caller loads them |
| `configs/court_landmark_release_20261102.json` | Settings; not active unless a specific caller loads them |
| `configs/court_landmark_resnet18_transfer.json` | Settings; not active unless a specific caller loads them |
| `configs/court_registration_v2_phase4b_augmentation.json` | Settings; not active unless a specific caller loads them |
| `configs/hoop_crop_candidate_v1.json` | Settings; not active unless a specific caller loads them |
| `configs/pipeline.json` | Settings; not active unless a specific caller loads them |
| `configs/practice_candidate_v2.json` | Settings; not active unless a specific caller loads them |
| `configs/scoring_candidate_v1.json` | Settings; not active unless a specific caller loads them |
| `configs/scoring_candidate_v1_manifest.json` | Settings; not active unless a specific caller loads them |
| `configs/video_classifier_v1.json` | Settings; not active unless a specific caller loads them |

## Appendix B. Completeness boundaries

JSON indexes9411initial project files, ZIP member metadata,49checkpoint loaders,18 source recordings and89 per-experiment video-use rows,65 notebook source records and10,279 separate Basketball51clip references. Read it as UTF-8 on Windows. This audit does not claim a fresh full decode, label-image visual revalidation, newly passing HTTP run, full research reproduction or legal clearance. Existing evidence is cited rather than silently upgraded into stronger claims.

Audit integrity: JSON parses successfully; 9,411 unique initial file paths still exist; all 65 notebook sources are indexed; no maintained notebook imports the backend; the proposed notebook is absent. Git diff is empty. Git status contains only the two audit documents plus the two pre-existing untracked HTTP-validation tools.
