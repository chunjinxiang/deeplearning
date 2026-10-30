# CourtVision

AAI3001 basketball shooting analytics project. Current priority: reliable ball/hoop detection and made/missed classification on realistic practice footage.

## New milestone: learned video outcome classification

**Preferred training location: Google Colab.** Build the small upload package with `python scripts/build_video_colab_bundle.py`; it is saved as `outputs/colab_video_classifier_setup/courtvision_video_colab_setup.zip`. Upload this package to a GPU Colab notebook, extract it to `/content/courtvision_video`, mount Drive, then call `scripts.colab_video.configure`, `prepare_data`, `cache_to_drive`, and `train_models` in that order. The notebook must use Colab's existing CUDA PyTorch, not the Windows environment or its CUDA wheel installation command. Record the actual Colab versions, as the helper does.

`prepare_data` downloads pinned Kaggle dataset version 1 into Colab and extracts only the audited training/validation members, checking their SHA256 values. It preserves the supplied manifest rather than generating another split. Videos stay on the temporary VM. `cache_to_drive` saves feature archives every 250 clips to a dedicated Drive folder, keeping large numbers of individual files off Drive. After a reconnect, completed archives restore locally; only missing batches need image-CNN inference. If every feature archive is already saved, the data preparation step skips the video download. An interruption can lose work since the last completed archive.

Training results, model weights and source snapshots are saved to Drive. Completed model/seed runs are reused; an interrupted seed restarts from its fixed initialisation. This is not exact mid-epoch resume. Only the learned heads train in this first visual experiment; the pretrained image encoder is frozen. Colab setup and resume logic are locally tested, but an actual Colab training session has not been executed yet. Google Drive mounting and GPU selection require the user's Colab session.

The historical scoring candidate below uses geometric rules. The new development direction is a learned made/missed classifier using complete shot clips. The earlier real-trajectory MLP/1D CNN pilots did not meet the target; their results must not be described as synthetic-only experiments. No new visual classifier has been trained or deployed yet.

Basketball-51 is prepared from the [author's Kaggle release](https://www.kaggle.com/datasets/sarbagyashakya/basketball-51-dataset), described in the [original paper](https://csitcp.org/paper/11/117csit12.pdf). The uploader declares Apache 2.0; that declaration is recorded, not an independent verification of rights in the broadcast footage. Videos stay local. Our own annotated recordings remain a separate source; NBA accuracy will not establish performance on practice recordings.

Preparation verified on October 29: 10,311 files downloaded; 26 redundant copies removed from the manifest and all 6 files from 3 conflicting-outcome duplicate pairs quarantined. This leaves 10,279 clips. IDs v160 and v166 share 25 identical clips, so their games are grouped together before splitting. Train: 6,110 clips (3,190 made / 2,920 missed), validation: 2,144 (1,086 / 1,058), reserved test: 2,025 (1,111 / 914). There are 30/10/10 source-game groups respectively. Raw originals are preserved. Exact hashes do not detect all re-encoded duplicates.

All 10,279 retained clips passed first/middle/last-frame decode checks. All 36 software tests passed, and a CPU forward check of one real training clip passed through the pretrained encoder and both untrained heads. `.venv-video` reports CUDA available on the RTX 4070 Ti SUPER; dependencies pass `pip check`. GPU feature extraction and model training have **not started**, at the user's request to wait for the GPU. Logs are local under `outputs/basketball51_preparation/`; no accuracy result exists for these new visual models.

- `scripts/prepare_basketball51.py`: resumable download, extraction, hashes, source labels, game-separated manifest and provenance. Identical videos are deduplicated; conflicting labels are quarantined. Game IDs linked by duplicate clips are kept in the same group. The fixed split seed is 17; whole game groups are assigned approximately 60/20/20 to training/validation/test. This is our split, not the paper's published split. Original eight shot categories map to binary **0=missed, 1=made** (different from the older trajectory models' documented order).
- `scripts/validate_basketball51.py`: CPU decode checks at the beginning, middle and end of every clip. It does not certify every frame or every outcome annotation.
- `courtvision/video_classifier.py`: pretrained ResNet18 visual encoder, an MLP head and a temporal CNN head. Both heads learn outcomes from visual features. The first experiment freezes the image encoder and trains the heads with weighted cross-entropy and AdamW. It is transfer learning, not training a CNN from scratch or a claim of novel architecture.
- `scripts/train_video_classifier.py`: separate feature-cache and training commands, fixed seeds, train-only feature normalization, validation-based early stopping, per-class recall, balanced accuracy and macro F1. Test video content is excluded from these commands. Checkpoints and caches are keyed to the config and manifest. Completed seed runs are protected against overwriting.
- `configs/video_classifier_v1.json`: reviewable settings. Training-sample inspection showed score graphics near the bottom. The initial experiment masks the bottom 25% before resizing, consistently for every clip, to reduce scoreboard shortcuts. This preprocessing does not decide the outcome and cannot guarantee removal of every overlay; cross-session practice evaluation remains necessary.
- `tests/test_video_classifier.py`: label-order, game-split and CPU forward-pass checks; these are software checks, not accuracy evidence.

Use the separate `.venv-video` environment. The existing `.venv` and existing detectors/scorers remain unchanged. From the project root in PowerShell:

```powershell
# Preparation only (these commands do not train).
& .\.venv-video\Scripts\python.exe scripts/prepare_basketball51.py
& .\.venv-video\Scripts\python.exe scripts/validate_basketball51.py
& .\.venv-video\Scripts\python.exe scripts/train_video_classifier.py check

# Run these only when ready to use the GPU.
& .\.venv-video\Scripts\python.exe scripts/train_video_classifier.py cache
& .\.venv-video\Scripts\python.exe scripts/train_video_classifier.py train
```

Recreating the environment: `python -m venv .venv-video`, install the CUDA torch/torchvision versions listed in `requirements-video.txt` from the official PyTorch index, then install `requirements-video.txt`. The pretrained ImageNet ResNet18 weights are downloaded separately; no made/missed checkpoint exists until training completes.

Keep validation results labelled as development results and report all seeds. Reserve the test games until the architecture and settings are frozen. Even a successful clip classifier still needs automatic attempt detection and integration before it is a complete uploaded-video system. Existing tracking remains conventional; this milestone does not replace or misrepresent it as learned tracking.

Commit sources, config, tests, requirements, this guide, and `data/basketball51/` manifests/provenance. Do not commit `.venv-video`, `data/raw`, caches, downloaded videos or `outputs`. Preparation and later training/evaluation are separate meaningful milestones.

## Which notebook should I open?

| Purpose | Notebook | Status |
|---|---|---|
| Reproduce the verified cached scoring result | [Current candidate](notebooks/current/CourtVision_Current_Candidate.ipynb) | 26/44 correct; baseline detector caches; no new inference |
| Continue detector evaluation and dataset work | [Detection and data experiments](notebooks/experiments/CourtVision_Detection_Data_Experiments.ipynb) | Latest work: section D, adapted-detector audit |
| Understand how scoring/tracking evolved | [Scoring and tracking experiments](notebooks/experiments/CourtVision_Scoring_Tracking_Experiments.ipynb) | Historical sequence; formerly Cleaned_Local; do not Run All |
| Reproduce the newer GPU training experiment | [YOLO adaptation — Colab](notebooks/training/CourtVision_YOLO_Adaptation_Colab.ipynb) | Completed; 205 train / 40 validation |
| Inspect the first custom fine-tuning run | [YOLO baseline — Colab](notebooks/training/CourtVision_YOLO_Baseline_Colab.ipynb) | Completed; 145 train / 40 validation |
| Inspect early debugging and synthetic models | [Early diagnostics](notebooks/archive/CourtVision_Early_Diagnostics.ipynb) | Historical; synthetic scores are not real performance |

Open the project folder in VS Code and select your project Python environment. Run the first setup code cell of a local notebook before other sections: it finds the repository root from nested notebook folders. Colab notebooks have their own setup and uploads. Existing local notebooks also retain historical machine-specific paths; this cleanup does not make every experiment portable.

## Current evidence and next step

- Original development recordings: the reviewed scoring candidate achieved 36/37 correct outcomes, with one unknown. The stricter below-rim rule retained this result on saved tracks; this was not a test of all newer practice tracking filters.
- Practice recording: the frozen system originally achieved 0/44 correct; subsequent development yielded 26/44 (59.09%), with 4 wrong, 8 unknown and 6 undetected. This is now development footage, not an untouched test set.
- Detector adaptation trained on 205 images (145 existing + 60 later practice frames), preserving 40 original validation images. The saved checkpoint's validation mAP50–95 is 86.48%; this is not shot accuracy.
- On the 44-frame practice audit at confidence 0.10, size 960 and matching IoU 0.50, ball TP/FP/FN changed from 43/67/1 to 44/4/0. Hoop changed from 44/48/0 to 44/0/0. Player changed from 73/1/18 to 86/46/5: player false positives need review.
- Next: inspect the player regression, then compare shot outcomes using newly cached adapted-model detections. The adapted detector has not yet been adopted by the scoring runner. Preserve the original baseline for comparison.
- New training frames and audit frames share a session/camera. Later testing needs genuinely separate footage. The early synthetic MLP/CNN experiment is historical; later real-trajectory pilots and the new visual-classifier work are distinct experiments.

## Folder guide

- `courtvision/`: reusable detection, tracking, scoring, evaluation and trajectory-model code. `practice_candidate.py` is a cached development replay, not a general application.
- `configs/`: pipeline settings and frozen experiment manifests. Moving protected source/data/model paths can invalidate these manifests.
- `data/`: annotations, dataset splits, provenance and the existing curated image dataset. `independent_test` is a historical folder name; its recording became development data after tuning.
- `outputs/`: local generated results, predictions, retry caches, extracted images and training packages. Preserve them to avoid unnecessary inference. Excluded from Git.
- `videos/`, root `best.pt` and `best_custom.pt`: local assets retained at their existing paths for cache compatibility. Excluded from Git.
- `shotannotation.py`: existing local shot-label tool, retained at the root.
- `tests/`: existing software checks; passing them does not establish basketball accuracy.
- `misc/`: assignment brief and project diagram. [Project brief](misc/ProjectBriefing.pptx).
- `archives/`: old documentation, the unfinished Phase 6 snapshot and the original local dataset ZIP. Historical documents are not current operating instructions.

## Assignment scope

Own footage and reviewed annotations support data curation. Standard YOLO fine-tuning and evaluated scoring experiments support model development; do not claim novel architecture/training or synthetic accuracy as real performance. Follow the professor's priority: detection and make/miss reliability, then a simple working demo with model selection. UI/deployment, poster, reproducible GitHub instructions and a backup demo recording remain deliverables for November 29. Form analysis and court heatmaps are extensions after the core system works.

## Validation and Git

From the project root, with a working Python environment containing the project dependencies:

```powershell
python -m unittest discover -s tests -v
```

The existing requirements do not fully pin a new GPU environment. Use a working project kernel; the Colab adaptation notebook pins Ultralytics and records its runtime versions. Root model weights and local videos/caches are required for replay and are not shipped in Git. Do not use this historical repository as a claim of complete one-command deployment.

Commit notebooks, Python sources, configuration, annotation text files, manifests and documentation. Do not blanket-ignore `.txt` or `.json`. Videos, weights, ZIP downloads and generated outputs stay local. Existing tracked curated images and synthetic fixtures were retained, not silently removed from Git.

## Cleanup record — October 29, 2026

All 116 original notebook cells were retained across six categorised notebooks, including saved outputs and comments. New root-setup cells support the nested local paths. Completed source-migration cells in the scoring history now require explicit opt-in to prevent recreating obsolete files. No detection/scoring algorithm, labels, frozen config, weights, video or prediction cache was changed.

The two root ZIP downloads moved to `archives/datasets/courtvision_grouped_train_val.zip` and `outputs/detector_adaptation_v1/training_results.zip`; local notebook references were updated. Earlier guides moved from `misc/` to `archives/documentation/`. Video ignore rules now cover uppercase `.MOV` and `.MP4` too.

Original notebook/document backups and the cell-location map are in `outputs/project_cleanup_backup_2026-10-29/`. This is a local recovery copy, excluded from Git. No commits or pushes were made by the cleanup.

Validation after cleanup: all 22 existing unit tests passed; all 94 code cells compiled after Jupyter command transformation; all 116 original cells retained their saved outputs and execution counts. Project-root setup was checked from both root and nested notebook folders. The moved current notebook reproduced 26/44 correct outcomes with no new inference, using a separate temporary verification output folder. Historical experiments and Colab training were not rerun.
