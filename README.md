# CourtVision

AAI3001 basketball shooting analytics project. Current priority: reliable ball/hoop detection and made/missed classification on realistic practice footage.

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
- New training frames and audit frames share a session/camera. Later testing needs genuinely separate footage. MLP/CNN experiments remain synthetic only.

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
