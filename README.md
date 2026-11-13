# CourtVision

Basketball shooting analytics for AAI3001 Computer Vision and Deep Learning. The current user-facing workflow is the **CourtVision Backend Integration Walkthrough**. The repository also preserves geometric scoring research, court-model alternatives and a separate learned video-classifier training track.

## Start here

Read the [numbered notebook journey](notebooks/README.md) for the development story, or open the [current backend walkthrough](notebooks/backend/13_CourtVision_Backend_Integration_Walkthrough.ipynb) to use the tool. The walkthrough supports the reviewed Mode A baseline and Mode B user-provided video, manual calibration, player mapping and shot-event integration. See the [walkthrough instructions](docs/COURTVISION_BACKEND_NOTEBOOK_WALKTHROUGH.md).

The [research storyline](docs/COURTVISION_RESEARCH_STORYLINE.md) separates recorded chronology from presentation order. The [rename manifest](docs/COURTVISION_NOTEBOOK_RENAME_MANIFEST.csv) maps historical notebook names to current paths. Research notebooks retain outputs and may contain training or historical migration cells: do not Run All to read the story.

Use the [documentation index](docs/README.md) for setup, API contracts and research records. The [final naming review](docs/COURTVISION_FINAL_NAMING_REVIEW.md) explains the canonical names and preserved historical identifiers.

### What runs the integrated backend

| Function | Current implementation |
|---|---|
| Notebook controls and frame ranges | `tools/backend_walkthrough.py`, `tools/backend_range_controls.py`, `tools/calibration_picker.py` |
| Sessions, processing and HTTP API | `courtvision/backend/service.py`, `processor.py`, `http_api.py` |
| Local YOLO person detection | `courtvision/backend/detection.py` |
| Court Registration and Homography | [Package guide](courtvision/court_registration_v2/README.md): `core.py`, `video_tracking.py`, `workflow_policy.py` |
| Player identity and temporal stabilization | `courtvision/player_identity.py`, `courtvision/backend/temporal.py` |
| Shot Event import, chart and video export | `courtvision/backend/shot_events.py`, `shot_chart_rendering.py`, `rendering.py`, `playback.py` |

The internal `court_registration_v2` import path is retained for compatibility with research bundles and historical tools. It is an implementation identifier, not a second final model. The final backend uses manual calibration and guarded homography tracking; the court CNN experiments remain parallel alternatives. Shot Event import supports teammate integration without claiming a validated learned Made/Missed model is deployed.

For court landmark dataset preparation, launch the standalone desktop annotator with `.\.venv\Scripts\python.exe tools\annotate_court_landmarks.py`. See [the annotation guide and asset audit](docs/court_landmark_annotation.md) for mouse controls, source provenance, frame extraction and partial/uncertain labels. It does not run training or alter the integration pipeline.

For the earlier staged video-to-court prototype, copy basketball test videos into **`data/videos/`** and open [the 15-step integration notebook](notebooks/integration/11_Video_to_2D_Shot_Chart_Prototype.ipynb). Set `VIDEO_NAME = "your_video.mp4"` once in Q2; leave `MAX_TEST_FRAMES=None` for the complete file. Paths and metadata are resolved automatically. Player detection and pixel foot positions run without references; a new video needs reviewed court references before mapping and hoop references before Basic shot analysis. Videos and generated outputs are ignored by Git. See [video file management](docs/video_file_management.md) for supported paths/formats, migration and validation results.

The separate [CourtVision_Video_Classifier_Colab.ipynb](notebooks/training/CourtVision_Video_Classifier_Colab.ipynb) is a **Google Colab training workflow**, not the backend entrypoint. It remains at its existing path because ownership may be shared with a teammate. The instructions below describe that training track; reorganizing notebooks does not require running it.

1. Select a GPU runtime and run the setup cell.
2. Upload [courtvision_video_colab_setup.zip](outputs/colab_video_classifier_setup/courtvision_video_colab_setup.zip) when prompted. It contains code and manifests, not videos.
3. Run data preparation, feature extraction, model training and results cells in order.
4. Save the notebook from Colab back to `notebooks/training/` and retain results/checkpoints in Drive.

If you already started the same five cells in Colab, continue there. This notebook is a local copy of that workflow; cleanup does not require restarting training or uploading another package.

**Files supporting the separate video-classifier track:**

| File | Purpose |
|---|---|
| [Active Colab notebook](notebooks/training/CourtVision_Video_Classifier_Colab.ipynb) | Run the training workflow and view results |
| [video_classifier.py](courtvision/video_classifier.py) | Understand the pretrained CNN, MLP and temporal CNN |
| [video_classifier_v1.json](configs/video_classifier_v1.json) | Review the experiment settings before a new experiment |

You do not need to open or run every Python script. They support the notebook.

## Parallel video-classifier experiment

The frozen ImageNet ResNet18 encoder extracts visual features from 32 frames per shot clip. We train an MLP head and a temporal CNN head, using three seeds each. The made/missed decision is learned; geometric predictions are not model inputs. The initial preprocessing masks the bottom quarter of each frame to reduce broadcast-scoreboard shortcuts. This cannot guarantee removal of every visual shortcut.

Basketball-51 contains 10,311 downloaded files. Our audit excludes 26 redundant copies and all six files from three conflicting-label pairs, leaving **10,279 clips**. Game IDs linked by identical clips stay together. Split: **6,110 training / 2,144 validation / 2,025 reserved test**. The manifest and exclusions are in [data/basketball51](data/basketball51/). These are our game-group splits, not a reproduction of the paper's splits. Label order is **0=missed, 1=made**.

Sources: [author's dataset release](https://www.kaggle.com/datasets/sarbagyashakya/basketball-51-dataset), [original paper](https://csitcp.org/paper/11/117csit12.pdf). The uploader declares Apache 2.0; broadcast ownership has not been independently verified. Keep videos out of Git.

Completed feature batches and model runs are saved to Drive. After reconnecting, completed batches/runs are reused; an interrupted training seed starts again. The reserved test clips are excluded from this workflow. The retained Colab notebook now displays saved validation summaries and an incomplete reserved-test progress log; those are separate from backend validation, and no final reserved-test result is inferred here. Software tests and successful preparation are not model accuracy. Broadcast validation does not establish performance on our practice recordings.

## Where everything lives

| Folder/file | Role | What you should do |
|---|---|---|
| `notebooks/README.md` | Ordered research navigation | Start here for steps 01-13 and the parallel training track |
| `notebooks/backend/` | Current user-facing backend walkthrough, reading step 13 | Run the controls, then explicitly choose, calibrate and process |
| `notebooks/analytics/`, `notebooks/integration/`, `notebooks/court_registration/` | Numbered court research, earlier integration and calibration validation | Read in index order; preserve each workflow's prerequisites |
| `notebooks/training/` | Separate Colab notebook | Coordinate with its owner before training or reserved evaluation |
| `notebooks/archive/` | Canonical historical research, steps 01-05 | Read saved experiment evidence; do not Run All |
| `courtvision/` | Reusable models and pipeline modules | Keep; several are needed by historical comparisons |
| `scripts/` | Helpers called by the notebook and maintenance tools | Keep; see the short guide below |
| `configs/` | Current settings and frozen historical configurations | Change only the setting for the intended experiment |
| `data/` | Own annotations, curated datasets and manifests | Keep; preserve session separation |
| `data/videos/`, `models/`, `notebooks/analytics/yolo11n.pt` | Local footage, research checkpoints and the backend's pinned person detector | Preserve source/weight locations; Mode B also accepts authorized files outside the project |
| `outputs/` | Results, predictions, feature caches and upload packages | Keep; many experiments reuse these paths |
| `.cache/`, `.venv/`, `.venv-video/` | Downloads and local Python environments | No manual editing; excluded from Git |
| `tests/` | Software checks | Run after code changes |
| `shotannotation.py` | Manual shot annotation tool | Use when labelling new footage |
| `misc/` | Assignment brief and project diagram | Reference requirements here |
| `docs/` | Current guides, API contracts and dated research reports | Start at [the documentation index](docs/README.md) |
| `archives/` | Historical documentation and recovery evidence | Preserve original context and paths |

### Scripts: you do not need to run all of them

| Script | When it is needed |
|---|---|
| `colab_video.py` | The active notebook calls it for Colab/Drive handling |
| `train_video_classifier.py` | The helper calls it for feature extraction and training |
| `prepare_basketball51.py` | Rebuild the local audited dataset; also provides download utilities |
| `build_video_colab_bundle.py` | Rebuild the small ZIP after changing training code or manifests |
| `validate_basketball51.py` | Repeat the CPU decode audit if dataset files change |
| `verify_hoop_recovery.py` | Historical geometric-pipeline regression check only |

Rebuild the upload package from the project root when needed:

```powershell
& .\.venv\Scripts\python.exe scripts/build_video_colab_bundle.py
```

Colab uses its own installed CUDA PyTorch. Do not upload either local virtual environment or run the Windows CUDA installation instructions there. `requirements-video.txt` remains available for optional local training.

## Historical notebooks

All existing code cells, execution counts and saved outputs are preserved. Archive banners identify the status; notebook path references were updated after moving.

| Location | Contents |
|---|---|
| [YOLO training history](notebooks/archive/detection/03_YOLO_Training_and_Adaptation.ipynb) | Baseline and adaptation training in separate historical sections |
| [Detection/data experiments](notebooks/archive/detection/02_Detection_Data_and_Threshold_Experiments.ipynb) | Detector audits and dataset development |
| [Geometric evaluation history](notebooks/archive/scoring/05_Geometric_Scoring_Evaluation.ipynb) | Old cached candidate and later held-out evaluation in separate sections |
| [Scoring/tracking experiments](notebooks/archive/scoring/04_Shot_Tracking_and_Scoring_Experiments.ipynb) | Detailed chronological development record |
| [Data preparation and model diagnostics](notebooks/archive/01_Data_Preparation_and_Model_Diagnostics.ipynb) | Input inspection, synthetic diagnostics and detector data preparation |

`CourtVision_Cleaned_Local.ipynb` was previously reorganised into the historical experiment notebooks. Its scoring/tracking work is now [here](notebooks/archive/scoring/04_Shot_Tracking_and_Scoring_Experiments.ipynb). The old `CourtVision_Current_Candidate.ipynb` is now a section of the geometric evaluation history, not an active model.

The **October 29 consolidation** described six notebooks: one training workflow and five historical records. The current tree has **14 canonical notebooks**: 13 reading steps and the separate Colab track. The two historical pairs were merged as records, not into one executable experiment: use a fresh runtime for each historical section and do not Run All. The earlier cleanup recorded removal of four superseded files and `.cache/pip-video` (about 2.7 GB), with recovery evidence at `outputs/project_cleanup_backup_2026-10-29_consolidation/`. That recovery directory is absent from this checkout; this is a historical record, not a currently verified recovery location. This reorganization removed no research content or outputs.

Earlier synthetic and later real-trajectory MLP/CNN experiments are distinct. Preserve their results as development evidence; neither synthetic scores nor selected-trajectory scores are full-system test accuracy. Historical folder names such as `data/independent_test` do not make footage independent once it has been used for tuning.

## Validation and Git commits

Run the software checks from the project root with the existing local environment:

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Commit notebooks, Python sources, configurations, requirements, tests, reviewed labels and manifests. Do not commit videos, weights, virtual environments, downloaded ZIPs or generated outputs. Those are covered by `.gitignore`.

The October 29 workflow cleanup moved completed notebooks into the archive and removed only disposable Colab setup-test copies and empty setup-run folders. Training code, model weights, configurations, datasets and the existing Colab package were preserved. A recovery ZIP and verification log are under `outputs/project_cleanup_backup_2026-10-29_v2/`. The previous detailed README is preserved [here](archives/documentation/README_before_workflow_cleanup_2026-10-29.md) as historical documentation.

## Historical training handoff

The following plan belongs to the earlier training track. It is retained as history, not a current backend completion checklist. The numbered research index describes the implemented backend and the limits of the saved model evidence.

1. Complete Colab training and compare both learned classifiers honestly.
2. Evaluate the selected approach on reserved data and suitable untouched practice footage.
3. Integrate learned outcome prediction into the video workflow; attempt detection and tracking are still separate work.
4. Build a simple model-selection demo, then prepare the poster, presentation and reproducible repository for November 29.

Own footage and annotations support the data-curation requirement. Training and comparison support model development. Follow the professor's priority: detection and made/missed reliability first; form analysis and heatmaps are later extensions. See the [assignment brief](misc/ProjectBriefing.pptx).
