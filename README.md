# CourtVision

**Basketball shot analytics from a single phone camera.** AAI3001 Computer Vision and Deep Learning, Group 16. Submission: 29 November 2026.

For every shot, CourtVision answers three questions and shows the answers in one dashboard:

| Question | How | Page |
|---|---|---|
| **Made or missed?** | YOLO11 finds the ball and hoop; a GRU (or 1D CNN) classifies the ball's path around the rim | Shooting analysis |
| **How consistent was the form?** | YOLO11-pose keypoints + MotionBERT features, compared with the player's own 10 reference shots → 0–100 score and a **posture cue** (e.g. *"Release: shooting elbow further out than your usual shots"*) | Pose consultant |
| **Where was it taken?** | 4 clicked paint corners → homography → shooter's feet just before release | Court map |

It runs on a **live iPhone camera**, an **uploaded video** or a **recorded session**. It runs locally (Windows + NVIDIA GPU, or a MacBook M4) and in the cloud (Docker on Hugging Face Spaces, on branch `feature/cloud-deployment`).

![Shooting analysis page](docs/figures/recorded_dashboard_dark.png)

---

## Results at a glance

Each number has its own test scope. Don't merge them into one accuracy figure. The full history of every model we compared, and how each step improved, is in **[docs/MODEL_DEVELOPMENT.md](docs/MODEL_DEVELOPMENT.md)**.

| What | Result | Test |
|---|---|---|
| Made / missed, offline (Combined GRU) | Balanced accuracy **80.5%** (camera JX) / **86.0%** (camera JY); 75/88 and 78/88 correct | New session, never trained on: 88 shots seen by 2 cameras |
| Made / missed, fully automatic live pipeline | **66/88** per camera (balanced ≈70%); 33/44 on the practice recording | The app finds and tracks shots by itself |
| Always guess "missed" (baseline) | 76% accuracy, but **50%** balanced | Why we report balanced accuracy |
| Detector fine-tuning | False balls **67 → 4**, false hoops **48 → 0** | 44 held-aside practice frames |
| Form scorer (V1 upper) | Arm-fault AUC **0.80** (classical upper-body scorer 0.74) | Locked test: 3 new shooters, 299 shots |
| Small pose model (distilled) | Keypoint PCK@0.1 **0.16 → 0.61** | TrackID3x3 court footage |
| Court mapping | **39 of 44** shots located, 5 withheld rather than guessed | Practice recording |

**Live demo note:** a made/missed result appears **about 3 seconds after the shot**, because the model waits to see the ball pass the rim. Shots rescued by the recovery tracker take about 6 seconds. The dashboard shows a live **Result timing** panel. See [docs/LIVE_DEMO_LIMITATIONS.md](docs/LIVE_DEMO_LIMITATIONS.md).

---

## Run the dashboard

Model weights, videos and caches are local assets and are not in Git. The practice-asset bundle is attached to the GitHub release `practice-assets-v1`.

**Windows (NVIDIA GPU):**

```powershell
.\.venv-integration\Scripts\python.exe -m app.main --device cuda
```

**MacBook (Apple Silicon):** extract the dashboard bundle, then:

```bash
bash start-dashboard-mac.sh
```

Open **http://127.0.0.1:8766**, then choose one of:
- **Shooting analysis → Recorded review**: saved results for the practice recording;
- **Upload video**: analyse your own MP4/MOV;
- **Live camera**: iPhone via Continuity Camera, or **Play practice sample** to test without a camera.

Guides:

| Topic | Guide |
|---|---|
| Live camera, posture feedback, room / miniature-hoop mode, court mode | [app/live/README.md](app/live/README.md) |
| Upload workflow | [app/uploads/README.md](app/uploads/README.md) |
| Recorded review pages | [app/recorded/README.md](app/recorded/README.md) |
| Mac rehearsal checklist | [docs/mac_demo_rehearsal.md](docs/mac_demo_rehearsal.md) |
| Standalone iPhone/Mac live page | [live-demo/README.md](live-demo/README.md) |
| Standalone pose app (exports, TensorRT/OpenVINO) | [app/pose/README.md](app/pose/README.md) |

### Posture feedback in the live demo

1. Before **Start**, tick **Match shots and enable pose feedback**.
2. Choose a saved reference profile, or enter the player and hand to record 10 reference shots.
3. Click **Select shooter**.

The latest cue appears beside the video, with the phase and joint highlighted, and the full history is listed below. In recorded review, the **Pose consultant** page shows the cue for each shot and the session's **recurring posture cues**.

---

## Environments

Use separate virtual environments; their pins differ on purpose.

| File | Environment | Used for |
|---|---|---|
| `requirements-live-dashboard.txt`, `requirements-upload.txt` | `.venv-integration` | Dashboard: recorded review, upload, live camera |
| `requirements-video.txt` (includes `requirements.txt`) | `.venv-video` | Shooting notebooks and models |
| `requirements-pose.txt` / `requirements-pose.lock.txt` | `.venv-pose` | Pose notebooks and frozen scorers (the lock file must match exactly) |
| `requirements-export.txt` | `.venv-export` | ONNX / OpenVINO / TensorRT exports only |
| `requirements-integration.txt` | `.venv-integration` | Recorded shooting + pose + court integration |

**PyTorch:** install the right platform build first, then the requirements file. For the recorded NVIDIA shooting environment (CUDA 12.6):

```powershell
& .\.venv-video\Scripts\python.exe -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
& .\.venv-video\Scripts\python.exe -m pip install -r requirements-video.txt
```

RTX 50-series GPUs need the `cu128` index or newer (the pose environment used `cu130`). On a CPU-only machine use `https://download.pytorch.org/whl/cpu`. SAM 2 assets are separate local files; see `configs/notebook_paths.example.json`.

---

## Repository layout

No files were moved in the 26 November reorganisation. Model manifests, notebooks and bundle builders pin many paths by SHA-256. A code map grouped by stream is in [docs/SYSTEM_OVERVIEW.md](docs/SYSTEM_OVERVIEW.md#code-map).

| Folder | Contents | Main owner |
|---|---|---|
| `app/` | Dashboard (`recorded/`, `live/`, `uploads/`), standalone pose app, offline shooting workflow | all |
| `courtvision/` | Shared models and pipeline code: detection, tracking, classifiers, `pose/`, `backend/`, `court_registration_v2/`, `uploads/` | all |
| `live-demo/` | Live engine shared by the dashboard, plus the standalone iPhone/Mac page | Justin |
| `integration/` | Joins shooting, pose and court per shot for recorded review | Justin |
| `notebooks/` | `shot_0*` (shooting), `pose_0*` (pose), `integration/`, `shooting_presentation_20261126` | Justin, Jin Xiang |
| `docs/` | Documentation, figures and evidence records; start at [docs/README.md](docs/README.md) | all |
| `data/`, `configs/` | Small committed labels, splits, manifests, result records and settings | all |
| `scripts/`, `tools/`, `tests/` | Validation scripts, labelling and demo tools, test suites | all |
| `archive/` | Earlier notebooks and READMEs, kept unchanged for history | — |

Work streams and branches:
- **Shooting:** Justin; branches `2.0`, `experiment/*`.
- **Pose:** Jin Xiang; `pose/*` branches, plan in [docs/pose_plan.md](docs/pose_plan.md).
- **Court mapping and backend:** Xin Chian; `feature/court-mapping` → `feature/automatic-court-segmentation`.
- **Cloud deployment:** `feature/cloud-deployment`.
- **Integrated branch:** `feature/live-pose-court`.

---

## Notebooks

Select the matching kernel (`.venv-video` for shooting, `.venv-pose` for pose). Run the setup cell, and leave `RUN_EXPERIMENTS = False` to **view saved results without retraining**. Reproduction cells train or write caches; don't *Run All* in reproduction mode.

| Notebook | Contents |
|---|---|
| `notebooks/shot_01_data_and_eda.ipynb` | Sources, labelling, class balance, public data, new-visit paired cameras |
| `notebooks/shot_02_modelling.ipynb` | Rule baseline → image classifiers → trajectory GRU; ablations and architecture comparison |
| `notebooks/shot_03_evaluation.ipynb` | Frozen tests, new-visit results, live-pipeline replay, sparse-input experiments |
| `notebooks/shooting_presentation_20261126.ipynb` | Presentation evidence for the shooting stream (`docs/presentation/shooting_20261126/`) |
| `notebooks/pose_01_data_and_eda.ipynb` | SPL and own-footage pose data, preprocessing, fault injection |
| `notebooks/pose_02_modelling.ipynb` | Baselines → deep models → MotionBERT → upper-body scoring; training-techniques table |
| `notebooks/pose_03_evaluation.ipynb` | Frozen final tests, deployment speed, outcome-from-pose test |
| `notebooks/integration/recorded_pipeline_evaluation.ipynb` | Shooting + pose + court on the recorded session; live rehearsal audits |
| `notebooks/integration/upload_workflow_evaluation.ipynb` | Upload workflow evaluation |

---

## Tests

```bash
node --test tests/*.js
```

```bash
python -m unittest discover -s tests
```

The integration checks run each suite in its own environment:

```powershell
& .\.venv-video\Scripts\python.exe -m integration.checks shooting
& .\.venv-integration\Scripts\python.exe -m integration.checks integration
```

Some tests need local model assets and caches, and fail or skip without them. Tests check software behaviour, not new accuracy.

---

## Git rules

Commit source, notebooks, reviewed labels, manifests, small figures and docs. Keep videos, weights, exports, caches, virtual environments and `outputs/` out of Git (see `.gitignore`). Don't blanket-ignore CSV, JSON or PNG: they hold labels, protocols and evidence.

The previous, longer README (notebook cell guide and recorded-integration history) is preserved at [archive/documentation/README_before_reorganisation_2026-11-26.md](archive/documentation/README_before_reorganisation_2026-11-26.md). The assignment brief is [misc/ProjectBriefing.pptx](misc/ProjectBriefing.pptx).
