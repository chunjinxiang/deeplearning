# CourtVision

CourtVision analyzes basketball shots from a live camera or uploaded video. The practice demo runs a bundled 20-second basketball clip through the same detector and shot classifier used by the live dashboard.

## Run the practice sample

Use 64-bit Python 3.13 (3.12 is also supported) and Git. CPU inference works without a webcam or GPU. For automatic downloads from this private repository, sign in to GitHub CLI with an account that has read access (`gh auth login`). If you prefer using your browser, download the ZIP as described below.

```sh
git clone --branch feature/cloud-deployment https://github.com/chunjinxiang/deeplearning.git
cd deeplearning
```

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe tools/setup_demo_assets.py
.\.venv\Scripts\python.exe -m pip install -r requirements-upload.txt
.\.venv\Scripts\python.exe -m app.main --device auto
```

**macOS (Apple Silicon)**

```sh
python3.13 -m venv .venv
.venv/bin/python tools/setup_demo_assets.py
.venv/bin/python -m pip install -r requirements-upload.txt
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m app.main --device auto
```

Open [Shooting analysis in live mode](http://127.0.0.1:8766/?mode=live), select **Combined GRU**, and click **Play practice sample**. For a first run, leave pose feedback, court mapping, and room recovery off. You should see the video, detection boxes, and shot counts. Click **Stop** for the final totals. Playback speed and the number of frames processed depend on your hardware. Stop the server with Ctrl+C.

**Using a ZIP you already have?** Download `courtvision-practice-v1.zip` from the [practice assets release](https://github.com/chunjinxiang/deeplearning/releases/tag/practice-assets-v1) in your signed-in browser, or use the team's matching `CourtVision-dashboard.zip`. Add `--from-zip "path/to/the.zip"` to the asset setup command above. The installer extracts the required files, verifies their SHA-256 checksums, and reuses verified files on later runs. If a local file differs, the installer identifies it so you can move it aside before retrying. The ZIP includes the frozen shooting and pose models, the sample, and its reference profile. Historical recording caches are separate.

## Run the sample-only Docker demo locally

Use Docker with Linux containers and BuildKit. Place the [practice release ZIP](https://github.com/chunjinxiang/deeplearning/releases/tag/practice-assets-v1) at `outputs/release-assets/courtvision-practice-v1.zip`, creating the directory if needed. From the repository root run:

```sh
docker build --platform linux/amd64 -t courtvision-practice .
docker run --rm -p 127.0.0.1:7860:7860 courtvision-practice
```

To download directly from the private release when the ZIP is absent, supply a repository read token through the environment variable `GH_TOKEN` and add `--secret id=GH_TOKEN,env=GH_TOKEN` to the build command. The build stage verifies the release files. Only the shooting runtime assets and fixed sample are copied into the final image.

If antivirus or a managed proxy inspects HTTPS on your laptop and pip reports `CERTIFICATE_VERIFY_FAILED`, pass its trusted public CA certificate in PEM format with `--secret id=pip_ca,src=path/to/ca.pem`. This supplies the certificate to pip during the build and keeps TLS verification enabled.

Open [the practice demo](http://127.0.0.1:7860), click **Analyze practice sample**, and follow the frame counter. The server processes all 600 frames using the deployed detector and Combined GRU. Click a shot timestamp to seek the video. Additional visitors share the current run; **Analyze again** starts a fresh run after completion. To inspect the same result as JSON, open [the run status](http://127.0.0.1:7860/api/practice).

For a comparison, the full-frame Windows CPU dashboard run using JPEG quality 90 returned missed attempts starting at 1.13 s and 9.27 s, then an unknown attempt at 19.33 s whose ending extends beyond the clip. The sample-only runner uses the same input encoding and reports model loading and total wall time. These are development-clip predictions.

With the container running, use `python tools/check_practice_demo.py` from a second terminal to run the sample and check all three event windows, decisions, reasons, and totals against that Windows reference.

## Start here

**New uploaded-video workflow:** see [setup and run instructions](app/uploads/README.md),
[validation and handoff](docs/upload_workflow_handoff.md), and the separate
[upload evaluation notebook](notebooks/integration/upload_workflow_evaluation.ipynb).
Recorded review and live camera remain available in the existing three-page dashboard.

Use the existing `.venv-video` kernel in VS Code for saved notebook results. There are **three shooting notebooks and one separate integration notebook**; pose notebooks remain teammate skeletons on this branch.

| Notebook | Purpose | Latest sections |
|---|---|---|
| [shot_01_data_and_eda](notebooks/shot_01_data_and_eda.ipynb) | Source review, annotation, balance, crops and trajectory preparation | Public footage and paired JX/JY visit |
| [shot_02_modelling](notebooks/shot_02_modelling.ipynb) | Baselines, visual MLP/CNN, trajectory/fusion pilots, GRU training and tuning | Longer endings, reflection and saved combined GRU |
| [shot_03_evaluation](notebooks/shot_03_evaluation.ipynb) | Frozen comparisons, failure visuals, automatic pipeline evaluation | Paired cameras, live replay and sparse-input comparisons |
| [pose_01_data_and_eda](notebooks/pose_01_data_and_eda.ipynb) | Pose data/EDA | Teammate skeleton; untouched by shooting cleanup |
| [pose_02_modelling](notebooks/pose_02_modelling.ipynb) | Pose modelling | Teammate skeleton |
| [pose_03_evaluation](notebooks/pose_03_evaluation.ipynb) | Pose evaluation | Teammate skeleton |
| [recorded_pipeline_evaluation](notebooks/integration/recorded_pipeline_evaluation.ipynb) | Combined shooting + pose + court checks | Latest full-recording results and playback map: **cell 19**, standalone after kernel restart. Cells 15/17 preserve the initial milestone |

Each shooting notebook starts with contents links. Cell numbers in these guides count **all Markdown and code cells**, not execution counters such as `[5]`. The cleanup preserved cell order and all experiment code cells.

### Review results after a kernel restart

For the three shooting notebooks (the integration notebook's display cells run independently):

1. Run **cell 2 (setup)** in the chosen shooting notebook.
2. Leave `RUN_EXPERIMENTS = False`. **Run All** then displays the notebook's saved tables, curves and figures. It does not run the historical experiments, retrain models, decode videos or write experiment artifacts.
3. These displays are **saved evidence**, not newly verified performance. The setup reads the notebook's saved outputs once. Save the notebook before restarting if you have just produced new results.
4. You can also read the existing outputs without running any cells.

### Reproduce a selected experiment

Set `RUN_EXPERIMENTS = True` in setup, then run the selected section's prerequisite cells in order. Some sections depend on earlier variables and local cached artifacts; this cleanup does not make every historical cell standalone. Existing per-experiment `RUN_*` flags still apply. **Do not Run All in reproduction mode**: some historical cells train, extract features, or write caches without another flag.

Set `PLAY_REVIEW_VIDEOS = True` for optional playback where the section exposes a playback flag. Video-rendering cells still require their local source media and prerequisites. Embedded base64 videos were removed to reduce notebook size; the rendering code, static figures and source media were retained. Some historical video-only cells must be selected explicitly in reproduction mode.

The original loops and experiment settings remain visible directly in the notebooks. Shared model definitions remain in `courtvision/` so the notebooks and applications use compatible architectures. Review the observations and explain them in your own words during Q&A.

### Local paths and assets

The notebooks discover the project from their folder, or from `COURTVISION_ROOT`. Internal paths now use that root. A few historical SAM experiments depend on external assets that have not been moved:

- Copy [configs/notebook_paths.example.json](configs/notebook_paths.example.json) to `.local-notebook-paths.json` and fill in local locations when reproducing on another machine.
- `sam_assets`: existing SAM pilot directory containing its assets and vendor dependencies.
- `sam_fusion`: historical SAM fusion comparison directory.
- `sam_repeat`: historical 21-shot repeat directory.
- `experiment_workspace`: parent directory containing other historical experiment folders.

This machine's settings have been filled in. The local settings file is ignored by Git. Review mode does not need these assets. Reproduction requires the original videos, weights, caches and hash-verified input records; missing artifacts are not silently regenerated or downloaded.

## Current model and evidence

The **combined GRU** is a learned trajectory classifier. “Combined” means **reflected training plus a longer ending**, not visual CNN/trajectory fusion. Its three frozen checkpoints, normalization and sampler are preserved under `outputs/gru_combined_reflected_long_v1/`. The live prototype uses YOLO detections and tracking to form inputs; geometric logic proposes attempts, but its outcome is discarded before the learned made/missed decision.

| Evaluation | Correct outcomes | Balanced accuracy / scope |
|---|---:|---|
| Combined GRU, JX new-visit view | 75/88 (85.23%) | 80.49%; annotated attempts, SAM tracks, one unknown |
| Combined GRU, paired JY view | 78/88 (88.64%) | 86.00%; same 88 shots, one unknown |
| Automatic live-pipeline development replay, full frames | 33/44 (75.00%) | 75.00%; automatic proposals and YOLO tracks |
| Sparse-input candidate, approximately 10 fps | 31/44 (70.45%) | 70.09%; development experiment, seven previously correct misses lost |
| Sparse-input candidate, approximately 5 fps | 26/44 (59.09%) | Thirteen attempts remain undetected |

The JX/JY views are paired observations, **not 176 independent shots**. They do not measure live miniature-hoop accuracy. The sparse-input candidate preserves full-frame decisions on this replay but has not replaced the demo sampler. Frozen test results are retained; later experiments informed by them are development work.

Earlier public benchmark, same-visit visual MLP/CNN, trajectory and fusion-pilot results remain in the notebooks, including weaker attempts, class recalls and failure plots. Do not mix their percentages with these results or represent synthetic accuracy as real performance. Historical milestone summaries are preserved [here](archive/documentation/shooting_milestones_before_cleanup_20261114.md).

## Applications and remaining work

- [Offline shooting workflow](app/README.md): video input, automatic proposals, SAM tracking, frozen GRU outcomes and an annotated review video. It has a camera-specific practice preset and runs offline.
- [Live camera prototype](live-demo/README.md): iPhone/Mac setup, YOLO boxes, observed ball trail and combined-GRU outcomes. It uses a different input pipeline from the SAM evaluation.
- `app/main.py` runs the local recorded-review screen: video, saved shooting outcome, pose feedback and local paint location. See [run instructions](app/recorded/README.md). Finished model selection, full-video pose/court coverage, miniature-hoop validation and continuous live integration remain unfinished.

Next: validate actual demonstration-device timing and miniature-hoop detection/coverage, then integrate with teammates under the agreed application interfaces. Keep the frozen reference results intact. Cleanup itself does not change the model or improve measured accuracy.

## Folder guide and ownership

| Location | Keep here |
|---|---|
| `notebooks/shot_*.ipynb` | Three shooting workflow notebooks |
| `notebooks/pose_*.ipynb`, `courtvision/pose/` | Teammate pose workspace |
| `notebooks/integration/`, `integration/` | Combined evaluation notebook, adapters, review records and small result snapshots |
| `courtvision/backend/`, `courtvision/court_registration_v2/` | Court mapping service, frame/identity processing, calibration and registration |
| `app/pose/` | Teammate pose runtime, replay and live application code |
| `courtvision/` | Shared models, detection/tracking, evaluation and historical baselines |
| `app/` | Offline shooting workflow and future combined dashboard |
| `live-demo/` | Separate real-time camera prototype and portable transfer tooling |
| `data/`, `configs/` | Reviewed labels, manifests, source/split records and settings |
| `docs/figures/`, `docs/results/` | Small presentation figures and reviewed result summaries |
| `videos/`, `outputs/`, `.cache/` | Local media, model runs, reusable caches and backups; generated assets stay out of Git |
| `scripts/`, `tests/` | Preparation/reproduction tools and software checks |
| `archive/` | Earlier notebooks and documents; development history, not active entry points |
| `misc/` | Assignment brief and reference material |

Do not delete a helper just because it is not in the main notebook path: historical experiments and frozen manifests can depend on it. Archived notebooks remain unchanged; do not Run All on them. Separate feature branches are useful for parallel pose/court work; coordinate shared dependency and application changes before merging. No teammate branch was merged in this cleanup.

## Environment and checks

Use the existing working environment; no reinstall is required for this cleanup. `requirements.txt` lists direct notebook/shared-model dependencies. `requirements-video.txt` includes those dependencies and preserves the tested shooting stack pins. The pandas bound now permits the installed pandas 3.x. The Mac demo keeps its own requirements and setup instructions.

For recreating the Windows shooting environment, install the appropriate PyTorch platform build before the requirements. The recorded NVIDIA environment uses torch 2.14.1 and torchvision 0.29.1 with CUDA 12.6:

```powershell
& .\.venv-video\Scripts\python.exe -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
& .\.venv-video\Scripts\python.exe -m pip install -r requirements-video.txt
```

SAM vendor code/weights are separate local assets; these requirements do not install them. The requirements describe the existing stack, not a newly tested clean-machine installation.

Run the original shooting checks from the project root (the integration branch
also contains pose/court tests with a separate environment):

```powershell
& .\.venv-video\Scripts\python.exe -m integration.checks shooting
& .\.venv-integration\Scripts\python.exe -m integration.checks integration
```

Some artifact-dependent tests skip when local caches are absent. These tests check software behavior and prediction compatibility, not new accuracy on footage. Review-mode notebook execution also does not validate every optional training branch.

## Git and recovery

Commit the notebooks, source, reviewed annotation CSVs/manifests, useful static figures and documentation. Keep videos, weights, exports, feature caches, environments, local path settings and generated outputs ignored. Do not blanket-ignore all CSV, JSON or PNG files: they include useful labels, protocols and presentation evidence.

Before cleanup, the files being edited were copied into `outputs/cleanup_backup_20261114_144633/originals.zip`, alongside a tracked-file hash record. The previous committed state is `b393e04d31e1ee1201555d82f9471e9e33a10b61`. The backup is local and ignored; existing history remains in Git. No model weights, labels, experiment caches or shared inference code were moved by the cleanup.

See the [assignment brief](misc/ProjectBriefing.pptx). Prioritise reliable detection and learned made/missed classification, honest evaluation, and a working demonstration.

## Recorded integration branch

`integration-shots_pose_court` adds the teammates' pinned runtime sources through
an adapter; it does not replace the shooting model or merge their research
notebooks. See [the integration guide](integration/README.md) and
[source provenance](integration/upstream_manifest.json).

The latest recorded check preserves **44 shooting outcomes**, with **43 shooter
matches, 32 pose cards and 39 estimated court locations** across the recording.
Shot 3 identity is user-confirmed; its form score and location remain withheld.
The reviewed late restart recovered locations for shots 42 and 43. Shot 44 now
uses a stable position from frame 9697, 0.17 seconds before release. Its unstable
release observation remains withheld; the earlier position is labelled as an estimate.
Shot 37 now has a verified release match and location even though its longer
form-analysis window is incomplete; its pose score remains unavailable.
Confirmed paint calibration includes manual restarts and unmapped gaps;
coordinates are unitless, not distances or three-point labels.

The all-15 batch added **10 visual-review-assisted locations**, not automatic live
recoveries. Shots **3, 24, 28, 36 and 40** remain withheld. All 29 previous locations,
shooting outcomes and pose records are preserved.

Open `notebooks/integration/recorded_pipeline_evaluation.ipynb`, **cell 27**, for
the latest comparison, all-15 audit and evidence images. **Cell 29** plays full
action clips; edit `REVIEW_SHOTS` to select cases. Cells 15–25 retain earlier
milestones. **Cell 31** explains the five remaining abstentions with a tracking
timeline, source images and next steps. It adds no locations or app changes.
**Cell 33** contains the tested pose-contact hypothesis for shots 3/28, with
all-44 comparison and source images. It was not promoted; coverage stays 39/44.
**Cell 35** shows the reviewed 180-frame contact reference, image examples and
frozen-check results. This small provisional review adds no court locations.
**Cell 37** tests sustained support after persistent warnings for shots 3/28.
Neither qualifies; source images and rejection graphs explain why. No app change.
Cells 27, 29, 31, 33, 35 and 37 each run independently after a kernel
restart in the normal shooting kernel. No training or inference runs. The earlier
integration history and figures were moved intact from shooting evaluation into
this notebook; `shot_03_evaluation` now contains a navigation link instead.
The recorded app now has a dark sports shooting dashboard, filtered shot library,
playback/all-shot map modes and shared Shooting / Pose / Court navigation. It reuses
the same saved results; additional model selection remains a later milestone.
The Pose Consultant includes 33 eligible saved skeleton overlays, slow motion
and unchanged feedback cards. Court map now adds an attempt-density heatmap,
paint-relative region statistics and coordinated filters using the 39 saved
locations; the five unmapped attempts remain withheld. See
`app/recorded/README.md` for run and review steps.
`integration/combine_results.py` creates one app-facing record per shot, keeping
shooting, pose and court availability separate. `app/main.py` serves the recorded
review UI implemented under `app/recorded/`; no models run in this presentation layer.
These checks establish data compatibility, not new accuracy or live performance.
The original pose research notebooks stay on `pose/dev`; this branch's pose
notebook placeholders were not overwritten. The original court research and
training history stay on `feature/automatic-court-segmentation`.

Use `requirements-integration.txt` only in `.venv-integration`; leave the working
shooting environment and `requirements-video.txt` intact. Model files, recorded
videos, pose caches and local runtime results remain ignored. Commit the small
result snapshot and presentation figure alongside source and tests.
