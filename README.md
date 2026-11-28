# CourtVision

**Basketball shot analytics with deep learning and computer vision.** AAI3001 Computer Vision and Deep Learning, Group P1-16: Chun Jin Xiang · Justin Tan · Lim Xin Chian · Thaw Zin Lin · Ng Jun Yang. 

For every shot, CourtVision answers three questions and shows the answers in one dashboard:

| Question | How | Page |
|---|---|---|
| **Made or missed?** | YOLO11 finds the ball and hoop; a GRU (or 1D CNN) classifies the ball's path around the rim | Shooting analysis |
| **How consistent was the form?** | YOLO11-pose keypoints + MotionBERT features, compared with the player's own 10 reference shots → 0–100 score and a **posture cue** (e.g. *"Release: shooting elbow further out than your usual shots"*) | Pose consultant |
| **Where was it taken?** | 4 clicked paint corners → homography → shooter's feet just before release | Court map |

It runs on a **live iPhone camera**, an **uploaded video** or a **recorded session**. It runs locally (Windows + NVIDIA GPU, or a MacBook M4) and in the cloud (Docker on Hugging Face Spaces; see [Run on the cloud](#run-on-the-cloud)).

**Try CourtVision:** [Open the dashboard](https://cretis-courtvision-practice.hf.space/) to explore the 20-second practice recording. For the submitted 66-second clip, follow the [red-player pose demo](#red-player-pose-demo-66-seconds). Its benchmark compares the hosted CPU and the RTX 4050 on the same four scored shots.

![Shooting analysis page](docs/figures/recorded_dashboard_dark.png)

## Contents

1. [How CourtVision meets the project rubric](#how-courtvision-meets-the-project-rubric)
2. [How it works](#how-it-works)
3. [Our data](#our-data)
4. [Models](#models)
5. [Results at a glance](#results-at-a-glance)
6. [How the models improved](#how-the-models-improved)
7. [Limitations](#limitations)
8. [Scalability and future work](#scalability-and-future-work)
9. [Run the dashboard](#run-the-dashboard)
10. [Run on the cloud](#run-on-the-cloud)
11. [Environments](#environments)
12. [Repository layout](#repository-layout)
13. [Notebooks](#notebooks)
14. [Tests](#tests)
15. [Git rules and history](#git-rules-and-history)

| Further reading | |
|---|---|
| [docs/USER_GUIDE.md](docs/USER_GUIDE.md) | **How to use the site**: every page, upload and live setup, reading results, troubleshooting |
| [docs/MODEL_DEVELOPMENT.md](docs/MODEL_DEVELOPMENT.md) | Every model we built or compared, with numbers and test scope |
| [docs/LIVE_DEMO_LIMITATIONS.md](docs/LIVE_DEMO_LIMITATIONS.md) | Live-demo latency (measured) and what to say on stage |
| [docs/SYSTEM_OVERVIEW.md](docs/SYSTEM_OVERVIEW.md) | Pipeline explained, plus a code map |
| [docs/pose_report.md](docs/pose_report.md) | Pose stream report with figures and progress charts |
| [docs/COURT_CALIBRATION.md](docs/COURT_CALIBRATION.md) | Court calibration: which lines are the key, how to check corners, what the map can place |
| [docs/README.md](docs/README.md) | Index of all documentation |

---

## How CourtVision meets the project rubric

| Rubric | What we did | Evidence |
|---|---|---|
| **Dataset**: collect and annotate own data | Filmed two practice visits ourselves (visit 2: two iPhones synchronised by audio, 88 shots labelled in both views) plus miniature-hoop rehearsals. Labelled 245 detector frames, court masks, shot outcomes and release frames with our own tools, and 400 TrackID3x3 shots. Curated public sets: Roboflow basketball, Basketball-51, TrackID3x3, SPL motion capture, COCO. Splits are by shot, session or player; test footage was locked before any prediction. | [Our data](#our-data), [pose report §2](docs/pose_report.md) |
| **Model development**: model choice and training strategies | Detector: YOLO11n fine-tuned twice on our frames. Made/missed: a ball-trajectory GRU that only updates on frames where the ball was seen, compared with a 1D CNN, an MLP and a ResNet18 image classifier; class-weighted cross-entropy, AdamW, gradient clipping, mirror augmentation, 3-seed ensembles. Pose: personalised scoring that compares frozen MotionBERT features (legs masked) with each player's own 10 reference shots, chosen over a CNN, a transformer and a comparator we trained ourselves; the Lite pose detector was distilled from YOLO11x into YOLO11n-pose, and later fine-tunes added COCO replay to avoid forgetting (M3, used for skeleton display only). Final tests were pre-registered and run once on frozen models. | [MODEL_DEVELOPMENT.md](docs/MODEL_DEVELOPMENT.md), [pose report §4](docs/pose_report.md) |
| **Model deployment**: local and cloud, optimised | Local: Windows + NVIDIA GPU, MacBook (Apple Silicon) and CPU-only. Optimised pose models: TensorRT FP16 (Lite up to 370 FPS) and OpenVINO INT8 on CPU (Lite up to 93 FPS), exported via ONNX. Cloud: the whole dashboard in Docker on a public Hugging Face Space; it reproduces the Windows results on the practice clip and the laptop's pose scores within 0.33 points. The dashboard itself runs the PyTorch models; the optimised exports run in the standalone pose app. | [Run on the cloud](#run-on-the-cloud), [pose report §6](docs/pose_report.md), [app/pose/README.md](app/pose/README.md) |
| **User interface** | One dashboard with three pages (Shooting analysis, Pose consultant, Court map) and three sources (live camera, uploaded video, recorded session). Feedback is a plain sentence ("Release: shooting elbow further out than your usual shots"); a Result timing panel explains the ~3 s delay; the app says "unknown" instead of guessing; uploads are checked and explain what is missing; each cloud visitor gets a private session. | [screenshot](docs/figures/recorded_dashboard_dark.png), [Run the dashboard](#run-the-dashboard), [USER_GUIDE.md](docs/USER_GUIDE.md), [LIVE_DEMO_LIMITATIONS.md](docs/LIVE_DEMO_LIMITATIONS.md) |
| **Scalability** | See below. | [Scalability and future work](#scalability-and-future-work) |

---

## How it works

![CourtVision architecture: pipeline and the three model stages with tensor shapes](docs/figures/architecture/courtvision_architecture.png)

The same flow as text:

```
Live camera / uploaded video
 └─ YOLO11n detector (fine-tuned on our frames): ball · hoop · player
     ├─ SHOOTING  track ball + hoop → detect a shot → ball path around the rim (32 steps × 6 values)
     │            → GRU or 1D CNN (3 trained copies averaged) → MADE / MISSED / UNKNOWN
     ├─ POSE      select the shooter → YOLO11-pose keypoints → find the release
     │            → MotionBERT features vs the player's 10 reference shots
     │            → 0–100 consistency + posture cue (phase · joint · direction)
     └─ COURT     click 4 paint corners once → homography + floor tracking
                  → shooter's feet just before release → half-court point
 → one record per shot → dashboard: Shooting analysis · Pose consultant · Court map
```

- **32 time steps.** Each shot becomes 32 snapshots of the ball, from 0.75 s before to 1.25 s after its closest approach to the rim.
  - Each snapshot holds the ball's position relative to the hoop (in hoop widths), its velocity, and whether the ball was actually seen.
  - Measuring relative to the hoop makes a shot look the same at any camera distance.
  - The GRU only updates when the ball was seen, so hidden frames are never treated as real positions.
- **MotionBERT** is a transformer pretrained on large amounts of human motion.
  - We use its first block, frozen, with the legs masked.
  - We measure how far a shot's features are from the player's own reference shots: far from usual gives a low score.
  - A per-joint, per-phase deviation map names the biggest difference, which becomes the posture cue.
- **Homography** is a 3 × 3 mapping from the floor in the camera image to a flat top-down court.
  - Four clicked corners of the painted key define it exactly.
  - It is only valid for points on the floor, so we map the shooter's **feet** just before release, because players jump.
- The geometric rim rule only **proposes** that a shot happened. Its made/missed verdict is discarded, and a neural network decides.

Details: [docs/SYSTEM_OVERVIEW.md](docs/SYSTEM_OVERVIEW.md).

---

## Our data

| Source | Own? | Used for |
|---|---|---|
| Practice visit 1: 4K phone, 2 players | **Filmed by us** | Detector frames; shot training, validation and test; pose adaptation |
| Visit 2 (6 Nov): **two iPhones synchronised by audio**, 88 shots labelled in both views | **Filmed by us** | Clean test, never used in training; pose two-phone test |
| Miniature-hoop room rehearsals (18–24 Nov) | **Filmed by us** | Room-mode development and rehearsal checks |
| 245 detector frames (Roboflow), court masks (CVAT), shot and release labels (our tools) | **Labelled by us** | Detector, court experiments, outcome labels |
| Roboflow basketball set · Basketball-51 (10,279 clips) · TrackID3x3 (400 shots labelled by us) · SPL Open Data (583 motion-capture free throws) · COCO | Public, curated | Detector starting point, image-classifier pretraining, extra trajectories, pose training, pose-model replay |

- **Splits:** always by shot, recording session or player, never by random frames. Test footage was locked before any prediction.
- **Labelling tools:** `tools/shotannotation.py`, `tools/label_session.py`, `tools/label_release.py`, `tools/review_shots.py`.

---

## Models

| Part | Deployed | Selectable alternatives | Also tried (not deployed) |
|---|---|---|---|
| Detector | YOLO11n `best_custom_v2.pt`, fine-tuned twice on our frames | — | Public-only YOLO11n; higher confidence thresholds |
| Made / missed | **Combined GRU**: 1,186 parameters × 3 seeds, trained on 126 shots with a longer ending and mirror augmentation | **Trajectory 1D CNN**, recommended for the miniature hoop | Geometric rim rule; trajectory MLP; ResNet18 image classifier (+ MLP / temporal CNN / GRU heads); 525-shot GRU |
| Pose estimator | yolo11m-pose (Accurate) | Distilled yolo11n-pose (Lite); M3 (skeleton display only) | M2, L2 fine-tunes |
| Form scorer | **V1 upper**: MotionBERT block 1, legs masked | V1 upper + A (fusion); A (classical upper body) | B2, temporal CNN, transformer, comparator, 3D lifter, fine-tuned MotionBERT, V3 |
| Court | Manual 4-corner calibration + homography + floor tracking | — | Segmentation CNN, keypoint CNN, U-Net, ResNet18 transfer |

Training settings, parameter counts and the reason each model was kept or dropped: [docs/MODEL_DEVELOPMENT.md](docs/MODEL_DEVELOPMENT.md).

---

## Results at a glance

Each number has its own test scope, so don't merge them into one accuracy figure. **Balanced accuracy** is the average of made-recall and missed-recall. Most shots are misses, so plain accuracy flatters a model that always says "missed".

| What | Result | Test |
|---|---|---|
| Made / missed, offline (Combined GRU) | Balanced accuracy **80.5%** (camera JX) / **86.0%** (camera JY); 75/88 and 78/88 correct | Visit 2, never trained on: 88 shots seen by 2 cameras |
| Made / missed, fully automatic live pipeline | **66/88** per camera (balanced ≈70%); 33/44 on the practice recording | The app finds and tracks shots by itself |
| Always guess "missed" (baseline) | 76% accuracy, but **50%** balanced | Why we report balanced accuracy |
| Detector fine-tuning | False balls **67 → 4**, false hoops **48 → 0**; val mAP50 0.973 | 44 held-aside practice frames; 40-image validation split |
| Form scorer (V1 upper) | Arm-fault AUC **0.80** (classical upper-body scorer A: 0.74) | Locked test: 3 new shooters, 299 shots |
| Small pose model (distilled) | Keypoint PCK@0.1 **0.16 → 0.61** | TrackID3x3 court footage |
| Court mapping | **39 of 44** shots located, 5 withheld rather than guessed | Practice recording |
| Live latency | Result about **3 s** after release (about 6 s for recovered shots) | Replay of the live engine, 44 shots |

---

## How the models improved

**Made / missed: from a hand-written rule to a learned trajectory model**

| Step | Model or change | Result |
|---|---|---|
| 1 | Geometric rim-crossing rule | 36/37 on tuning footage, but **0/44** on a new recording (26/44 after fixes) |
| 2 | ResNet18 image classifier, pretrained on Basketball-51 | 73.0% on the public test, but found only **1 of 4** makes on our footage |
| 3 | Track the ball, classify its path with a GRU; window centred on the rim | Balanced accuracy 55.5% → **69.9%** (recording-to-recording test) |
| 4 | Longer ending (sees rebounds) | 69.2% → **82.6%** (practice validation); 65.5% → **84.5%** (unseen public camera) |
| 5 | Mirror augmentation + longer ending = **Combined GRU** | Public tripod clip 75.0% → **93.8%** |
| 6 | Clean test on visit 2 | **80.5% / 86.0%** balanced (two cameras) |

**Shot classifier accuracy and runtime.** Accuracy is the original balanced accuracy on 88 held-out shots filmed by both cameras. For timing, all three networks received the same 21 prepared trajectories from the [180-second upload evaluation](docs/upload_validation/long_clip_v1/README.md), one shot per call.

| Three-seed classifier | Camera JX balanced accuracy | Camera JY balanced accuracy | Ryzen 7 8845HS CPU (ms/shot) | RTX 4050 Laptop GPU (ms/shot) |
|---|---:|---:|---:|---:|
| Combined GRU | **80.5%** | 86.0% | 4.420 | 14.567 |
| Trajectory 1D CNN | 78.3% | **87.6%** | 0.200 | 0.949 |
| Trajectory MLP | 78.0% | 76.3% | 0.066 | 0.304 |

Each time is the median of 210 calls per model and device after two warm-up passes (PyTorch 2.14.1+cu130, one CPU thread, synchronized GPU timing). Each call starts with a normalized 32 × 6 tensor already on the device, runs three networks and averages their probabilities to choose the outcome. Video decoding, ball tracking, feature preparation and device transfer are excluded. The GRU and CNN used the released weights. The MLP timing used the notebook architecture with seeded initial weights because its trained checkpoints were unavailable on this laptop. The MLP accuracy comes from the original trained ensemble. Reproduce from the repository root with `python -m scripts.benchmark_shot_classifiers` in the dashboard environment with the practice assets installed.

**Detector:** ball precision 39% → **92%**, hoop precision 48% → **100%** on the 44-frame audit.

**Pose:**
- Our deep models on motion capture (random cameras) reached only AUC 0.57–0.59, against the classical baseline's 0.77.
- The upper-body MotionBERT scorer reached **0.79** there, and **0.80** on the locked real-video test.
- Distilling the large pose model into the small one raised keypoint accuracy from 0.16 to **0.61**.

**Court:** the learned models never became reliable; the best was ResNet18 transfer at 16.7% PCK@5%. Manual calibration located **39 of 44** shots.

---

## Limitations

### Live demo
- **Results are not instant.** A made/missed result appears about **3 s after release**, because the model waits to see the ball pass the rim plus 1.25 s.
  - Shots rescued by the recovery tracker take about **6 s**.
  - A slow laptop adds more.
  - The live page shows a **Result timing** panel and a per-shot **Result delay** column. See [docs/LIVE_DEMO_LIMITATIONS.md](docs/LIVE_DEMO_LIMITATIONS.md).
- **Live accuracy is lower than offline accuracy.** The live app has to find and track every shot itself.
  - Live: 66/88 per camera, ≈70% balanced.
  - Offline, with SAM 2 tracks: 75–78/88.
  - Finding and tracking the shot is the bottleneck, not the classifier.
- **The miniature hoop is harder.** Use room mode with the 1D CNN. The 24 Nov rehearsal scored 10/15 (7/8 makes, but 3 of 7 misses called made).
- **Low frame rates hurt.** At ~10 processed fps, makes are often missed unless the nearest-measured sampler is used. At ~5 fps, 13 of 44 shots were never detected.
- **"Unknown" is a real answer.** If the ball is hidden at the rim, or the clip ends too soon, the app says *unknown* rather than guess.

### Made / missed model
- **One court.** All our own court footage is from one covered outdoor court, filmed over two visits (plus room rehearsals with a miniature hoop). Other courts, lighting and camera heights are untested.
- **2D video.** A miss that passes in front of or behind the rim can look like a make in 2D. Many of the remaining false makes are near-rim misses of this kind.
- **Small tests.** The clean test has 88 shots (21 makes). JX and JY are **the same 88 shots seen twice**, not 176. One make changes made-recall by about 5 points.
- **Reused development data.** The 44-shot practice recording and the 23-shot validation set guided design choices, so their numbers are development results.
- **The deployed model was fixed before testing.** On visit 2, the 525-shot GRU actually scored higher (90.0% / 87.0%), but switching to it now would mean choosing on the test.
- **Labels.** Most outcome labels came from AI-assisted visual review of the footage. Ambiguous shots were confirmed by the team.
- **No calibrated probabilities and no Grad-CAM.** The made score is a ranking, not a calibrated probability.

### Posture feedback
- **Consistency, not correctness.** The score and cues compare a shot with the player's **own** 10 reference shots. They don't grade technique.
- **Pose can't predict makes.** AUC 0.52, chance level, so the score is never presented as a make probability.
- **Synthetic faults.** Fault detection was tested on injected faults (elbow flare, short follow-through and so on), not on real coached faults.
- **Needs setup and clean evidence.**
  - Live feedback needs a reviewed reference profile and a selected shooter.
  - Shots get no cue when the shooter is lost, overlaps another person, or the ball-to-hand evidence is unclear.
  - The one-person fallback failed its test and is off.
- **Head cues dominate.** In the recorded session, 20 of 32 cues name the head (e.g. *head higher*). We haven't tested whether that is real head movement or keypoint noise.

### Court mapping
- **Manual calibration.** Someone must click 4 visible paint corners ([how to mark them](docs/COURT_CALIBRATION.md)). Learned court detection did not generalise.
- **Unitless coordinates.** Positions are relative to the painted key: no metres and no 2-pt / 3-pt labels.
- **Not every shot is placed.** 39 of 44 recorded shots were located (10 with manual review). Live court mode placed 0 of 3 on the sample, so it is **off for the room demo**.
- **Only shots near the key are placed.** About 2.2 m either side of the key and up to about 10 m from the baseline; wings and corners are withheld rather than guessed.
- **Wrong corners give wrong dots.** On an uploaded practice clip (27 Nov, after the court fixes) 3 of 3 shots were found and 2 were placed in front of the basket once the corners were on the yellow key; corners on the white lines put them behind the board. See [docs/COURT_CALIBRATION.md](docs/COURT_CALIBRATION.md).

### Deployment
- **Cloud processing speed.** A live webcam ran at about 2 processed fps on Hugging Face CPU Basic. The fixed 20-second clip took 2 min 12 s in the [hosted practice benchmark](#hosted-practice-benchmark).
- **Optimised exports are pose-only.** ONNX, OpenVINO INT8 and TensorRT exports exist for the pose models (standalone pose app: TensorRT up to 370 FPS on GPU, OpenVINO INT8 up to 93 FPS on CPU). The dashboard itself runs the PyTorch models.
- **Assets are not in Git.** Model weights, videos and caches come from the `practice-assets-v1` release or the team's local copies.
- **Device rehearsal.** Mac + iPhone + miniature-hoop timing must be checked on the actual demo setup.

---

## Scalability and future work

- **New players need no retraining.** The form scorer learns a player from 10 reference shots; the models stay frozen.
- **Not tied to basketball.** The scorer works on any 17-keypoint pose sequence. We tested transfer to rehabilitation exercises (UI-PRMD); the result was inconclusive because of a recording confound, so we make no claim yet ([pose report §5.4](docs/pose_report.md)).
- **Any court with a visible key.** Court mapping needs only four clicked corners of the painted key, not a trained court model.
- **Independent streams.** Shooting, pose and court each write to one record per shot, so a stream can be replaced or added (for example a new shot classifier) without changing the others.
- **Cloud-ready.** The same Docker image runs locally and on Hugging Face; a GPU tier would remove the CPU speed limit measured in [Hosted practice benchmark](#hosted-practice-benchmark).

**Future work:** real form faults labelled by a coach; automatic court detection; footage from more courts and camera heights; the optimised pose exports inside the dashboard; a GPU cloud tier.

---

## Run the dashboard

From a fresh clone, run the following commands to install the frozen practice models and sample video from the [public GitHub release](https://github.com/chunjinxiang/deeplearning/releases/tag/practice-assets-v1). The installer verifies the downloaded archive and its files.

```bash
git clone https://github.com/chunjinxiang/deeplearning.git
cd deeplearning
python tools/setup_demo_assets.py
```

If you already downloaded the release ZIP (or have the team's `CourtVision-dashboard.zip`), add `--from-zip path/to/the.zip`.

**Windows (NVIDIA GPU):**

```powershell
py -3.13 -m venv .venv-integration
.\.venv-integration\Scripts\python.exe -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
.\.venv-integration\Scripts\python.exe -m pip install -r requirements/requirements-upload.txt
.\.venv-integration\Scripts\python.exe -m app.main --device cuda
```

**MacBook (Apple Silicon), from this repository:**

```bash
bash deploy/mac/start-dashboard-mac.sh
```

From an extracted dashboard bundle, the launcher sits at the top of the bundle: run `bash start-dashboard-mac.sh` there.

**Any machine, CPU only:** `python -m app.main --device auto`.

Open **http://127.0.0.1:8766**, then choose one of:
- **Shooting analysis → Recorded review**: saved results for the practice recording;
- **Upload video**: analyse your own MP4/MOV;
- **Live camera**: iPhone via Continuity Camera, or **Play practice sample** to test without a camera.

**Posture feedback live:**
1. Before **Start**, tick **Match shots and enable pose feedback**.
2. Choose a saved reference profile, or enter the player and hand to record 10 reference shots.
3. Click **Select shooter**.

The latest cue appears beside the video. In recorded review, the **Pose consultant** page shows each shot's cue and the session's recurring cues.

| Guide | Topic |
|---|---|
| [docs/USER_GUIDE.md](docs/USER_GUIDE.md) | **Using the site, step by step** (start here) |
| [app/live/README.md](app/live/README.md) | Live camera, posture feedback, room / miniature-hoop mode, court mode |
| [app/uploads/README.md](app/uploads/README.md) | Upload workflow |
| [docs/COURT_CALIBRATION.md](docs/COURT_CALIBRATION.md) | Marking the four key corners so court-map dots land in the right place (worked example) |
| [app/recorded/README.md](app/recorded/README.md) | Recorded review pages |
| [docs/mac_demo_rehearsal.md](docs/mac_demo_rehearsal.md) | Mac rehearsal checklist |
| [live-demo/README.md](live-demo/README.md) | Standalone iPhone/Mac live page |
| [app/pose/README.md](app/pose/README.md) | Standalone pose app (exports, TensorRT/OpenVINO) |

---

## Run on the cloud

The hosted dashboard is the Hugging Face Docker Space **Cretis/courtvision-practice**: [cretis-courtvision-practice.hf.space](https://cretis-courtvision-practice.hf.space/). It runs `app.space:create_space` on CPU Basic. Each browser gets its own private uploads, profiles and live session (up to four at once, cleared after an hour idle). The fixed [practice runner](https://cretis-courtvision-practice.hf.space/practice) is shared.

**Run the same image locally with Docker.** Put the release ZIP at `outputs/release-assets/courtvision-practice-v1.zip`, then, from the repository root:

```bash
docker build --platform linux/amd64 -f deploy/docker/Dockerfile -t courtvision-practice .
```

```bash
docker run --rm -p 127.0.0.1:7860:7860 courtvision-practice
```

Open http://127.0.0.1:7860. Without the ZIP, pass a GitHub read token instead: add `--secret id=GH_TOKEN,env=GH_TOKEN` to the build command. Behind an HTTPS-inspecting proxy, add `--secret id=pip_ca,src=path/to/ca.pem`.

**Publish an update to the Space:**
1. Export the build inputs into a new, empty folder outside the repository:
   ```bash
   python tools/prepare_space.py ../courtvision-space-upload
   ```
   This copies `deploy/docker/Dockerfile` and its ignore file to the folder's root (where Hugging Face expects them), plus the app code and `deploy/huggingface/README.md` as the Space card.
2. Upload the **contents** of that folder to the Space root, in the web UI or with `hf upload Cretis/courtvision-practice ../courtvision-space-upload . --repo-type space`. The Space's `GH_TOKEN` build secret downloads and verifies the models.
3. When the Space shows **Running**, compare the practice sample against the Windows CPU reference (0 made, 2 missed, 1 unknown):
   ```bash
   python tools/check_practice_demo.py --url https://cretis-courtvision-practice.hf.space
   ```
   Without `--url`, the check runs against a local Docker container on port 7860.

### Hosted practice benchmark

On 28 November 2026, the hosted Combined GRU processed the fixed 20-second clip (600 frames at 30 fps). Each time below is one end-to-end run, including model loading.

| Environment | Processing time | Made / missed / unknown |
|---|---:|---:|
| Hugging Face CPU Basic | 132.43 s | 0 / 2 / 1 |
| Windows CPU, saved reference run | 49.36 s | 0 / 2 / 1 |

All three shot windows and decisions matched the Windows reference. The attempts starting at 1.13 s and 9.27 s were classified as misses. The attempt at 19.33 s was still in flight when the recording ended. This check measures agreement between deployments on one clip. Accuracy against human labels is reported in the model evaluation above. [Tested Space revision](https://huggingface.co/spaces/Cretis/courtvision-practice/commit/5011bd6a6bb49b6a0a535e633e53eb77dd0717b2)

### Red-player pose demo (66 seconds)

1. Open the [hosted dashboard](https://cretis-courtvision-practice.hf.space/), choose **Upload video**, and upload `part_B_scoring_114-180s.mp4` from the team's `upload_demo.zip` (3840 × 2160, 30 fps, 1,980 frames). Wait for **Ready for setup**.
2. Pause at **0.50 s**, click **Use paused frame for setup**, and verify that it says **Source frame 15**. Enter the native-pixel rectangles for the basket (`1090, 360, 1530, 920`), shooting area (`0, 0, 3840, 2160`), and red-shirted shooter (`1320, 920, 1505, 1457`). Apply each marking.
3. Enable pose analysis with **Combined GRU** and **V1 upper**. Select **red - practice 02 camera A (part_A)** and confirm the player, right hand, and camera match. The reference uses ten earlier shots from the same recording. Leave court mapping and pose-only fallback off, then click **Analyse video**.

On 28 November 2026, both environments processed the same 1,980 frames with identical setup settings, reference data, and scorer weights. In one run per environment, analysis took **3 min 55 s** on the Windows RTX 4050 Laptop GPU (234.90 s) and **1 h 6 min 31 s** on Hugging Face CPU Basic (3,990.83 s), about **17× as long**. These times run from the analysis request to the completed results. The hosted upload and preview preparation took an additional **23 min 45 s** on the test connection. [Tested Space revision](https://huggingface.co/spaces/Cretis/courtvision-practice/commit/8e78694648f04ac7410a9ee8665481bd3e8ab58e)

Both runs detected nine attempts and scored the same four releases. The table shows pose consistency scores out of 100 at dashboard precision.

| Shot | Release in clip | RTX 4050 | Hugging Face CPU Basic |
|---|---:|---:|---:|
| 3 | 12.00 s | 80.3 | 80.0 |
| 4 | 25.23 s | 88.7 | 88.5 |
| 7 | 44.00 s | 41.8 | 41.5 |
| 8 | 49.30 s | 74.2 | 73.9 |

All four feedback messages matched. The largest difference between unrounded scores was **0.33 points**. This measures agreement between deployments on one clip. The scores describe similarity to the player's reference motion. For the presentation, open **Pose Consultant → Shot 3** in the saved run to show the cue “Load: shooting elbow further out than your usual shots.”

---

## Environments

Use separate virtual environments, because their pinned versions differ on purpose. All requirement files live in [`requirements/`](requirements/); run `pip` from the repository root.

| Environment | Install from | Used for |
|---|---|---|
| `.venv-integration` | `requirements/requirements-integration.txt`, plus `requirements/requirements-upload.txt` (which includes `requirements-live-dashboard.txt`) | Dashboard (recorded review, upload, live camera) and the `integration/` scripts |
| `.venv-video` | `requirements/requirements-video.txt` (includes `requirements.txt`) | Shooting notebooks and models |
| `.venv-pose` | `requirements/requirements-pose.lock.txt` (exact) or `requirements/requirements-pose.txt` (ranges) | Pose notebooks and frozen scorers |
| `.venv-export` | `requirements/requirements-export.txt` | ONNX / OpenVINO / TensorRT exports only |

**PyTorch:** install the right platform build first, then the requirements file. For the recorded NVIDIA shooting environment (CUDA 12.6):

```powershell
& .\.venv-video\Scripts\python.exe -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
& .\.venv-video\Scripts\python.exe -m pip install -r requirements/requirements-video.txt
```

- RTX 50-series GPUs need the `cu128` index or newer (the pose environment used `cu130`).
- On a CPU-only machine, use `https://download.pytorch.org/whl/cpu`.
- SAM 2 assets are separate local files; see `configs/notebook_paths.example.json`.

---

## Repository layout

The top folder holds only this README and Git settings; everything else is grouped below. A code map grouped by stream is in [docs/SYSTEM_OVERVIEW.md](docs/SYSTEM_OVERVIEW.md#code-map).

Some paths are fixed on purpose and were **not** moved in the restructure: the frozen pose scorers are pickled against `courtvision/` module paths, the release ZIP unpacks into `live-demo/assets/`, `outputs/` and `.cache/models/`, and `courtvision/core.py` is pinned by checksum in the model manifests. Moving them would mean rebuilding or retraining models.

| Folder | Contents | Main owner |
|---|---|---|
| `app/` | Dashboard (`recorded/`, `live/`, `uploads/`), standalone pose app, offline shooting workflow | all |
| `courtvision/` | Shared models and pipeline code: detection, tracking, classifiers, `pose/`, `backend/`, `court_registration_v2/`, `uploads/` | all |
| `live-demo/` | Live engine shared by the dashboard, plus the standalone iPhone/Mac page | Justin |
| `integration/` | Joins shooting, pose and court per shot for recorded review | Justin |
| `notebooks/` | `shot_0*` (shooting), `pose_0*` (pose), `integration/`, `shooting_presentation_20261126` | Justin, Jin Xiang |
| `docs/` | Documentation, figures and evidence records; start at [docs/README.md](docs/README.md) | all |
| `data/`, `configs/` | Small committed labels, splits, manifests, result records and settings | all |
| `scripts/` | Evaluation and validation scripts that reproduce the reported numbers | all |
| `tools/` | Labelling (`shotannotation.py`, `label_session.py`), asset setup, cloud export and checks | all |
| `tests/` | Python and Node test suites | all |
| `requirements/` | Python requirement files for each environment (see [Environments](#environments)) | all |
| `deploy/` | `docker/` (cloud image), `huggingface/` (Space card and prepared practice review), `mac/` (Mac launcher), `assets/` (model-download checksums and unpack notes) | all |
| `third_party/motionbert/` | MotionBERT model code (with its licence) | Jin Xiang |
| `docs/assignment/` | Original block diagram from the project proposal | — |
| `archive/` | Earlier notebooks and READMEs kept unchanged | — |

Work streams and branches:
- **Shooting:** Justin; branches `2.0`, `experiment/*`.
- **Pose:** Jin Xiang; `pose/*` branches, plan in [docs/pose_plan.md](docs/pose_plan.md), report in [docs/pose_report.md](docs/pose_report.md).
- **Court mapping and backend:** Xin Chian; `feature/court-mapping` → `feature/automatic-court-segmentation`.
- **Cloud deployment:** Thaw Zin Lin; `feature/cloud-deployment`.
- **Dashboard front end, user guide and docs:** Ng Jun Yang.
- **Integrated branch:** `feature/live-pose-court`.

---

## Notebooks

Select the matching kernel (`.venv-video` for shooting, `.venv-pose` for pose). Run the setup cell, and leave `RUN_EXPERIMENTS = False` to **view saved results without retraining**. Reproduction cells train or write caches; don't *Run All* in reproduction mode.

| Notebook | Contents |
|---|---|
| `notebooks/shot_01_data_and_eda.ipynb` | Sources, labelling, class balance, public data, visit-2 paired cameras |
| `notebooks/shot_02_modelling.ipynb` | Rule baseline → image classifiers → trajectory GRU; ablations and architecture comparison |
| `notebooks/shot_03_evaluation.ipynb` | Frozen tests, visit-2 results, live-pipeline replay, sparse-input experiments |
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

Some tests need local model assets and caches, and fail or skip without them. Tests check software behaviour, not new accuracy. See [tests/README.md](tests/README.md).

---

## Git rules and history

Commit source, notebooks, reviewed labels, manifests, small figures and docs. Keep videos, weights, exports, caches, virtual environments and `outputs/` out of Git (see `.gitignore`). Don't blanket-ignore CSV, JSON or PNG: they hold labels, protocols and evidence.

The previous, longer README (notebook cell guide and recorded-integration history) is preserved at [archive/documentation/README_before_reorganisation_2026-11-26.md](archive/documentation/README_before_reorganisation_2026-11-26.md).
