# System overview: how CourtVision works, and where the code is

From basketball video (a live camera, an uploaded clip or a recorded session), CourtVision answers three questions for every shot:

1. **Made or missed?**
2. **How consistent was the shooter's form?** A 0–100 score plus a posture cue such as *"Release: shooting elbow further out than your usual shots"*.
3. **Where was the shot taken?** A point on a half-court map.

For the numbers behind each model, see [MODEL_DEVELOPMENT.md](MODEL_DEVELOPMENT.md). For demo timing, see [LIVE_DEMO_LIMITATIONS.md](LIVE_DEMO_LIMITATIONS.md).

---

## Pipeline

![CourtVision architecture](figures/architecture/courtvision_architecture.png)

Editable source: [figures/architecture/courtvision_architecture.pptx](figures/architecture/courtvision_architecture.pptx).

```
Live camera / uploaded video
 └─ YOLO11n detector (fine-tuned on our frames): ball · hoop · player boxes
     ├─ SHOOTING  ball + hoop tracking → shot detected → ball path around the rim (32 × 6)
     │            → GRU or 1D CNN (3 seeds averaged) → MADE / MISSED / UNKNOWN
     ├─ POSE      user selects the shooter → YOLO11-pose keypoints → release moment
     │            → MotionBERT features vs the player's 10 reference shots
     │            → 0–100 consistency + posture cue (phase, joint, direction)
     └─ COURT     user clicks 4 paint corners once → homography + floor tracking
                  → shooter's feet just before release → half-court point
 → one record per shot → dashboard: Shooting analysis · Pose consultant · Court map
```

The geometric rim rule only **proposes** that a shot happened. Its made/missed verdict is discarded, and the neural network decides the outcome.

## Three ideas worth understanding

### "32 time steps" (made / missed)
A network needs a fixed-size input, but shots last different lengths of time. So each shot becomes **32 snapshots of the ball**:

- **Window:** we find where the ball comes closest to the rim after the top of its arc, and take 0.75 s before to 1.25 s after that moment (about 2 s, ~60 frames).
- **Sampling:** 32 evenly spaced steps from that window, about one every two frames.
- **Each step has 6 numbers:**
  - ball x and y **relative to the hoop**, in hoop widths, so camera distance and zoom don't matter;
  - ball velocity in x and y;
  - two flags for whether the ball was **actually seen** at that step.

The GRU reads the 32 steps in order, like words in a sentence. It only updates its memory on steps where the ball was seen, so a hidden ball is never treated as a real position. Code: `courtvision/trajectory_classifier.py`.

### MotionBERT (pose)
MotionBERT is a published transformer (Zhu et al., ICCV 2023), **pretrained on large amounts of human motion**.

- **Input:** a sequence of 2D body keypoints; ours is 17 joints × 48 frames around the release.
- **Output:** features that describe *how* the body moves.
- **How we use it:** frozen, without retraining. We take its first block, mask out the legs, and measure how far a shot's features are from the player's own 10 reference shots (PCA + Mahalanobis distance). Far from usual means a low score.
- **Posture cue:** a per-joint, per-phase deviation map names the biggest difference, e.g. *shooting elbow, further out, during release*.

Code: `courtvision/pose/motionbert.py`, `courtvision/pose/live.py` (`FormScorer`).

### Homography (court)
A homography is a 3 × 3 matrix that maps points on one flat surface to another. Here, it maps the **floor as seen by the camera** to a **flat, top-down court map**.

- **Why 4 clicks:** it has 8 unknowns, and each clicked point gives 2 equations. So the **4 corners of the painted key**, whose court positions are known, define it exactly.
- **Floor points only:** it is only valid for points on the floor. So we map the shooter's **feet** (not the hands or the ball), just **before release**, because players jump.
- **Floor tracking:** keeps the mapping valid if the camera shifts, and refuses to map rather than guess.

Code: `courtvision/court_registration_v2/core.py`, `.../video_tracking.py`, `app/live/court.py`.

---

## Data

| Source | Ours? | Used for |
|---|---|---|
| Practice visit 1: 4K phone, 2 players (`IMG_3110/3111`, `practice_session_01_camera_a`) | **Own footage** | Detector frames, shot training / validation / test, pose adaptation |
| Visit 2 (6 Nov): two iPhones synced by audio, 88 labelled shots in both views | **Own footage** | Clean test (never trained on); pose two-phone test |
| Miniature-hoop room rehearsals (demo2–demo11, 24 Nov) | **Own footage** | Room-mode development and rehearsal checks |
| 245 detector frames (Roboflow), court masks (CVAT), shot / release labels (our tools) | **Own annotation** | Detector, court experiments, outcome labels |
| Roboflow basketball set; Basketball-51; TrackID3x3 (400 shots labelled by us); SPL Open Data (583 mocap free throws); COCO | Public, curated | Detector start, image-classifier pretraining, extra trajectories, pose training, pose-model replay |

Splits are by shot, recording session or player, never random frames. Test footage was locked before any prediction. Labelling tools: `tools/shotannotation.py`, `tools/label_session.py`, `tools/label_release.py`, `tools/review_shots.py`.

---

## Code map

Code folders keep their original paths, because model manifests, pickled pose scorers and the asset release pin them by SHA-256 or module name. Requirement files, deployment files and the labelling tool were grouped into `requirements/`, `deploy/` and `tools/`. This map groups the files by job.

### Applications (what you run)

| Path | What it is |
|---|---|
| `app/main.py` | Starts the dashboard: `python -m app.main --port 8766` |
| `app/recorded/` | Dashboard server and front end (`static/`): Shooting analysis, Pose consultant, Court map |
| `app/recorded/static/form-cues.js` | Posture-cue card, body diagram and recurring-cue summary (display only) |
| `app/recorded/static/dashboard-live.js` | Live mode statistics and the **Result timing** (latency) panel |
| `app/space.py`, `app/practice/` | Cloud (Hugging Face Space) entry point: private per-browser workspaces and the shared practice runner |
| `app/live/` | Live camera adapters: session, pose preview, shooter matching, form feedback, court, regions |
| `app/uploads/`, `courtvision/uploads/` | Upload-a-video workflow: storage, jobs, offline pipeline |
| `app/pose/` | Standalone pose app (OpenCV), exports, replay and evaluation scripts |
| `app/shooting/` | Offline shooting workflow and review-video renderer |
| `live-demo/` | Live engine (`engine.py`) shared by the dashboard, plus the standalone iPhone/Mac page |

### Shooting: detection and made / missed

| Path | What it is |
|---|---|
| `courtvision/core.py` | YOLO11 detector adapter, ball and hoop trackers, geometric shot proposer |
| `courtvision/live_recovery.py` | Live shot-window lifecycle and recovery tracker (source of the 3 s / +3 s waits) |
| `courtvision/trajectory_classifier.py` | **Combined GRU** inputs (32 × 6) and frozen scorer |
| `courtvision/trajectory_cnn.py` | Frozen trajectory 1D CNN |
| `courtvision/room_inputs.py`, `room_tracking.py` | Miniature-hoop (room mode) input profile and tracking |
| `courtvision/video_classifier.py` | Earlier image classifier (ResNet18 + MLP / temporal CNN), kept for history |
| `courtvision/models.py`, `features.py`, `pipeline.py` | First trajectory MLP / CNN and feature checks (Phase 5) |

### Pose

| Path | What it is |
|---|---|
| `courtvision/pose/live.py` | `FormScorer`: score, phase scores, deviation map and the posture-cue sentence |
| `courtvision/pose/motionbert.py`, `third_party/motionbert/` | MotionBERT backbone and adapter |
| `courtvision/pose/frozen.py` | Hash-checked loading of the frozen scorers |
| `courtvision/pose/faults.py`, `project.py` | Synthetic fault injection and virtual cameras |
| `courtvision/pose/distill.py`, `generality*.py` | Pose-model distillation and replay fine-tunes |
| `courtvision/pose/*` (others) | Data loaders, baselines, deep models, evaluation and final tests (see `docs/pose_plan.md`) |

### Court

| Path | What it is |
|---|---|
| `courtvision/court_registration_v2/` | Paint-corner calibration, homography checks and the guarded floor tracker |
| `courtvision/backend/` | Court-mapping service: detection, player identity, temporal smoothing, shot events, chart |
| `courtvision/landmark_*.py`, `mask_geometry.py`, `corner_identity.py` | Learned court-model experiments (not deployed) |

### Integration, research and tooling

| Path | What it is |
|---|---|
| `integration/` | Joins shooting, pose and court results per shot for recorded review |
| `notebooks/` | Research notebooks: `shot_0*`, `pose_0*`, `integration/`, `shooting_presentation_20261126` |
| `scripts/`, `scripts/experiments/` | Preparation, validation and one-off experiment scripts |
| `tools/` | Labelling tools (incl. `shotannotation.py`), asset setup, cloud export and checks, demo-machine checks, exports |
| `requirements/` | Requirement files for each virtual environment |
| `deploy/` | `docker/` cloud image, `huggingface/` Space card and prepared review, `mac/` launcher, `assets/` download checksums |
| `tests/` | Python `unittest` and Node `node --test` suites |
| `configs/` | Pipeline settings and frozen experiment manifests |
| `data/` | Small committed labels, manifests, splits and result records; raw media stays local |
| `docs/` | Documentation; start at [docs/README.md](README.md) |
| `docs/assignment/` | Assignment brief and block diagram |
| `archive/` | Earlier notebooks and READMEs, kept for history |
