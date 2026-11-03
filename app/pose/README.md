# Live pose pipeline

A webcam (or a recorded video played at real speed) is turned into shot-by-shot form feedback, with no ball needed. It uses the final pose models from `docs/pose_plan.md`:
- **B2** (PCA + Mahalanobis) for the 0-100 consistency score;
- **B5-kNN** (dense per-token kNN) for the deviation map, which says which joint and phase differed.

Both compare the shot with the player's own enrolled reference shots.

- `engine.py`: the UI-free engine. A dashboard can wrap it.
- `live_demo.py`: the OpenCV window described below.

## Run

From the project root, in the pose environment (`requirements-pose.txt`):

```
python -m app.pose.live_demo --source 0                          # laptop webcam
python -m app.pose.live_demo --source videos/some_clip.mp4       # a recording, played at its real frame rate
python -m app.pose.live_demo --source rtsp://...                 # a stream URL
python -m app.pose.live_demo --source 0 --model accurate         # yolo11m-pose instead of yolo11n-pose
```

| Option | Meaning |
|---|---|
| `--model lite` (default) | yolo11n-pose at 640 px input: fastest, fine for a laptop |
| `--model accurate` | yolo11m-pose at 1280 px input: better keypoints, wants a GPU |
| `--imgsz N` | overrides the detector input size |
| `--profiles-dir DIR` | where profiles are saved (default `outputs/pose/profiles/`, git-ignored) |

Video files are played at their real speed. If processing is slower than the video, frames are dropped rather than slowing the clip down, as a live camera would.

On first use, the pose weights are downloaded to `.cache/models/` and checked against their recorded sha256. The first run also fits the final B2 model on the SPL data, takes a few seconds, and caches it in `outputs/pose/models/b2_final.pkl`.

## Mouse and keys

| Input | Action |
|---|---|
| Left click on a person | Follow that player. The box containing the click is used (the smallest one if several), otherwise the nearest person. Only that player is scored. |
| Right click, or `C` | Back to the automatic choice: the largest, most central person. |
| `E` | Enrol a new player. Type the name and shooting hand (right/left) in the terminal; the next 5 shots become that player's reference shots, then the profile is saved and used. |
| `P` | Switch profile: `auto` (each shot is identified among the saved profiles; only offered with 2 or more profiles), then each saved profile in turn. |
| `Q` / Esc | Quit. |

**If the followed player disappears:**
- if someone appears within 1.5 box heights of the last position within 1 s, that person is taken to be the same player;
- otherwise the screen says **"Player lost - click to re-select"** and nothing is scored until you click again or press `C`.

## What the screen shows

- **Skeletons:**
  - the followed (clicked) player is orange with a box;
  - the automatically chosen player is green;
  - everyone else is faint grey.
- **Status panel (top left):**
  - **FPS**: frames processed per second;
  - **model**: the pose model in use;
  - **player**:
    - the active profile;
    - or `auto: <name>` / `auto: unknown player` after identification;
    - or `enrolling <name> (2/5)`;
  - **phase**:
    - `ready`: wrist below the shoulder;
    - `set`: wrist above the shoulder;
    - `release / follow-through`: up to 0.3 s after a detected release;
    - `scored`: a score card was just shown;
  - **following**: `auto`, `selected` or `lost`.
- **Score card (bottom right, after each scored shot):**
  - **score 0-100**: where the shot's B2 distance to your references falls among your references' own distances. Each reference is compared with the other four:
    - 100 means as close as your most consistent reference;
    - 0 means further than any of them.
  - **phase bars** for load (−1.0 to −0.45 s before release), set (−0.45 to −0.1 s), release (−0.1 to +0.05 s) and follow-through (+0.05 to +0.3 s). Each uses the same percentile idea on the B5-kNN deviation map.
  - **one sentence** naming the joint and phase that differed most from your usual shots, and how. For example: "Release: shooting elbow further out than your usual shots". Small differences read "close to your usual shots".
  - The **red circle** marks that joint on your skeleton for 2 s.

## How a shot is detected and scored

1. **Detect and track.** YOLO11-pose finds people in every frame. Greedy box-IoU tracking keeps the last 3 s of keypoints for each person.
2. **Detect the release**, on the followed or automatic player only. It uses the same ball-free rule as the offline pipeline (`courtvision/pose/shot_detect.py`, `release.py`):
   - the wrist rose from below the shoulder within 1.5 s and peaked at least 0.12 box heights above it;
   - the release is the first frame with the wrist above the shoulder and the elbow within 15° of its extension;
   - **live addition:** the elbow must be at least 140° at release, so a raised but bent arm does not count.
3. **Confirm.** The release is reported 0.15 s after the window's end (release + 0.3 s). Releases within 1.5 s of each other are one shot.
4. **Cut the window and score it.** The window runs from 1.0 s before to 0.3 s after the release. It is resampled and normalised exactly as in training (`courtvision/pose/live.py: shot_window`) and mirrored for left-handed players. It is then scored against the profile.
5. **Identify the player** (auto mode). The shot goes to the profile with the smallest relative B2 distance: the distance divided by that profile's typical distance between its own references.
   - Above **1.96** the shot is "unknown player".
   - That threshold is the equal-error-rate point on the SPL players (`data/pose/identity_threshold.json`): about 18% of a known player's shots are rejected, and 18% of an unknown player's shots are accepted. The nearest profile is correct 84% of the time.

**Latency.** Feedback cannot come earlier than 0.3 s after the release, because the window ends there. On top of that come the 0.15 s confirmation and the scoring time.

## Engine API (for a dashboard)

```python
from app.pose import engine
eng = engine.Engine(detector=engine.PoseDetector("lite"))
for frame, t in engine.FrameSource("0"):
    result = eng.process(frame, t)          # result.overlay (what to draw), result.events (what happened)
eng.select_player(x, y); eng.clear_selection(); eng.start_enrolment("Ann", "right"); eng.cycle_profile()
```

**Event types:**
- `release`;
- `shot_scored`: with score, phases, sentence, top joint, `stream_delay_s`, `latency_s` and `compute_ms`;
- `shot_unscored`: no profile yet;
- `shot_skipped`: too many missing frames;
- `enrolment_started`, `enrolment_progress`, `profile_saved`;
- `unknown_player`;
- `player_reacquired`, `player_lost`.

## Replay test on own footage

`python -m app.pose.replay` plays a practice clip through the engine at its real frame rate (frames are dropped when processing is slower) and writes the results to `data/pose/live_replay.json`.

**Setup:**
- **Clip:** `practice_session_02_camera_a_first_180s_cfr30.mp4`. It is 4K at 30 fps and has 21 labelled shots, all by the red player. It comes from the own adaptation set, not the reserved own test set.
- **Enrolment:** the first 5 detected shots enrol the player; later shots are scored.
- **Matching:** a detected release matches a labelled shot if it falls inside the labelled window ±15 frames, the same rule as the offline detector validation. On this clip the offline detector scored recall 0.905 and precision 0.95.
- **Hardware:** RTX 5070 Ti.

| Model | Player choice | Recall | False events | Processed FPS (dropped of 5400) | Engine ms/frame | Feedback after release (mean / max) | Scoring compute |
|---|---|---|---|---|---|---|---|
| lite (yolo11n, 640) | click on first frame | 0.05 (1/21) | 0 | 30.0 (4) | 13.8 | - | - |
| lite (yolo11n, 640) | automatic | 0.52 (11/21) | 0 | 29.9 (18) | 13.8 | 0.48 / 0.53 s | 6 ms |
| accurate (yolo11m, 1280) | click on first frame | 0.05 (1/21) | 0 | 29.2 (142) | 21.5 | - | - |
| accurate (yolo11m, 1280) | automatic | **0.86 (18/21)** | 1 | 28.9 (200) | 21.9 | **0.47 / 0.50 s** | 6 ms |

**Reading the results:**
- **The selection is lost after the first shot.** In this clip the shooter walks out of the frame towards the camera to fetch the ball after every shot, for several seconds, so the clicked player is lost within 1 s. Selected mode therefore only covers the first shot. Automatic mode keeps working because only one person is in view.
- **The one false event** (accurate, at 32.4 s) is a real overhead ball release from far out: probably an unlabelled long shot or throw. Because it came among the first 5 events, it became one of the enrolment references.
- **Lite misses about half the shots.** At 640 px input the distant player is small in a 4K frame, and too many releases fail the rule.
- **Feedback** arrives about 0.47 s after the release: 0.3 s for the window, plus 0.15 s confirmation, plus processing.

## Known limitations

- **The score is coarse.** It is a percentile among only 5 reference shots, so it moves in large steps, and its level differs between players.
  - On SPL, clean shots of three players averaged 22, 90 and 61/100.
  - The lowest player (P0001) has shots from two different days.
  - Shots with a strong fault (elbow flare 20°) score close to 0 for everyone.
- **Leaving the frame loses the player.** A player who leaves the frame for more than 1 s (for example to fetch the ball) is lost in selected mode and must be clicked again. Automatic mode keeps working when one person is in view.
- **The webcam path is untested here.** It uses the same `FrameSource` code as video files but was not tested in this environment, which has no camera.
