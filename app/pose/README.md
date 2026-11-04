# Live pose pipeline

A webcam (or a recorded video played at real speed) is turned into shot-by-shot form feedback, with no ball needed. It uses the final pose models from `docs/pose_plan.md`:
- **B2** (PCA + Mahalanobis) for the 0-100 consistency score;
- **B5-kNN** (dense per-token kNN) for the deviation map, which says which joint and phase differed.

Both compare the shot with the player's own enrolled reference shots.

- `engine.py`: the UI-free engine. A dashboard can wrap it.
- `live_demo.py`: the OpenCV window described below.
- `replay.py`: the replay test on own footage.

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
| `--model lite` (default) | yolo11n-pose: 960 px input for video files, 640 px for a webcam or stream |
| `--model accurate` | yolo11m-pose at 1280 px input: better keypoints, wants a GPU |
| `--imgsz N` | overrides the detector input size |
| `--enrol-shots N` | shots in a new profile (default 10) |
| `--profiles-dir DIR` | where profiles are saved (default `outputs/pose/profiles/`, git-ignored) |

Video files are played at their real speed. If processing is slower than the video, frames are dropped rather than slowing the clip down, as a live camera would.

On first use, the pose weights are downloaded to `.cache/models/` and checked against their recorded sha256. The first run also fits the final B2 model on the SPL data, takes a few seconds, and caches it in `outputs/pose/models/b2_final.pkl`.

## Mouse and keys

| Input | Action |
|---|---|
| Left click on a person | Follow that player. The box containing the click is used (the smallest one if several), otherwise the nearest person. Only that player is scored. |
| Right click, or `C` | Back to the automatic choice: the largest, most central person. |
| `E` | Start enrolment. Type the name and shooting hand (right/left) in the terminal. |
| `Y` / `N` | Answer the enrolment review shown on screen (bottom left). |
| `A` | Accept the "Looks like <name>" suggestion: that profile becomes active. |
| `P` | Next saved profile. |
| `Q` / Esc | Quit. |

**If the followed player disappears**, the screen says "Looking for the player..." and nothing is scored meanwhile. For up to **10 s**, the engine compares each newly appearing person with the player's torso colour (a hue-saturation histogram of the shoulder-to-hip box). A person is taken to be the player when all of these hold on 3 frames in a row:
- the colour distance is at most 0.6;
- no other person overlaps them;
- their size is 0.33-3 times the player's;
- they are within (1.5 + 1 per second lost) body heights of the last position.

After 10 s the screen says **"player lost - click to reselect"**. Every re-acquisition is logged.

The colour is learned only from clear, confident, matching frames. If the followed track's colour stops matching for 15 clear frames, the track has probably swapped to someone else: the engine logs it and searches again. This cannot separate two people in similar colours. The threshold was tested on a red and a navy shirt only.

## Enrolment

1. Press `E`, then type the name and the shooting hand in the terminal. The video keeps running.
2. Take shots. Each detected shot appears bottom left as three small poses (load, release, follow-through) with **"use it as a reference? Y / N"**. Shots wait in a queue if you are slower than the player.
3. After 10 accepted shots, each shot's B2 distance to the other shots is computed. A shot is **flagged** when its distance is above the median + 3 × 1.4826 × MAD (more than 3 robust SDs above the others). Each flagged shot is shown with **"looks unusual: keep it? Y / N"**.
4. If fewer than 5 shots remain, enrolment goes on collecting more. Otherwise the profile is saved and becomes active.

A profile is `outputs/pose/profiles/<name>.npz` (the reference shots) plus `<name>.json`. The JSON records every candidate's decision (accepted, rejected, not needed, unusable), its distance, whether it was flagged, the keep or drop answer, and the rule.

## What the screen shows

- **Skeletons:**
  - the followed (clicked) player is orange with a box;
  - the automatically chosen player is green;
  - everyone else is faint grey.
- **Status panel (top left):**
  - **FPS**: frames processed per second;
  - **model**: the pose model in use;
  - **player**: the active profile, or `enrolling <name> (3/10)`;
  - **phase**:
    - `ready`: wrist below the shoulder;
    - `set`: wrist above the shoulder;
    - `release / follow-through`: up to 0.3 s after a detected release;
    - `scored`: a score card was just shown;
  - **following**: `auto`, `selected`, `searching` or `lost`.
- **Suggestion (under the panel):** see identity below.
- **Score card (bottom right, after each scored shot):**
  - **consistency 0-100**;
  - **phase bars** for load (−1.0 to −0.45 s before release), set (−0.45 to −0.1 s), release (−0.1 to +0.05 s) and follow-through (+0.05 to +0.3 s);
  - **one sentence** naming the joint and phase that differed most from your usual shots, and how. For example: "Release: shooting elbow further out than your usual shots". Small differences read "close to your usual shots".
  - The **red circle** marks that joint on your skeleton for 2 s.

## What the score means

The score says **how close this shot is to your own reference shots**. It measures repeatability of your motion.

**It is not a make/miss probability and does not predict made shots.** A high score means "like your usual shots", not "good form" and not "this will go in".

**How it is computed.** The B2 distance to your references is divided by your references' typical distance to each other (their median leave-one-out distance), giving a relative distance r. Then:

score = 100 / (1 + exp(3.55 × (log r − 0.36)))

The mapping is stored in `data/pose/score_calibration.json`, with the method, values, source and date. It was fitted on SPL under leave-one-player-out, on unseen players against their own 10 references, so that a typical clean shot scores **80** and a typical medium synthetic fault scores **40**. Phase bars use the same form, per phase. If the file is missing, the app falls back to a percentile among your references.

**Results on SPL** (fixed camera; each player's score from a mapping fitted on the other four):

| Shots | Median | Middle 50% |
|---|---|---|
| Clean | 80 | 72-86 |
| Medium faults | 46 | 24-64 |
| Largest faults | 19 | 9-44 |

Every player's clean median is 79-81. 70% of clean shots land in 70-90, and 77% at 70 or above; 70% of medium faults are below 60. By fault, the median score at the largest size is: short follow-through 12, timing shift 12, knee bend 22, elbow flare 41, guide-hand push 42. So arm faults lower the score less.

**Expect lower numbers on real footage.** On the replay clip the median score of real shots was 30, not 80 (see below). The score was fitted on clean motion capture, and real footage adds keypoint noise and differences in where the shot was taken from and how far away. Treat changes in your own score as more meaningful than its absolute level, and enrol from the spot you will shoot from.

## Identity is only a suggestion

After each shot, the engine finds the nearest saved profile by relative distance. It **never switches profile by itself**, and the shot is scored against the active profile only. With no active profile, shots are not scored.
- **"Looks like <name> (97%) - press A to accept"** appears when the nearest profile is not the active one. Press `A` to switch.
- **"Unknown player - enrol?"** appears when every profile is further than the threshold in `data/pose/identity_threshold.json` (1.90 for 10 references).

**The percentage** is the share of unenrolled SPL players' shots that lie further from the profile than this shot.

**On SPL** (fixed camera), with 10 references: nearest profile correct 100%, 3.4% of known shots rejected, 3.4% of unknown shots accepted. With 5 references: 84%, 17.6%, 17.6%. These are motion-capture numbers from a fixed camera, so expect worse on real footage.

## How a shot is detected and scored

1. **Detect and track.** YOLO11-pose finds people in every frame. Greedy box-IoU tracking keeps the last 3 s of keypoints for each person.
2. **Detect the release**, on the followed or automatic player only. It uses the same ball-free rule as the offline pipeline (`courtvision/pose/shot_detect.py`, `release.py`):
   - the wrist rose from below the shoulder within 1.5 s and peaked at least 0.12 box heights above it;
   - the release is the first frame with the wrist above the shoulder and the elbow within 15° of its extension;
   - **live addition:** the elbow must be at least 140° at release, so a raised but bent arm does not count.
3. **Confirm.** The release is reported 0.15 s after the window's end (release + 0.3 s). Releases within 1.5 s of each other are one shot.
4. **Cut the window and score it.** The window runs from 1.0 s before to 0.3 s after the release. It is resampled and normalised exactly as in training (`courtvision/pose/live.py: shot_window`) and mirrored for left-handed players. It is then scored against the active profile.

**Latency.** Feedback cannot come earlier than 0.3 s after the release, because the window ends there. On top of that come the 0.15 s confirmation and the scoring time (about 6 ms).

## Engine API (for a dashboard)

```python
from app.pose import engine
source = engine.FrameSource("0")
eng = engine.Engine(detector=engine.PoseDetector("lite", live=not source.is_file))
for frame, t in source:
    result = eng.process(frame, t)          # result.overlay (what to draw), result.events (what happened)
eng.select_player(x, y); eng.clear_selection()
eng.start_enrolment("Ann", "right"); eng.review(); eng.answer_review(True)
eng.accept_suggestion(); eng.cycle_profile()
```

**Event types:**
- `release`;
- `shot_scored`: with score, `score_method`, phases, sentence, top joint, `stream_delay_s`, `latency_s` and `compute_ms`;
- `shot_unscored`: no active profile;
- `shot_skipped`: too many missing frames, or enrolment review in progress;
- `identity_suggestion`: kind `match` or `unknown`;
- `enrolment_started`, `enrolment_candidate`, `enrolment_progress`, `enrolment_outliers`, `enrolment_outlier_decision`, `profile_saved`;
- `profile_accepted`, from `accept_suggestion()`;
- `player_reacquired`, `player_swap_detected`, `player_lost`.

## Replay test on own footage

`python -m app.pose.replay` plays clips through the engine at their real frame rate and writes `data/pose/live_replay_11b.json`.

**Setup:**
- **Main clip:** `practice_session_02_camera_a_first_180s_cfr30.mp4`, the same as task 11. It is 4K at 30 fps with 21 labelled shots, all by the red player. It comes from the own adaptation set, not the reserved own test set.
- **Enrolment:** 10 shots in task 11b (task 11: 5). A scripted reviewer accepts labelled shots of the player, rejects anything else and drops flagged outliers. So fewer shots are left to score.
- **Matching:** a detected release matches a labelled shot if it falls inside the labelled window ±15 frames.
- **Hardware:** RTX 5070 Ti.

| Model | Player choice | Recall | False events | FPS (dropped of 5400) | Engine ms/frame | Re-acquired / lost | Feedback after release (mean / max) | Scores |
|---|---|---|---|---|---|---|---|---|
| **Task 11:** accurate 1280 | automatic | 18/21 | 1 | 28.9 (200) | 21.9 | - | 0.47 / 0.50 s | 10 of 13 scored 0 |
| **Task 11:** accurate 1280 | click | 1/21 | 0 | 29.2 (142) | 21.5 | 0 / 1 | - | none |
| **Task 11:** lite 640 | automatic | 11/21 | 0 | 29.9 (18) | 13.8 | - | 0.48 / 0.53 s | 5 shots, 23-100 |
| **Task 11:** lite 640 | click | 1/21 | 0 | 30.0 (4) | 13.8 | 0 / 1 | - | none |
| **Task 11b:** accurate 1280 | automatic | **19/21** | 1 | 26.3 (660) | 19.9 | - | 0.47 / 0.50 s | median 30 (5-92), 8 shots |
| **Task 11b:** accurate 1280 | click | **18/21** | 1 | 26.4 (646) | 20.0 | 4 / 0 | 0.47 / 0.47 s | median 28 (5-92), 7 shots |
| **Task 11b:** lite 640 | automatic | 11/21 | 0 | 30.0 (2) | 12.7 | - | - | none left after enrolment |
| **Task 11b:** lite 640 | click | 2/21 | 0 | 30.0 (1) | 12.6 | 2 / 1 | - | enrolment incomplete |
| **Task 11b:** lite 960 | automatic | **13/21** | 0 | 30.0 (4) | 13.6 | - | 0.47 / 0.47 s | 85, 30 |
| **Task 11b:** lite 960 | click | 5/21 | 0 | 30.0 (5) | 13.8 | 3 / 1 | - | enrolment incomplete |

**Two-player check** (added because the main clip has one player, so it cannot show a wrong re-attachment): accurate, click on red, `practice_session_01_camera_a_training_360_540_cfr30.mp4`, with 11 red and 8 navy shots. Recall of red's shots 8/11, 2 false events, 0 events on navy, 5 re-acquisitions, lost once (151 s), 28.2 FPS, profile not completed.

**Reading the results:**
- **The clicked player now survives leaving the frame** with Accurate: 18/21 vs 1/21.
- **The first version re-attached to the wrong player.** In the two-player clip the colour average drifted while the players overlapped, and the engine moved from red to navy at 153 s. That is why colour is now learned only from clear, matching frames. After the fix, the wrong event is gone, at the price of a "lost" message at 151 s.
- **Lite with a click is still weak** (2/21, 5/21). Lite misses the distant player for longer, the 10 s search runs out (at 44.6 s and 82.8 s), and scoring then stops until the next click. For Lite, use automatic mode unless other people are in view.
- **Lite 960 costs no speed** on this GPU, and finds 13 shots instead of 11.
- **Accurate's FPS fell from about 29 to about 26, but not because of the engine:** engine time per frame improved. Decoding this 4K clip takes about 16 ms per frame, so Accurate sits right at the 33 ms budget and FPS moves with the machine's load (26.0-28.2 across runs). Recall was not hurt. A webcam needs far less decoding.
- **Latency** is unchanged at about 0.47 s after release.
- **The stray throw at 32.4 s** is still detected, but enrolment review now keeps it out of the references.
- **Calibrated scores are much lower than on SPL:** median about 30 rather than 80. The score does spread out instead of sitting at 0. The shots in this clip come from very different spots: the player's height in the frame varies threefold (406-1233 px). B2 works on the 2D view, so that probably accounts for much of the low score, though this has not been tested. Check it with shots from one spot.

Re-acquisitions for review: `data/pose/live_replay_reacquisitions.csv` has an empty `correct (owner)` column; the before/after crops are in `outputs/pose/replay/` (git-ignored; crops start at the shoulders).

**B2 with 10 camera views per trial** was also tried: fixed 0.830 → 0.832, random 0.765 → 0.773. The gain is below the agreed +0.01, so the current B2 stays (`B2-PCA-Mahalanobis-views10` in `data/pose/results_summary.csv`).

## Known limitations

- **Absolute scores are not comparable with SPL** on real footage (see above).
- **Torso colour needs different shirts.** Two players in similar colours cannot be told apart, and re-acquisition was tested on red and navy only.
- **A player away for more than 10 s must be clicked again.** Automatic mode keeps working when one person is in view.
- **Phase bars are noisier than the headline score,** and on SPL random cameras they read high (94-100 for clean shots). Use a fixed camera.
- **The webcam path and the live keys are untested here.** The webcam uses the same `FrameSource` code as video files, and the drawing was checked on saved frames, but this environment has no camera or keyboard session.
