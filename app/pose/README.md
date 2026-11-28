# Live pose pipeline

Task numbers refer to sections of [the pose plan and pre-registration log](../../docs/pose_plan.md).

A webcam (or a recorded video played at real speed) is turned into shot-by-shot form feedback, with no ball needed. It uses the final pose models from `docs/pose_plan.md`:
- **B2** (PCA + Mahalanobis) for the 0-100 consistency score;
- **B5-kNN** (dense per-token kNN) for the deviation map, which says which joint and phase differed.

Both compare the shot with the player's own enrolled reference shots.

- `engine.py`: the UI-free engine. A dashboard can wrap it.
- `live_demo.py`: the OpenCV window described below.
- `replay.py`: the replay test on own footage.
- `score_eval.py`: the score on later own-footage shots, with 2D synthetic faults.

## Run

From the project root, in the pose environment (`requirements/requirements-pose.txt`):

```
python -m app.pose.live_demo --source 0                          # laptop webcam, with lite-general
python -m app.pose.live_demo --source videos/some_clip.mp4       # a recording at its real frame rate, with lite-court
python -m app.pose.live_demo --source rtsp://...                 # a stream URL, with lite-general
python -m app.pose.live_demo --source 0 --model accurate         # stock yolo11m-pose
python -m app.pose.live_demo --source videos/some_clip.mp4 --model lite-general   # stock Lite on a video file
python -m app.pose.live_demo --source videos/some_clip.mp4 --model max --backend tensorrt   # yolo11x-pose, pose display only
python -m app.pose.live_demo --source videos/some_clip.mp4 --model m3    # M3 draws the skeleton; stock Accurate's joints are scored
```

| Option | Meaning |
|---|---|
| `--model lite-court` (default for video files) | yolo11n-pose fine-tuned on our court (task 12), 960 px for video files, 640 px for a webcam or stream |
| `--model lite-general` (default for a webcam or stream) | stock yolo11n-pose at the same input sizes |
| `--model accurate` | stock yolo11m-pose at 1280 px: better keypoints, wants a GPU |
| `--model max` | stock yolo11x-pose at 1920 px, for video files only and pose display only (no score): see its model card below. Use with `--backend tensorrt` |
| `--model m3` | for video files only: M3 (task 12c) draws the skeleton, while stock Accurate at 1280 px still finds the joints that are tracked and scored, so the scores are those of `--model accurate`. See its model card below |

**Why the source picks the Lite model.** The court Lite of task 12 finds players on our court that stock misses, but it scores about 0 on COCO (keypoint AP 0.004 against stock's 0.345) and often finds nobody on an unfamiliar scene. A video file is usually our court, and a webcam usually isn't. `lite` and `lite-stock` still work as the earlier names of `lite-court` and `lite-general`.

Task 12b trained a Lite and an Accurate with COCO replay (L2 and M2). Both find people far better on unfamiliar scenes, but neither passed its rule: L2 lost the clicked player in the replay test, and both fell more than 0.03 below stock on COCO keypoints. They stay ablations in `pose_02` section 7.1 and aren't app options. See "Task 12b result, M2" and "Task 12b result, L2" in `docs/pose_plan.md`.

| Option | Meaning |
|---|---|
| `--scorer v1-upper` (default) | MotionBERT block 1 with the legs masked, upper-body tokens: it passed the final online test (`pose_03`) with the highest fault AUC; wants a GPU |
| `--scorer deep` | V1 upper + A, MotionBERT with the legs masked fused with A: the "Deep" option it earned in the session test; wants a GPU |
| `--scorer upper` | the upper-body score of task 10g (A): the classical scorer, and the default before the final tests |
| `--show-legs` | shows the legs bar with the upper-body score; off by default |
| `--scorer b2` | the earlier whole-body B2 score |
| `--imgsz N` | overrides the detector input size |
| `--device auto` (default) | CUDA, then Apple MPS, then CPU; or `cuda`, `mps`, `cpu` |
| `--backend torch` (default) | the pose model on PyTorch; `tensorrt` (NVIDIA, FP16, built per machine), `openvino` or `onnx` (CPU) run its export, and with the last two `--scorer deep` also runs its MotionBERT through ONNX Runtime (v1-upper stays on PyTorch). See `tools/setup_demo_machine.md` |
| `--int8` | with `--backend openvino` and a Lite model: its INT8 version |
| `--enrol-shots N` | shots in a new profile (default 10) |
| `--score-norm spread` (default) | score relative to the profile's enrolment median + spread |
| `--score-norm median` | the earlier score, relative to the enrolment median only, for comparison |
| `--profiles-dir DIR` | where profiles are saved (default `outputs/pose/profiles/`, git-ignored) |

Video files are played at their real speed. If processing is slower than the video, frames are dropped rather than slowing the clip down, as a live camera would.

On first use, the stock pose weights are downloaded to `.cache/models/` and checked against their recorded sha256.

**The fine-tuned Lite weights are not in git or downloaded.** Copy `distill-own-trackid-960.pt` into `.cache/models/` by hand; it is checked against its sha256. Without the file, `--model lite` warns and uses stock yolo11n-pose, which finds far fewer distant players.

The first run also fits the final B2 model on the SPL data, takes a few seconds, and caches it in `outputs/pose/models/b2_final.pkl`.

### Model card: `--model max` (post-freeze task A, `data/pose/max_model.json`)

| | |
|---|---|
| Model | stock yolo11x-pose (COCO), task 12's teacher; sha256 `013c43543b0751b8918486ba96e01ee44a59040683a07f96cc22bcc2cb7785f8`, 118.5 MB |
| Input | 1920 px, one pass, no flip (task 12 used a flip as well, only to make training labels) |
| Use | **Video files only, pose display only.** Refused for a webcam or stream, never the default. It draws the skeleton, but gives no score and can't enrol a player |
| Runs on | TensorRT FP16 (`--backend tensorrt`, engine 120.6 MB, built per machine by `tools/build_tensorrt.py`); otherwise PyTorch. No ONNX or OpenVINO version: too slow for a CPU |
| Speed, 1080p, project PC (RTX 5070 Ti) | TensorRT 30 FPS (33 ms per frame); PyTorch 12-13 FPS (80 ms). Accurate: 108-116 and 58 FPS |
| TensorRT against PyTorch | 0.0016 box heights mean keypoint difference on 200 old own frames, all 293 people matched |
| Keypoints (task 12, TrackID3x3 test, PCK at 0.1) | Indoor 0.642, Outdoor 0.933, Drone 0.969; Accurate 0.586, 0.792, 0.608 |

**Why no score.** The rule, fixed before the result: max may feed the scorers only if the scores from its poses rank the same shots as the scores from Accurate's, with a pooled Spearman of at least 0.9 for both V1 upper and V1 upper + A. It was tested on 66 later shots of the old own adaptation footage (3 groups, 2 players, 10 enrolment shots each), never the test footage. It failed:

| Scorer | Spearman, pooled | Max minus Accurate, mean | Mean absolute difference | Per group: 01 navy, 01 red, 02 red |
|---|---|---|---|---|
| V1 upper | 0.86 | -7.0 points | 8.1 | 0.48, 0.90, 0.95 |
| V1 upper + A | 0.79 | -7.8 points | 8.5 | 0.50, 0.63, 0.93 |

So the frozen scores, mapped and tested with Accurate's poses, aren't interchangeable with scores from max's poses. This says the two differ, not which is right.

**Limits.** Max took no part in the final tests. The agreement check has 3 groups from 2 players. Speed was measured only on this PC: on a laptop GPU it will be slower, and a video file then drops frames to keep real time.

### Model card: `--model m3` (post-M3 task, `data/pose/m3_display.json`)

| | |
|---|---|
| Model | M3: yolo11m-pose fine-tuned with 60% COCO replay (task 12c, `docs/pose_plan.md`); `.cache/models/generality-m3-960.pt`, sha256 `0e2023b92c579165dae99732629719eeb3f6797492dca9c74ded7fc6420c0155`, not committed |
| Input | 1280 px, the same as Accurate |
| Use | **Video files only, display only.** Refused for a webcam or stream, never the default. Two pose models run on every frame: stock Accurate's joints are tracked, enrolled and scored exactly as with `--model accurate`, and M3 only draws the skeleton. A tracked person is drawn with the M3 person whose box overlaps theirs (IoU at least 0.5), otherwise with Accurate's joints; the overlay says which (`pose_source`) |
| Keypoints (TrackID3x3 test, PCK at 0.1, 1280 px) | Outdoor 0.940, Indoor 0.910, Drone 0.935; stock Accurate 0.792, 0.586, 0.608. COCO val AP 0.381; stock 0.384 |

**Why it doesn't score:**
- In task 12c its scores didn't agree with stock Accurate's: pooled Spearman 0.79 for V1 upper and 0.76 for V1 upper + A, against the 0.9 needed.
- The post-M3 chain test found no evidence that its poses help V1 upper find arm faults.

**The scores don't change** (`python -m app.pose.m3_display check`).
- **Setup:** group 02 red's profile (9 enrolment shots after B2's outlier flags), the frozen V1 upper and its mapping.
- **Shots:** the first 5 later shots where the engine finds a release, fed from their saved Accurate detections. Each ran once alone, and once with M3's saved detections of the same shot drawn.
- **Result:** every shot_scored field is the same bytes, apart from the wall-clock fields `latency_s` and `compute_ms`, and so is the deviation map. Scores were 91.8, 30.8, 33.5, 87.9 and 93.8.
- **The display really differed:** M3 drew the shooter on 118-148 frames per shot, on average 3-5 px from the tracked joints.
- A unit test (`tests/test_pose_live.py`, `M3DisplayOnlyTests`) checks the same on a synthetic stream.

**Speed, measured, not integrated** (`python -m app.pose.m3_display fps`).
- **Setup:** the live dashboard's settings: yolo11m-pose, conf 0.25, PyTorch on CUDA, 1280x720 frames of old own footage, 300 timed frames of `Engine.process`, RTX 5070 Ti.
- **Results:**

| Input size | Stock Accurate alone | Stock Accurate + M3 display |
|---|---|---|
| 1280 px (dashboard with form feedback) | 58.9 FPS (17.0 ms per frame) | 29.9 FPS (33.4 ms) |
| 640 px (dashboard preview) | 94.8 FPS (10.6 ms) | 47.2 FPS (21.2 ms) |

- M3 doubles the pose time. At 1280 px it is just at 30 FPS on this PC; a laptop GPU will be slower.

**Side-by-side clip** (`python -m app.pose.m3_display clip`): 10 s of old own adaptation footage, stock Accurate on the left and M3 on the right, heads blurred, x264 CRF 20, and one still frame. Saved outside the repository (`COURTVISION_DATA/m3_display`), not committed.

## Demo helper: convert a video to 1080p

Decoding 4K takes about 16 ms per frame on this machine, so Accurate sits right at the 33 ms budget. For the demo, convert the video to 1080p first:

```
ffmpeg -i videos/demo.mov -vf scale=-2:1080 -r 30 -c:v libx264 -crf 20 -preset fast -an videos/demo_1080p.mp4
```

This keeps the aspect ratio, fixes the frame rate at 30 fps and drops the audio. ffmpeg is not on the path of the machine used here, so task 12 made its 1080p copy of the replay clip with the `imageio-ffmpeg` binary, using the same scale, codec and quality settings. The clip was already 30 fps, so `-r 30` itself has not been run. Accurate at 1080p ran at 30.0 FPS with 2 dropped frames, against 26.4 FPS with 646 dropped on the 4K clip.

**Lite now works with a click.** The fine-tuned model has the same recall in click and automatic mode at 1080p: 13/21, at both 960 and 640 px input. Accurate still catches more (18/21), so use it when a GPU is available. See "Task 12" under the replay test.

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

A profile is `outputs/pose/profiles/<name>.npz` (the reference shots) plus `<name>.json`. The JSON records every candidate's decision (accepted, rejected, not needed, unusable), its distance, whether it was flagged, the keep or drop answer, and the rule. It also stores the median and spread of the leave-one-out distances, and where each shot was taken in the frame. Older profiles still load: their median and spread are computed on load.

**Enrol from the spots you will shoot from, not all from one place.** Which shots you enrol matters more than anything else for the score (see "What the score means").

**Identity and the score only hold for the kind of shot that was enrolled.** Both compare a shot with the enrolled shots. A quick putback after a set-shot enrolment scores low and can be flagged as an unknown player, even though nothing is wrong with it.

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
  - **one sentence** naming the joint and phase that differed most from your usual shots, and how. For example: "Release: shooting elbow further out than your usual shots". Small differences read "close to your usual shots", unless a phase score is below 40 or at least 40 below the other phases; then the sentence names that phase, so it never contradicts the bars.
  - The **red circle** marks that joint on your skeleton for 2 s.

## What the score means

The score says **how close this shot is to your own reference shots**. It measures repeatability of your motion.

**It is not a make/miss probability and does not predict made shots.** A high score means "like your usual shots", not "good form" and not "this will go in".

**How it is computed.** The B2 distance to your references is divided by what is normal for your profile: the median of your references' leave-one-out distances plus one robust SD (1.4826 × MAD) of them. Call the result s. Then:

score = 100 / (1 + exp(3.58 × (log s − 0.20)))

The earlier score (`--score-norm median`) divided by the median only: 100 / (1 + exp(3.55 × (log r − 0.36))).

The mappings are stored in `data/pose/score_calibration.json`, with the method, values, source and date. They were fitted on SPL under leave-one-player-out, on unseen players against their own 10 references, so that a typical clean shot scores **80** and a typical medium synthetic fault scores **40**. The number of robust SDs was set by a rule on SPL, not on our footage: the largest of 0, 1 or 2 where clean stays within 3 of 80, medium faults stay at least 25 below clean, and the clean score moves by at most 7 (SD) between enrolment sets. 1 passes (6.9); 2 does not (9.2). Phase bars and identity still use the median alone. If the file is missing, the app falls back to a percentile among your references.

**Results on SPL** (fixed camera; each player's score from a mapping fitted on the other four):

| Shots | Median, median only | Median, with spread | Middle 50%, with spread |
|---|---|---|---|
| Clean | 80 | 80 | 72-86 |
| Medium faults | 46 | 46 | 24-64 |
| Largest faults | 19 | 20 | 9-44 |

Every player's clean median is 77-84 with the spread (79-81 with the median only). By fault, the median score at the largest size with the median only is: short follow-through 12, timing shift 12, knee bend 22, elbow flare 41, guide-hand push 42. So arm faults lower the score less.

### Why real shots scored lower

`python -m courtvision.pose.score_diagnosis` writes `data/pose/score_diagnosis.json` and `outputs/pose/figures/score_diagnosis.png`. It uses the labelled own adaptation shots: 3 player-recordings, 96 shots. Navy in recording 02 has only 4 such shots, so it is skipped, and the reserved own test clips are not used.

**The earlier score was already relative to each profile**, so dividing by the median enrolment distance could not close the gap. What matters is **which shots are enrolled**:

| Relative distance r of real shots | 01 navy | 01 red | 02 red |
|---|---|---|---|
| First 10 shots as references (what enrolment does) | 2.65 | 1.29 | 1.21 |
| 10 random shots of the session | 1.02 | 1.01 | 0.94 |
| 10 shots evenly spaced over the session | 1.02 | 1.05 | 0.84 |
| 10 shots farthest in spot from the shot | 1.69 | 1.69 | 1.81 |
| SPL clean, unseen players | 0.98 | | |

**Main explanation: where the player shoots from.** Our players move around the frame, while SPL is one free-throw line:
- Turning the view alone raises r on SPL clean shots: 10° 1.19, 20° 1.66, 30° 2.20, 45° 2.98. That is the range of the real values.
- Between shots, joints differ by 0.26-0.48 torso lengths against the first 10 shots, and 0.09-0.37 against the 10 nearest-spot shots (SPL: 0.03-0.05).

**Ruled out as the main cause:**
- **Keypoint noise.** Smoothing changes r by less than 0.01, and adding noise to SPL to match our jitter (about 4 times SPL's) moves r only from 0.98 to 1.02.
- **Keypoint confidence.** Spearman with r is 0.37, -0.10 and 0.10, so no consistent effect.
- **Height in the frame alone.** Spearman is -0.54, 0.35 and -0.36, so the sign flips.
- **Release timing.** The best offset within ±3 frames lowers r by 0.03-0.31.

**Not proven:** the spot measure (hip position and box height) predicts r only weakly on single shots: pooled Spearman 0.09 with the 3rd-nearest enrolment shot. It cannot say which way the player was facing. So there is no on-screen "different spot" warning. Each shot's `spot_distance` is logged for later analysis.

### Results on later real shots

`python -m app.pose.score_eval` writes `data/pose/live_score_eval.json`. Each player enrols their first 10 usable shots, flagged outliers are dropped, and all later usable shots are scored. Shots come from the stored Accurate keypoints.

| Player, recording (later shots) | References kept | Absolute | Median only (before) | Median + spread (after) |
|---|---|---|---|---|
| 01 navy (25) | 7 | 3 (1-7) | 5 (1-11) | **6 (1-13)** |
| 01 red (15) | 9 | 31 (25-47) | 38 (32-55) | **45 (39-62)** |
| 02 red (26) | 9 | 69 (45-87) | 72 (48-88) | **82 (63-93)** |

Median score, with the middle 50% in brackets. "Absolute" divides by the pooled SPL typical distance and is shown for comparison only.

- **Enrolling across the session lifts the score far more:** 10 shots spread over the first half give 19 / 61 / 91, and over the whole session 83 / 77 / 93. The whole-session figure is a best case, not something a live enrolment could do.
- **With mined shots added** (automatically labelled, so a weaker check), recording 01 falls further: navy 2 (84 shots), red 34 (64 shots).
- **Replay of the 21-shot clip through the live path:** median 28 before, 38 after, on 7 shots.

### Faults hardly change the score on real shots

The 2D faults were applied to the same later shots. The same faults on SPL, seen from behind, are the control:

| Fault | SPL clean → faulted (AUC) | 01 navy: drop (AUC) | 01 red: drop (AUC) | 02 red: drop (AUC) |
|---|---|---|---|---|
| Elbow flare 15° | 80 → 37 (0.96) | -0.2 (0.47) | 3.9 (0.60) | 0.2 (0.51) |
| Elbow flare 20° | 80 → 27 (0.98) | -0.1 (0.47) | 5.3 (0.64) | 0.5 (0.53) |
| Short follow-through 0.6 | 80 → 19 (0.99) | 0.5 (0.54) | 3.0 (0.58) | 0.6 (0.54) |
| Short follow-through 0.8 | 80 → 11 (0.99) | 0.9 (0.55) | 4.1 (0.59) | 1.0 (0.55) |

**So on our footage the score does not reliably show a fault of these sizes.** The faults move the wrist 0.20-0.32 torso lengths, far above SPL's normal variation but about the same as ours. Dividing by a profile constant cannot change this: it moves all scores together. The phase bars from B5-kNN do no better (AUC 0.42-0.56).

**What the score can be trusted for on real footage:** a rough "how like your enrolled shots was this one". Do not read a small score change as a form change. The SPL fault results above do not carry over to multi-spot practice footage.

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

Task 11c rerun of accurate 1280 automatic (`data/pose/live_replay_11c.json`): recall 18/21, 1 false event, 28.0 FPS (355 dropped), feedback 0.47 s. Scores on the same 7 shots: median 28 before, 38 after. Recall on this rerun is one shot below task 11b, with no detection code changed; which frames get dropped varies from run to run.

In the task 11 and 11b rows and the notes below, "lite" means **stock** yolo11n-pose, on the **4K** clip. Task 12 follows.

**Reading the results:**
- **The clicked player now survives leaving the frame** with Accurate: 18/21 vs 1/21.
- **The first version re-attached to the wrong player.** In the two-player clip the colour average drifted while the players overlapped, and the engine moved from red to navy at 153 s. That is why colour is now learned only from clear, matching frames. After the fix, the wrong event is gone, at the price of a "lost" message at 151 s.
- **Lite with a click is still weak** (2/21, 5/21). Lite misses the distant player for longer, the 10 s search runs out (at 44.6 s and 82.8 s), and scoring then stops until the next click. For Lite, use automatic mode unless other people are in view.
- **Lite 960 costs no speed** on this GPU, and finds 13 shots instead of 11.
- **Accurate's FPS fell from about 29 to about 26, but not because of the engine:** engine time per frame improved. Decoding this 4K clip takes about 16 ms per frame, so Accurate sits right at the 33 ms budget and FPS moves with the machine's load (26.0-28.2 across runs). Recall was not hurt. A webcam needs far less decoding.
- **Latency** is unchanged at about 0.47 s after release.
- **The stray throw at 32.4 s** is still detected, but enrolment review now keeps it out of the references.
- **Calibrated scores are much lower than on SPL:** median about 30 rather than 80 in task 11b. Task 11c explains this: see "Why real shots scored lower".

Re-acquisitions reviewed by the owner: 14/14 correct in `data/pose/live_replay_reacquisitions.csv`, the closest call (colour 0.36, the highest in this file, limit 0.6) still right. In the task 12 replay runs, one re-acquisition at colour 0.59 was also correct. The before/after crops are in `outputs/pose/replay/` (git-ignored; crops start at the shoulders).

**B2 with 10 camera views per trial** was also tried: fixed 0.830 → 0.832, random 0.765 → 0.773. The gain is below the agreed +0.01, so the current B2 stays (`B2-PCA-Mahalanobis-views10` in `data/pose/results_summary.csv`).

### Task 12: the fine-tuned Lite model

yolo11n-pose was fine-tuned on our own court, with labels from yolo11x-pose at 1920 px, plus human keypoints from TrackID3x3 Indoor. The rule was fixed before any result: PCK at 0.1 on TrackID3x3 test must beat stock, and click recall must be higher than stock Lite's at 25 FPS or more. Evidence: `data/pose/distill_results.json`, `data/pose/live_replay_12.json`, `notebooks/pose_02_modelling.ipynb` section 7.

All runs below are at **1080p**, the demo setting, so stock Lite was re-run there. **Task 11b measured 4K, so its rows above are not like for like:** stock Lite 960 goes from 13/21 to 9/21 in automatic mode, but from 5/21 to 9/21 with a click. Click at 960 px was run 3 times, and every repeat gave the same recall.

| Model | Input | Mode | Recall | False events | FPS (dropped) | Engine ms/frame | Re-acquired / lost | Shots scored |
|---|---|---|---|---|---|---|---|---|
| stock | 960 | click | 9/21 | 1 | 30.0 (0-1) | 10.7 | 9 / 0 | 0 |
| stock | 960 | automatic | 9/21 | 1 | 30.0 (0) | 11.1 | - | 0 |
| stock | 640 | click | 2/21 | 0 | 30.0 (0) | 10.2 | 2 / 1 | 0 |
| stock | 640 | automatic | 10/21 | 0 | 29.8 (33) | 10.6 | - | 0 |
| own labels only | 960 | click | 14/21 | 1 | 30.0 (3) | 11.0 | 4 / 0 | 3 |
| **fine-tuned (Lite)** | **960** | **click** | **13/21** | 1 | 30.0 (2-4) | 11.7 | 4 / 0 | 2 |
| **fine-tuned (Lite)** | **960** | **automatic** | **13/21** | 1 | 30.0 (3) | 11.2 | - | 2 |
| fine-tuned (Lite) | 640 | click | 13/21 | 1 | 30.0 (2) | 10.7 | 4 / 0 | 2 |
| accurate | 1280 | click | 18/21 | 1 | 30.0 (2) | 18.7 | 4 / 0 | 7 |
| accurate | 1280 | automatic | 18/21 | 1 | 30.0 (2) | 19.3 | - | 7 |
| fine-tuned at 640 (not used) | 640 | click | 2/21 | 0 | 30.0 (0) | 11.6 | 1 / 1 | 0 |
| fine-tuned at 640 (not used) | 640 | automatic | 14/21 | 1 | 29.9 (17) | 13.1 | - | 3 |

**Reading the results:**
- **The fine-tuned model is the first Lite that holds a clicked player:** 4 re-acquisitions and no lost player, the same as Accurate, against 9 for stock.
- **The gain is not proven on 21 shots.** It caught 5 shots stock missed and missed 1 that stock caught (exact sign test p = 0.22). The rule asks only for "higher".
- **Own labels only caught one more shot** (14/21), but failed the PCK check, so it stays an ablation.
- **It costs no speed:** about 1 ms per frame at most, and latency after release is still 0.47 s.
- **The extra student trained at 640 px is not used.** Automatic recall is 14/21, but with a click it lost the player, as stock does at 640 (2/21, one run). The webcam keeps the 960 weights at 640 px, which reached 13/21 in both modes on this clip.
- **Scores:** only 2 shots were scored, because 13 caught leaves few after 10 are enrolled. B2 scores on own shots track Accurate's better than stock's on 2 of 3 recordings, and worse on the other. Treat them as no more comparable between detectors than before.

On TrackID3x3 test (human labels), PCK at 0.1, Indoor / Outdoor: stock 0.206 / 0.117, fine-tuned 0.865 / 0.344, Accurate 0.586 / 0.792. **The Indoor figure is inflated:** the model trained on S6 clips of the same setting, and it finds 98% of players where Accurate finds 67%. Outdoor, a court it never saw, is the fairer figure: it finds 51% of players against stock's 14% and Accurate's 83%. On the largest Outdoor players, stock is slightly better (0.347 against 0.304), and on the Drone video the model is far worse than own labels only (0.002 against 0.154).

### Task 10g: the upper-body score

**This default is provisional until the session test.** The score now reads the upper body only: nose, shoulders, elbows and wrists, centred on the shoulders in every frame, with PCA + Mahalanobis fitted on all SPL players (240 components). It passed a rule fixed before any result: at least 0.05 above B2 on own footage for the two arm faults, with the CI above 0, and no more than 0.02 below B2 on SPL's non-knee faults. Evidence: `data/pose/upper_body.json`, `notebooks/pose_02_modelling.ipynb` section 6.4.

| On own footage, later shots | B2 | Upper body |
|---|---|---|
| AUC, elbow flare and short follow-through | 0.537 | 0.612 (+0.075, CI +0.049 to +0.099) |
| Median score: navy, red in recording 1, red in recording 2 | 6, 45, 78 | 74, 70, 78 |
| Shots where the sentence names a leg joint | 25 of 66 | 8 of 66 |

- **What changed in the app:** the score, and the named joint, where a leg joint must now deviate twice as much as an upper-body joint to be named. Its mapping is in `data/pose/score_calibration_upper.json`, fitted with B2's procedure.
- **What stayed on B2:** identity suggestions and enrolment outlier flags, as their thresholds were calibrated on B2. Saved profiles work as they are.
- **The score doesn't see the legs at all.** A knee-bend fault doesn't change it.
- **The legs bar is hidden by default** (`--show-legs` shows it). It reads 0 on normal multi-spot shots, as most fall beyond all of the profile's leave-one-out distances (median 0, 0, 12 across the 3 groups), and it has no evidence behind it: it was never tested on knee faults. If you turn it on, read it as "different legs from enrolment", not as a fault.
- **Don't read much into the higher scores yet.** The evidence is synthetic arm faults on 66 shots, and an AUC of 0.61 is still weak. See section 6.4 for why the SPL numbers overstate this score.

## Known limitations

- **The upper-body score is untested on real faults,** and on SPL it drops below B2 once keypoint noise is added (section 6.4).

- **Lite still misses 8 of 21 shots at 1080p,** against 3 for Accurate. Its joints are also less exact: on Outdoor players it found, 68% were within 0.1 of box height, against 96% for Accurate.
- **The fine-tuned Lite is fitted to these courts.** It may do much worse on an unfamiliar view: it fell to almost nothing on the TrackID3x3 Drone video. Its hip and knee confidence is also lower than stock's (0.85 and 0.81 against 0.99 and 0.98 on Outdoor). **On unfamiliar scenes, use `--model accurate` or `--model lite-stock`.** Accurate wants a GPU. Stock runs like Lite, but its joints were far less exact on the TrackID3x3 test (PCK 0.162 against 0.605). A new distillation on other data is planned.

- **Scores on real footage depend on which shots were enrolled,** and are not comparable with SPL (see "Why real shots scored lower").
- **The score does not reliably show the synthetic faults on our multi-spot footage** (see "Faults hardly change the score on real shots").
- **Torso colour needs different shirts.** Two players in similar colours cannot be told apart, and re-acquisition was tested on red and navy only.
- **A player away for more than 10 s must be clicked again.** Automatic mode keeps working when one person is in view.
- **Phase bars are noisier than the headline score,** and on SPL random cameras they read high (94-100 for clean shots). Use a fixed camera.
- **The webcam path and the live keys are untested here.** The webcam uses the same `FrameSource` code as video files, and the drawing was checked on saved frames, but this environment has no camera or keyboard session.
