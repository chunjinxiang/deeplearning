# CourtVision user guide

How to use the CourtVision website: open it, analyse shots, and read the results. No coding knowledge needed.

CourtVision answers three questions for every basketball shot, each on its own page:

| Page | Question |
|---|---|
| **Shooting analysis** | Made or missed? |
| **Pose consultant** | How consistent was the shooting form? |
| **Court map** | Where was the shot taken? |

Switch pages with the tabs at the top of the site. Each page has links such as *View pose feedback →* that take you to the same shot on another page.

**Contents**

1. [Open the site](#1-open-the-site)
2. [Shooting analysis](#2-shooting-analysis)
3. [Pose consultant](#3-pose-consultant)
4. [Court map](#4-court-map)
5. [Reading the results](#5-reading-the-results)
6. [Recording tips](#6-recording-tips)
7. [Troubleshooting](#7-troubleshooting)

---

## 1. Open the site

| Where | Address | Notes |
|---|---|---|
| **Hosted (cloud)** | <https://cretis-courtvision-practice.hf.space> | Nothing to install. Runs on a free CPU, so it is slower (about 2 processed frames per second on a webcam). Uploads and profiles are private to your browser and cleared after an hour idle. The hosted copy is updated separately, so it can lag behind this repository. |
| **On your own laptop** | <http://127.0.0.1:8766> | Faster, especially with an NVIDIA GPU. Set up once with the steps in the [README](../README.md#run-the-dashboard), then start it with `.\.venv\Scripts\python.exe -m app.main --device cuda` (or `--device cpu`). Keep that terminal open while you use the site, and run only one copy at a time. |

After pulling a new version of the code, reload the page once with **Ctrl+Shift+R** so the browser uses the new page files.

---

## 2. Shooting analysis

![Shooting analysis page](figures/recorded_dashboard_dark.png)

The top of the page has three modes: **Recorded review**, **Upload video** and **Live camera**. Below them, four cards summarise the session: total attempts, predicted makes, predicted misses and predicted shooting %.

### 2.1 Recorded review: replay saved results

Shows a recording that has already been analysed: the team's practice session, or any upload you analysed before.

1. Choose a recording or a saved analysis.
2. Pick a shot in the **Shot library**. Filter with **All shots / Made / Missed / Unknown**.
3. Use **▶ Replay shot**, **Jump to release** or **Play full recording**. Tick **Pause after shot** to stop at the end of each attempt, and **Show shooter skeleton** to draw the player's pose. **Playback speed** slows it down to 0.5× or 0.25×.
4. The panel on the right shows the saved prediction for that shot (Made / Missed / Unknown), the model used, any posture cue, and the shooter at release.

Saved results are shown as they were analysed. Nothing is re-run.

### 2.2 Upload video: analyse your own clip

For an MP4 or MOV video (up to 4 GiB) filmed with a **fixed camera**.

**1. Upload**
1. Click **Choose file**, pick the video, then **Upload video**. Wait for the preview to finish preparing.
2. Your uploads appear under **Saved upload**, and finished analyses under **Saved analysis**. Click **Refresh saved work** if a new one is missing.

**2. Pick a setup frame**
1. Play the preview and pause **near the start**, on a frame where the shooter, the basket and the court lines are clearly visible.
2. Click **Use paused frame for setup**. Shooter matching and court mapping start from this frame, so shots before it get no shooter or location.

**3. Mark the frame.** Choose each item in **Mark on frame** (the drop-down above the picture), then drag a box or click points on the picture:

| Mark on frame | What to draw |
|---|---|
| **Active basket rectangle** | A box around the hoop and net |
| **Shooting area rectangle** | A large box containing the basket box and everywhere the ball flies |
| **Shooter rectangle** | A snug box around the player you want analysed |
| **Visible paint corners A–B–C–D** | The four corners of the painted key, clicked in order around it. Only needed for court mapping. See [Court calibration](COURT_CALIBRATION.md). |

To type exact numbers instead, open **Enter native-pixel coordinates instead of drawing**, paste the values (`left,top,right,bottom` for boxes; `x,y;x,y;x,y;x,y` for corners) and click **Apply to selected marking**. **Clear selected marking** removes the current item.

![Example setup: basket, shooting area, shooter and corners A–D on the yellow key](figures/court_calibration/upload_setup_example.jpg)

**4. Choose the options**

| Option | What to choose |
|---|---|
| **Outcome model** | **Combined GRU** (default). **Trajectory 1D CNN** is the alternative and is better for a miniature hoop. |
| **Enable pose analysis** | Tick to get form scores and posture cues. Then fill in **Player name** and **Camera setup name** (any labels, for example `Jun Yang` and `Court tripod`). |
| **Form scorer** | Leave on **V1 upper - deep, default**. |
| **Enable court mapping** | Tick for court locations (a real court only, not a miniature hoop). |
| **Shooting hand** | The shooter's real shooting hand. Needed for pose and court mapping. |
| **Reference profile** | **Enrol from this recording** the first time (see [Pose consultant](#3-pose-consultant)). Later, choose a saved profile and tick **This is the same player, shooting hand and camera setup as the selected reference**. |
| **Pose-only fallback** | Leave off. |

**5. Check the court corners** (if court mapping is on)
1. Click **Preview paint calibration**. A **white dashed grid** appears over the key.
2. If the grid sits on the painted key, tick **I confirm these four visible paint corners**. If it is twisted or off the paint, re-mark the corners and preview again.

**6. Analyse**
1. Click **Analyse video**. The progress bar shows frames processed. A 1-minute 4K clip can take several minutes. **Cancel job** stops it and keeps the upload.
2. When it says complete, open the run from **Saved analysis**. The results appear on all three pages, and the recording name shows top right.

### 2.3 Live camera

**Before starting**, tick the options you want. They apply to the **next session**, so set them before **Start**:

| Option | When to use it |
|---|---|
| **Select active basket and shooting area next session** | Recommended. Stops other hoops and balls from interfering. You draw the boxes on the first frame. |
| **Room / miniature hoop recovery next session** | For a small indoor hoop. Use it with the **Trajectory 1D CNN** model. |
| **Enable skeleton preview next session** | Draws the selected player's skeleton. |
| **Match shots and enable pose feedback next session** | Form scores and posture cues per shot. Choose a **Reference profile** and the **Shooting hand**. |
| **Enable court mapping next session (real court only)** | Shot locations. You mark the four key corners after starting. |

**Start a session**
1. Click **Find cameras**, allow camera access, choose the camera (an iPhone via Continuity Camera works), then **Start camera**. To try it without a camera, click **Play practice sample**.
2. If asked, draw the basket and shooting area, then **Confirm regions and resume**.
3. For pose or court features, click **Select shooter** and choose the right person box. The feed pauses while you select. If the shooter leaves the view for over a second, select them again.
4. For court mapping, click **Calibrate / recalibrate court**, click corners A–D, **Preview corners**, then **Confirm visible paint corners**.
5. Shoot. Results appear in **Shot results**, with form feedback under **Pose feedback**.
6. Click **Stop** and wait for the final totals before closing the page. Switching to another page also stops the live session.

**First-time profile:** choose **New reference profile**, record at least ten separate shots, Stop, tick 10–20 good ones, and click **Save reviewed reference shots**. Start a new session with that profile to score later shots.

**Results are not instant.** Each result arrives about **3 seconds after release**, because the model waits to see the ball reach the rim and what happens next. The **Result timing** panel counts while it waits, and *Why made / missed takes a few seconds* explains it on the page. See [Live demo limitations](LIVE_DEMO_LIMITATIONS.md).

---

## 3. Pose consultant

![Pose consultant page](figures/recorded_pose_consultant.png)

Shows the selected shot's skeleton, a **0–100 consistency score**, per-phase scores (load, set, release, follow-through) and a **posture cue** such as *"Release: shooting elbow further out than your usual shots"*. **Recurring posture cues** lists the cues that come up most across the session. **Expand pose view** enlarges the skeleton.

**Scores need a reference profile**, which is the player's own 10–20 reference shots:
1. Analyse a video with **Enable pose analysis** ticked and **Enrol from this recording** chosen.
2. On this page, under **Review reference shots**, tick 10–20 good, usable shots, tick *I reviewed the selected actions…*, and click **Save reviewed reference profile**.
3. Analyse later videos of the **same player and camera setup** with that profile selected. Those shots get scores and cues.

The score measures **consistency with the player's own shots**. It is not a technique grade and not a chance of scoring. Reference shots are never scored against themselves.

---

## 4. Court map

![Court map page](figures/recorded_court_heatmap.png)

Shows where shots were taken on a half-court diagram.

- **Shot map** places one marker per located shot (green = made, red = missed). **Attempt heatmap** shows where most attempts came from.
- **Time scope**, **Location** and **Region** filter what is shown. **Show shot markers** toggles the markers on the heatmap, and **Reset filters** clears everything. **Region breakdown** counts attempts per area.
- Click a shot to see **Selected shot location**: its estimated position, or the reason it was not placed.

Positions are relative to the painted key, so there are no metres and no 2-pt or 3-pt labels. Only shots near the key are placed: inside it, up to about 2 m either side, and out past the top of the arc. Wings and corners are withheld rather than guessed. Marking the corners correctly matters most; see [Court calibration](COURT_CALIBRATION.md).

---

## 5. Reading the results

| You see | It means |
|---|---|
| **Made / Missed** | The trained model's decision from the ball's path around the rim |
| **Unknown** | Not enough of the ball was seen, or the clip ended before the outcome. The app says so instead of guessing. |
| **Predicted shooting %** | Predicted makes ÷ resolved attempts, excluding unknowns. It describes this session, not how accurate the model is. |
| **Located / Unmapped** | Whether the shot got a court position |
| **Location withheld** | A safety check refused to guess the position. The reason is shown on the Court map. |
| **0–100 score** | How close this shot's form is to the player's reference shots; higher means more consistent |

Only throws where the ball rises from the player up above the rim count as attempts. Dribbles, bounces and passes are ignored.

---

## 6. Recording tips

- **Fix the camera** on a tripod or stable surface, and don't move it during the clip.
- **Keep the hoop, the painted key and the shooter in view.** If the shooter leaves the picture, uploads re-select them automatically when they come back, but only if no one else wears the same shirt colour.
- **One shooter and one ball** near the basket. Other players in different colours help.
- **Shoot near the key** if you want court locations.
- Shorter clips (15–60 s) are quicker to analyse and check.

---

## 7. Troubleshooting

| Problem | What to do |
|---|---|
| *This site can't be reached / refused to connect* | The dashboard isn't running. Start it again and keep that terminal open. |
| *Another dashboard owns this upload store* | Two copies are running. Stop the other one with Ctrl+C in its terminal, then start one copy. |
| Page looks old after an update | Reload with **Ctrl+Shift+R**. |
| *Preview paint calibration* gives an error | Check the four corners are inside the picture and clicked in order around the key. |
| Fewer shots found than taken | Only shots that rise above the rim count. Keep spare balls out of view and the hoop unobstructed. |
| Dots on the court map in the wrong place (for example behind the board) | The corners are on the wrong lines. Use the painted key's own lines and check the preview grid. See [Court calibration](COURT_CALIBRATION.md#2-which-lines-are-the-key). |
| *Shooter release is not reliably matched* / *No selected person…* | The shot couldn't be linked to the selected shooter: they were out of view, overlapped someone, or the ball was hidden at release. |
| *No stable, visible ground-contact block near release* | The shooter's feet were moving or hidden just before the shot, so the location was withheld. |
| *Location withheld · outside local support* | The shot was taken outside the mapped zone around the key. |
| No posture cue | No reference profile was selected, or the shot couldn't be matched to the shooter. |
| Live results feel slow | Expected: about 3 s per shot, longer on the cloud. See [Live demo limitations](LIVE_DEMO_LIMITATIONS.md). |

More detail: [Court calibration](COURT_CALIBRATION.md) · [Live demo limitations](LIVE_DEMO_LIMITATIONS.md) · [Uploads (technical)](../app/uploads/README.md) · [Live camera (technical)](../app/live/README.md)
