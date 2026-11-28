# Live demo: latency and limitations

This page explains what the audience will see during the live demo, and why. In particular, it explains why the **made / missed result appears a few seconds after the shot**. For model accuracy, see [MODEL_DEVELOPMENT.md](MODEL_DEVELOPMENT.md).

---

## Why the result takes a few seconds

The live app doesn't decide while the ball is in the air. It waits until it has seen the ball pass the rim, **plus 1.25 s after it**. Without that extra time it can't tell a clean make from a rim bounce, because in a 2D image a miss can overlap the hoop.

What happens to one shot:

1. **The shot is detected.** The ball tracker sees an upward arc towards the hoop and opens a **shot window**, starting 0.5 s before detection.
2. **The window stays open for 3 s.** Ball positions are collected until the window closes. This covers the flight, the rim and the 1.25 s after it that the model was trained to look at.
3. **The model scores the shot.** The 32-step trajectory goes to the frozen GRU (or 1D CNN), and the result appears. Scoring itself takes only about 5 ms.
4. **Optional recovery.** If the main tracker lost the ball and a second tracker near the basket rescued the shot, that result waits **another 3 s**, so the main track can finish first. This avoids counting a shot twice.
5. **Laptop processing.** The laptop processes fewer frames per second than the camera sends. Each frame takes time to analyse, which adds delay on top of the steps above.

### Measured delay

From the replay of the actual live engine on our 44-shot practice recording (`data/live_development_replay_v1/matched_attempts.csv`, column `emitted_seconds`). Times are in video seconds, so laptop processing time is not included.

| Processed frame rate | Shots | Result after the shot window opened | Result after the shot started (labelled release) | Result after the outcome was visible (labelled end) |
|---|---:|---:|---:|---:|
| All frames (~30 fps) | 44 | 3.5 s | median **2.9 s** (max 3.2 s) | median **1.9 s** (max 2.3 s) |
| Every 3rd frame (~10 fps) | 44 | 3.5 s | median 2.9 s (max 3.2 s) | median 2.0 s (max 2.4 s) |
| Every 6th frame (~5 fps) | 31 of 44 detected | 3.5 s | median 3.0 s (max 3.5 s) | median 2.0 s (max 2.6 s) |

So expect:
- **about 3 s** after the release for a normally tracked shot;
- **about 6 s** if the shot was rescued by the recovery tracker;
- **more** if the laptop is processing slowly.

A lower frame rate doesn't make results much slower in video time. It makes them **less reliable**: at ~5 fps, 13 of 44 shots were never detected (see [MODEL_DEVELOPMENT.md §2.6](MODEL_DEVELOPMENT.md#26-from-classifier-to-automatic-live-app)).

### What the dashboard now shows

In **Shooting analysis → Live camera**:
- **Result timing** panel, next to the latest result:
  - while a shot is pending, it shows *"Shot detected · waiting for the ball's ending… 1.7 s"* with a progress bar;
  - afterwards, it shows the last delay plus the session's median and slowest delay.
- **Result delay** column in Shot results: the delay for every shot, measured in the browser.
- **"Why made / missed takes a few seconds"** explainer, with the reasons above.

All of this is display only. No model, threshold or backend logic changed.

---

## Limitations to state during the demo

| Limitation | What it means on stage | Evidence |
|---|---|---|
| **Results take ~3 s (up to ~6 s)** | Pause after each shot. Don't expect an instant call | Measured above |
| **Live accuracy is lower than offline** | Fully automatic: 66/88 per camera on the new visit, against 75–78/88 offline with SAM tracking. Quote the live numbers for the demo | MODEL_DEVELOPMENT §2.5–2.6 |
| **Miniature hoop is harder** | Use room mode with the 1D CNN. The latest rehearsal scored 10/15 (7/8 makes, but 3 misses called made) | `docs/data/live_rehearsal_20261124_v1/` |
| **Sparse tracking → "unknown"** | If the ball is hidden near the rim, or frames are dropped, the app says *unknown* instead of guessing | Coverage gate in `live-demo/engine.py` |
| **Posture feedback needs setup** | Before Start: tick *Match shots and enable pose feedback*, choose a saved profile (or record 10 reference shots), then **select the shooter**. Some shots get no cue if the ball-to-hand evidence is unclear | `app/live/README.md` |
| **Posture cue ≠ technique grade** | Cues compare with the player's own reference shots. Pose cannot predict made / missed (AUC 0.52) | MODEL_DEVELOPMENT §3.2 |
| **Court mapping is off for the room demo** | It needs 4 visible paint corners on a real court. Coordinates are relative to the key, with no metres. Shots far from the key (wings, corners) are withheld | `docs/COURT_CALIBRATION.md` |
| **One court** | All our own footage is from one court. Other venues need checking | MODEL_DEVELOPMENT |
| **Cloud demo is slow** | Hugging Face free CPU: about 2 processed fps on a webcam; the fixed 20-second practice clip took 2 min 12 s (132.43 s, 28 Nov benchmark). Each visitor gets a private session, up to 4 at once | `README.md` → *Hosted practice benchmark* |

### Suggested script line

> "The made/missed call comes about three seconds after the shot. The model waits to see the ball go through, or bounce off, the rim before deciding. You can see the timing panel counting while it waits. Live, the app has to find and track every shot itself, so it's less accurate than our offline test: about 70% balanced accuracy versus 80–86%."
