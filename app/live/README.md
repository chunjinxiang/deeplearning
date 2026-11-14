# Live shooting in the main dashboard

The Shooting page now offers **Recorded review** and **Live camera**. Live mode uses
exactly the existing YOLO11 detector, recovery pipeline, sampler and frozen CNN/GRU
ensembles. No training or saved-result replacement happens. Models load on the
first Start; sample playback waits for loading before starting at frame zero.

## Windows project

From the deeplearning project root:

```powershell
.\.venv-integration\Scripts\python.exe -m app.main --device cuda
```

Open **http://127.0.0.1:8766**, then **Shooting analysis > Live camera**.
Choose **Combined GRU** or **Trajectory 1D CNN**, then **Play practice sample** to
check inference without a camera. The model choice locks while running. Click
**Stop**, wait for final totals, then choose another model and start again.
Starting a session resets its history and totals. Recorded review stays unchanged.

## MacBook Pro M4 portable package

Extract **CourtVision-dashboard-live-pose-preview-Mac-v1.zip**. In a native Mac Terminal, `cd`
into the extracted **CourtVision-dashboard** folder, then run:

```bash
bash start-dashboard-mac.sh
```

Use native Python 3.11–3.13 (the launcher checks it). First launch installs the
listed dependencies; do this before class. Open **http://127.0.0.1:8766** manually.
The launcher selects MPS when available; if an accelerator error occurs, stop the
server and use `bash start-dashboard-mac.sh --device cpu`.

This smaller package includes live shooting, frozen weights and the practice
sample. It intentionally omits the private recorded pose/court caches; those
navigation choices are disabled with an explanation. All three recorded pages
remain available in the full project where their original assets are present.

## Camera and stopping

Use the laptop browser. Close QuickTime/FaceTime, connect the iPhone with the
existing working Continuity Camera setup, then choose **Find cameras**, allow
camera access, select the iPhone and choose **Start camera**. Keep one basket and
one active ball in view. The small source preview shows incoming camera frames;
the large view shows the most recently processed frame and detector overlays.

**Stop** releases the camera, waits for the outstanding frame and closes pending
attempts. Leaving Live mode for Recorded/Pose/Court also stops the session. Wait
for **Final results** before closing the browser; tab-close finalization is only
best effort. Use **Ctrl+C in Terminal** to stop the server itself.

## Select a shooter and show the skeleton

1. In **Shooting > Live camera**, tick **Enable skeleton preview next session** before starting.
2. Choose CNN/GRU and start the camera or practice sample. Model loading/warm-up happens before sample playback.
3. Click **Select shooter**. Processing pauses on a frame with numbered person boxes. Choose the matching **Person N** button; the feed resumes automatically.
4. Look for the mint **SELECTED** box and skeleton. **Clear selection** removes it. Selection is reset on every new session.
5. If the selected person is lost, overlaps someone or there is a long frame gap, selection is revoked. Click **Select shooter** again once they are clearly visible. Never shoot while selecting: shooting analysis is paused too. The camera itself is not recorded during the pause.

The app loads the existing hash-verified **YOLO11m-pose** weights, with no training,
weight replacement or automatic download. This is a **640-pixel inference preview**;
the recorded form extraction used 1280. Only joints with confidence at least 0.5
are drawn. Skeletons use the current processed frame, with no stale joint carryover.
A pose failure leaves the shooting pipeline usable. Untick the option and restart
to return to shooting-only processing. Time spent selecting is excluded from the
processed-fps display.

Selection is a conservative geometric track, not verified person re-identification.
It controls only this preview: it does **not yet** attribute shot results to that
person or calculate form feedback/court coordinates. The Pose Consultant page
still reviews saved footage, and navigating there ends the live session.

An additional pose forward pass can reduce camera throughput. Same-frame replay
parity cannot guarantee identical camera outcomes when fewer frames are processed.
Test both modes on the actual Mac and keep the overlay off if tracking becomes too
sparse. Miniature-hoop and live pose quality still need an on-device rehearsal.

## Interpreting results

- Counts are the selected model's current-session predictions, not ground truth.
- Predicted shooting percentage excludes unknown outcomes; it is not accuracy.
- Recovery can add about three seconds. Incomplete endings remain unknown.
- Reconciled event lists replace the table, so counters do not accumulate duplicates.
- Live pose feedback and live court mapping are not connected. They remain saved
  recorded analysis in the full project. The five unmapped recorded shots stay withheld.
- Raw live video and replayable shot clips are not saved. Record separately when
  collecting evaluation data. Miniature-hoop performance still needs a rehearsal
  on the actual Mac, phone and hoop; Windows checks cannot establish that result.

## Verification and files

`service.py` adapts the existing `live-demo/engine.py`. `pose.py` adds the optional frozen detector and selected-person preview without editing the pose teammate's modules. `routes.py` supplies local
same-origin endpoints. `app/recorded/static/dashboard-live.js` handles the mode
and statistics; capture and finalization reuse `live-demo/camera.js` and `session.js`.

Run `python -m unittest discover -s tests -p test_dashboard_live.py -v` in the
integration environment and `node --test tests/test_dashboard_live.js`.
`scripts/validate_dashboard_live.py` sends actual sample JPEGs through both models.
Its saved proof is `outputs/live_dashboard_integration_v1/api_smoke.json`.
The notebook's final live-dashboard section shows the results and limitations.
Rebuild a new named archive with `scripts/build_live_dashboard_bundle.py --output PATH`;
exclusive creation protects existing handoff archives.

The live pose preview has additional checks in `tests/test_live_pose.py` and `tests/test_live_pose.js`. `scripts/validate_live_pose_preview.py` compares both shooting models with preview off/on using the same 600 frames. Its proof and figures are in the final section of `notebooks/integration/recorded_pipeline_evaluation.ipynb`.
