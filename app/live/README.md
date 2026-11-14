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

Extract **CourtVision-dashboard-live-Mac-v1.zip**. In a native Mac Terminal, `cd`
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

`service.py` adapts the existing `live-demo/engine.py`. `routes.py` supplies local
same-origin endpoints. `app/recorded/static/dashboard-live.js` handles the mode
and statistics; capture and finalization reuse `live-demo/camera.js` and `session.js`.

Run `python -m unittest discover -s tests -p test_dashboard_live.py -v` in the
integration environment and `node --test tests/test_dashboard_live.js`.
`scripts/validate_dashboard_live.py` sends actual sample JPEGs through both models.
Its saved proof is `outputs/live_dashboard_integration_v1/api_smoke.json`.
The notebook's final live-dashboard section shows the results and limitations.
Rebuild a new named archive with `scripts/build_live_dashboard_bundle.py --output PATH`;
exclusive creation protects existing handoff archives.
