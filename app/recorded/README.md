# Recorded-video review

This is a local, read-only view of the saved combined integration results. It
does not run inference, accept new uploads, retrain weights or replace the live
camera prototype. All three cards refer to the selected recorded attempt; the
outcome is already known to the replay and is not a real-time prediction.

## Run on this Windows project

From the project root in a VS Code PowerShell terminal:

```powershell
.\.venv-integration\Scripts\python.exe -m app.recorded.prepare_media
.\.venv-integration\Scripts\python.exe -m app.main
```

Open **http://127.0.0.1:8766** in Edge or Chrome. To stop, select the terminal
running the app and press **Ctrl+C**. Closing the browser tab alone does not stop
the server. If using a VS Code notebook, do not run the server inside a cell:
use Terminal > New Terminal. After result/code updates, stop and restart the
server, then refresh the browser so it loads the new snapshot.
If the port is busy, use `-m app.main --port 8767` and open that port instead.
No notebook setup cells are required. Use the integration environment, not the
shooting environment; requirements are already in `requirements-integration.txt`.

The first command creates a silent 720p H264 playback copy of the original
330-second recording. The original remains untouched. Subsequent runs verify
and reuse this copy. Files live under ignored `outputs/recorded_app_v1/`.
Source and saved-input hashes are checked. The MP4 endpoint supports byte ranges
for seeking. The server binds only to your own machine (`127.0.0.1`).

## What to check

1. Select shot 1: video, saved GRU outcome, navy shooter, pose score and an
   extrapolated local-paint location should appear together.
2. Click **Replay shot**, then **Jump to release**. Replay pauses after the
   selected window unless you uncheck that option. Scrubbing outside the window
   displays a warning that the cards still refer to the selected shot.
3. Select shot 3: navy identity is user-confirmed, but pose score and court
   location remain withheld. Its existing GRU prediction stays unchanged.
4. Select shot 7: it now has processed pose/court results, rather than the old
   **Not processed** placeholders. Some other shots remain unavailable because
   the underlying evidence is ambiguous; they are not silently filled in.
5. Click **Play full recording**. It starts at zero, disables the per-shot pause,
   and follows the current attempt. Every attempt enters **Shots so far**.
   Located shots get a numbered marker at release; missing locations remain in
   the history. Without a release estimate, an attempt enters at decision time.
6. Map colours remain pending until the saved GRU decision time, then become
   made/missed. Seek backwards: future dots and history entries disappear.
   Clicking a dot or a shot selects that attempt for individual review.
7. All 44 attempts have now been checked. Read the app's coverage cards for the
   available subset. These counts are **not accuracy**. Overlapping dots retain
   their actual estimates; use the history buttons to select overlapping shots.

```powershell
.\.venv-integration\Scripts\python.exe -m unittest discover -s tests -p test_recorded_app.py -v
.\.venv-integration\Scripts\python.exe -m integration.verify_preservation
node --test tests/test_recorded_timeline.js
```

## Files and boundaries

- `data.py`: verifies saved inputs and joins playback timestamps.
- `prepare_media.py`: browser-compatible copy, no models.
- `server.py`: read-only local routes and fixed media endpoint.
- `static/`: browser layout and selection controls.
- `integration/results/combined_recorded_v2.json`: active 44-shot snapshot.
- `integration/results/combined_recorded_v1.json`: preserved six-shot milestone.
- `notebooks/integration/recorded_pipeline_evaluation.ipynb`: evidence and explanation.

Pose remains in `courtvision/pose/` and `app/pose/`. Court code remains in
`courtvision/backend/` and `courtvision/court_registration_v2/`. The shooting
runtime remains in `courtvision/trajectory_classifier.py`, `app/shooting/` and
`live-demo/`. This view does not copy or alter those implementations.

Pose feedback measures consistency against provisional reference shots, not
correct form. Court positions are unitless paint estimates, not metres or
two/three-point labels. The GUI has no model selector yet: only one saved combined
configuration has been integrated, so adding a selector now would imply results
that have not been generated and checked.

To reproduce the extension, use `python -m integration.extend_recorded pose`,
then `court`, then `combine` in the integration environment. The pose stage
extracts missing windows using the existing frozen model; completed runs and
the original six results are reused. The court stage reuses saved detections
and the already-confirmed frame-300 calibration. Neither stage trains weights.
Reference shots overlapping the query are excluded from its provisional form
profile. Details and the full results table are in integration notebook cell 19.

Current coverage: 32 pose cards, 30 matched shooters and 25 location estimates
across 44 attempts. Court tracking stopped at frame 9004 after occlusion. The
proposed restart corners were rejected and not applied; final shots 42-44 have
no court location yet. Run `python -m integration.extend_recorded pick-restart`
to place exact corners in the existing guided picker. Use the mouse wheel to
zoom, click A-B-C-D around the paint, U to undo, Enter to save a draft, or Esc to
cancel. A draft is not applied automatically. Do not change the original
calibrations or model assets to bypass this review.
