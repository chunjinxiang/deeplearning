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
- `static/court.js`: shared half-court schematic and paint-to-display transform.
- `integration/results/combined_recorded_v3.json`: active 44-shot snapshot after the late restart.
- `integration/results/combined_recorded_v2.json`: preserved 25-location milestone.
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

Current coverage: **32 pose cards, 33 matched shooters and 27 location estimates**
across 44 attempts. The user-selected frame-9120 corners were visually reviewed
and used to restart tracking after the frame-9004 occlusion stop. The two rejected
assistant proposals were not used. All 672 restart frames passed registration.
Shots 42 and 43 now have extrapolated paint locations. Shot 44 is matched, but its
position remains withheld because of an abrupt footpoint change at release.
This remains an approximate manual calibration, not automatic recovery or measured
floor contact. Frames 9004-9119 remain without accepted registration.

Run `python -m integration.restart_recorded` in the integration environment to
verify/reuse the late replay and reproduce the versioned result. It does not run
new detection or change weights. Notebook **cell 21** shows the latest evidence.
Restart the app and refresh the page after updating to this snapshot. Check shots
42 and 43 with **Jump to release**, then shot 44: the latter must have no map dot.

## Basketball court display

Both maps now show a wood-floor half-court with a hoop, key, free-throw circle,
three-point arc/corner lines and half-court line. The SVG is a schematic: the
paint anchors align the existing unitless coordinates, while surrounding lines
provide visual context only. It does not determine distances or two/three-point
scores. No calibration, model, prediction or saved coordinate changed.

Refresh the browser (Ctrl+F5 if it still shows the old design). Select shot 43
and Jump to release to see the same position in both maps, then shot 44 to check
that its location stays withheld. The history still reaches 44 attempts / 27
markers. The updated preview is embedded in integration notebook cell 21;
earlier screenshots remain as development history.
