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

Open **http://127.0.0.1:8766** in Edge or Chrome. Stop the server with Ctrl+C.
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
4. Select shot 7: shooting remains available; pose and court say **Not processed**.
5. Coverage is 44 shooting predictions, six shooter matches, five pose feedback
   cards and five court locations. These counts are **not accuracy**.

```powershell
.\.venv-integration\Scripts\python.exe -m unittest discover -s tests -p test_recorded_app.py -v
.\.venv-integration\Scripts\python.exe -m integration.verify_preservation
```

## Files and boundaries

- `data.py`: verifies saved inputs and joins playback timestamps.
- `prepare_media.py`: browser-compatible copy, no models.
- `server.py`: read-only local routes and fixed media endpoint.
- `static/`: browser layout and selection controls.
- `integration/results/combined_recorded_v1.json`: existing combined snapshot.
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
