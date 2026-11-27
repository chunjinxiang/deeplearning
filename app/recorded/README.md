# Recorded-video review

## Posture cues (26 November 2026)

- **Pose consultant:** a **Posture feedback** card for the selected shot turns the saved cue into a readable sentence, with phase / joint / change chips, a body diagram and the flagged phase. With the playback copy present, **Replay this shot at 0.25×** replays it slowly.
- **Recurring posture cues:** a panel lists the most frequent cues across the session. In the recorded practice session, *head higher* appears in 8 shots, mostly in the set phase. Click a shot number to review it.
- **Shooting analysis:** the selected shot also shows a one-line **Posture cue**, linking to the Pose consultant.

Display only: saved scores, cues and results are unchanged. Code: `static/form-cues.js`.


The **Recorded review** mode is a local, read-only view of the saved combined
integration results. This mode does not run inference or retrain weights. The
same server now offers a separate **Live camera** mode on Shooting; see
[the live guide](../live/README.md) for CNN/GRU inference and camera controls. The selected-shot panels refer to the same recorded attempt
across the three navigation pages. Outcomes are already known to this replay;
they are not real-time predictions.

## Dark sports dashboard milestone

The main **Shooting analysis** page uses charcoal panels, orange accents, green
makes and red misses. It includes a large video player, selected-shot result,
current model, whole-session statistics, filtered shot library and mini half-court.
Outcome labels/shapes supplement colour. The layout adapts to narrow screens.

- **Shooting analysis:** session totals use saved GRU predictions. Shooting
  percentage is makes / (makes + misses); unknowns are shown separately. It is
  not model accuracy. Unmapped attempts remain in these totals and the library.
- **Pose consultant:** shows the selected shooter's verified saved skeleton on
  the original video alongside the existing pose score and feedback. Toggle the
  overlay, slow playback to 0.5×/0.25×, or expand the viewer.
- **Court map:** larger half-court, attempt-density heatmap, paint-relative region
  statistics and coordinated filters. No coordinates or court calibration changed.

Navigation keeps the selected shot, filters and video position. Entering the
court page pauses hidden video. Browser back/forward works through the page links.
**Show all shots** explicitly reveals all saved outcomes. Turn it off to follow
playback: locations appear at release and colours resolve at decision time.
Misses use diamond markers, makes use circles; the selected marker has an orange
outline. Overlapping points are not moved; use the shot library/history to select.

The model selector shows **Combined GRU** and is deliberately disabled: this
recording currently has one verified, integrated result set. It does not imply
that other trained models do not exist. Additional choices need compatible
predictions/inference and provenance, not cosmetic labels.

All five unmapped shots remain withheld; the active snapshot is unchanged at
39/44 mapped shots, including the previous recorded-review-assisted locations.
No new model downloads or training are needed for recorded review.

![Dark shooting dashboard](../../docs/figures/recorded_dashboard_dark.png)


## Run on this Windows project

From the project root in a VS Code PowerShell terminal:

```powershell
.\.venv-integration\Scripts\python.exe -m app.recorded.prepare_media
.\.venv-integration\Scripts\python.exe -m app.main
```

Open **http://127.0.0.1:8766** in Edge or Chrome. To stop, select the terminal
running the app and press **Ctrl+C**. Closing the browser tab alone does not stop
the server. If using a VS Code notebook, do not run the server inside a cell:
use Terminal > New Terminal. After saved-result/server updates, stop and restart the server. For this
presentation-only update, a hard refresh (Ctrl+Shift+R) reloads the styling and
controls; the saved snapshot remains unchanged.
If the port is busy, use `-m app.main --port 8767` and open that port instead.
No notebook setup cells are required. Use the integration environment, not the
shooting environment; requirements are already in `requirements/requirements-integration.txt`.

The first command creates a silent 720p H264 playback copy of the original
330-second recording. The original remains untouched. Subsequent runs verify
and reuse this copy. Files live under ignored `outputs/recorded_app_v1/`.
On a clean checkout, the review uses the published snapshot for predictions and the verified
replay table in `data/live_development_replay_v1/` for shot times. The loader checks
the snapshot, replay inputs, and any installed analysis caches. Skeleton overlays use original or locally regenerated per-shot keypoints. The MP4 endpoint supports byte ranges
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
   and follows the current attempt. Every attempt enters the map history when **Show all shots** is off.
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
- `integration/results/combined_recorded_v5.json`: preserved shot 37 milestone.
- `integration/results/combined_recorded_v6.json`: active snapshot with all-15 recorded visual review.
- `integration/results/combined_recorded_v4.json`: preserved 28-location milestone including shot 44's pre-release estimate.
- `integration/results/combined_recorded_v3.json`: preserved 27-location milestone after the late restart.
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

The late-restart milestone had **32 pose cards, 33 matched shooters and 27 location estimates**
across 44 attempts. The user-selected frame-9120 corners were visually reviewed
and used to restart tracking after the frame-9004 occlusion stop. The two rejected
assistant proposals were not used. All 672 restart frames passed registration.
Shots 42 and 43 now have extrapolated paint locations. Shot 44 is matched, but its
position remains withheld because of an abrupt footpoint change at release.
This remains an approximate manual calibration, not automatic recovery or measured
floor contact. Frames 9004-9119 remain without accepted registration.

Run `python -m integration.restart_recorded` in the integration environment to
verify/reuse the late replay and reproduce the versioned result. It does not run
new detection or change weights. Notebook **cell 21** preserves that milestone.
The active snapshot adds the conservative pre-release fallback described below.

## Basketball court display

Both maps now show a wood-floor half-court with a hoop, key, free-throw circle,
three-point arc/corner lines and half-court line. The SVG is a schematic: the
paint anchors align the existing unitless coordinates, while surrounding lines
provide visual context only. It does not determine distances or two/three-point
scores. No calibration, model, prediction or saved coordinate changed.

Refresh the browser (Ctrl+F5 if it still shows the old design). Select shot 43
and Jump to release to see the same position in both maps. The original 27-marker
preview remains in integration notebook cell 21 as development history.

## Stable position before release

The v4 milestone has **28 locations across 44 attempts**, with 16 withheld.
Shot 44 uses an accepted position at frame **9697**, **0.17 seconds before release**.
The adapter requires a recent stable block with continuous, matching shooter identity
and valid registration. It cannot cross an occlusion or calibration restart, use a
later landing, or replace a previously accepted location. The underlying release
observation stays suppressed. This is a bounding-box-based estimate, not measured
floor contact or a new learned model.

Run `python -m integration.pre_release_location` in the integration environment to
reproduce the snapshot from saved evidence. No inference or training runs.
Notebook **cell 23** runs independently and shows the evidence, audit and comparison.

Stop the app with Ctrl+C, restart `python -m app.main`, then refresh the browser.
Select shot 44 and **Jump to release**: both maps show the new dot, labelled
**Estimated pre-release position**. The timeline reaches 44 attempts / 28 markers.
Seeking back to shot 43 hides shot 44's dot. All shooting outcomes, pose feedback,
shooter matches and the original 27 coordinates remain unchanged.

## Release location with incomplete form feedback

The preserved v5 milestone has **29/44 locations**, **34 matched shooters** and
**32 pose cards**. Shot 37's saved release estimate is usable even though 27% of
the longer form window is incomplete. The unchanged matcher confirms the same
reliable court track on frames 7716 and 7717. Its previously accepted release
position is displayed; its pose feedback remains unavailable.

Reproduce with `python -m integration.location_without_form` in the integration
environment. No models run. Notebook **cell 25** contains the executed comparison,
release images, coverage chart and audit of the 15 remaining unmapped shots.
All 28 previous locations and every shooting/pose prediction are preserved.

From the project root, restart the app using
`.\.venv-integration\Scripts\python.exe -m app.main`, then refresh the browser.
Select shot 37 and **Jump to release**: the map shows its location while its pose
score says unavailable. Shot 44 still uses the labelled pre-release estimate.

## All-15 recorded visual review (active v6)

The app now presents **39/44 estimated locations**, **43 matched shooters** and
**32 pose cards**. Ten additions use visually reviewed earlier positions, checked
against the saved backend's accepted position and continuous reliable court track.
This is review-assisted recorded coverage; it adds **zero automatic recoveries**.
All previous 29 locations and all shooting/pose results remain unchanged.

The new points say **Reviewed pre-release estimate**, with their source frame and
time before release. They appear at release, not at the earlier position frame.
The app summary also identifies manual review assistance. Shots 3, 24, 28, 36
and 40 remain unmapped; user confirmation of red-shirted shooters 28/40 does not
override unreliable mapping. No trained models changed.

Notebook cell **27** shows all cases, coverage and three evidence pages; cell
**29** plays any of the 15 full-action clips. Restart with
`.\.venv-integration\Scripts\python.exe -m app.main` and refresh. Select shot 10
to check its reviewed location, shot 24 to check abstention, and shot 44 to check
the earlier automatic stable-position fallback still displays correctly.

## Dashboard verification for this milestone

Browser-checked at 1440px and 390px: navigation preserves shot selection, missing
pose/location states remain explicit, filters retain original shot indices,
all-shot map has 39 markers, playback advances and seeks, full-playback selection
works in both map modes, and seeking to zero clears the playback map. No browser
exceptions or horizontal overflow were observed. Existing API/source-preservation
checks and the Node timeline/statistics tests also run against the unchanged data.
No accuracy evaluation or model inference is part of this UI check.


## Pose Consultant: saved skeleton overlay

The page now draws the saved YOLO11m-pose keypoints on the original footage,
with the existing v1-upper feedback alongside it. It does not run YOLO again,
retrain a model, recompute a score, or infer missing joints. Orange connections
and cyan joints identify the selected shooter; confidence below 0.5 is hidden
for display only. The shooting classifier and court mapping are unaffected.

There are **33/44 eligible overlay caches** and **32/44 existing feedback cards**.
Shot 37 has a usable overlay but no saved form score; these are separate states.
Ambiguous/failed extractions (including shots 3, 28 and 40) withhold the skeleton,
even where the user's later identity confirmation is known. Confirming a shooter
does not repair the original extraction. The other player's runner-up skeleton
is never substituted. No unavailable pose feedback or court location is filled.

The overlay uses the decoded video's media timestamp where supported, matches
one nearby source-frame observation, and scales native pixel coordinates into
the contained video rectangle, including letterboxing. It does not interpolate
across gaps. Seeking, resizing, switching pages and changing the selected shot
clear or redraw the overlay. Delayed network responses cannot replace a newer
shot's pose. Older browsers use the video playback clock as a fallback.

Use **Expand pose view** to enlarge both video and skeleton together; close it
with its button or Escape. Native video-only fullscreen and picture-in-picture
are disabled on the Pose page where supported because they omit the overlay
canvas. Slow-motion speed returns to 1× when leaving the Pose page.

### Run and test

Restart the server for the new pose endpoint, then hard-refresh the browser:

```powershell
.\.venv-integration\Scripts\python.exe -m app.main
```

Open `http://127.0.0.1:8766/#pose`. No notebook setup is required.

1. Select shot 1 and **Jump to release**: see the navy shooter's skeleton and
   the unchanged **36.2 / 100** score with the saved head-position feedback.
2. Replay at **0.5×**, toggle **Show shooter skeleton**, and expand the viewer.
   Toggling affects only the drawing; it cannot change the score.
3. Select shot 3: **Overlay unavailable** and **Score unavailable** must remain.
4. Select shot 37: an overlay can appear while its saved score remains unavailable.
5. Switch back to Shooting analysis: selected shot is retained, overlay hidden,
   speed restored to 1×. Five court locations remain withheld.

`pose_overlay_manifest.json` registers the existing 44 cache hashes, snapshot,
source dimensions and identity/quality eligibility. It was prepared during this
milestone. If setting up another checkout with the same local caches, verify it
without inference using:

```powershell
.\.venv-integration\Scripts\python.exe -m app.recorded.prepare_pose_overlay
```

If the original NPZ files are missing, the Mac can regenerate display keypoints using
the verified source MOV, the registered `pose_selection.json`, and the frozen YOLO11m-pose weights.
From the repo root, run:

```bash
.venv/bin/python -m app.recorded.prepare_pose_overlay --regenerate --device mps
```

The command processes shots marked eligible in the original overlay manifest. Playback
prefers an original cache when present. A regenerated overlay appears as **Re-extracted
shooter skeleton** after passing the track quality checks. The new files are stored under
`outputs/recorded_app_v1/<source hash>/pose_keypoints/`. Saved form scores still come
from the published review snapshot.

Files: `pose_overlay.py` validates and serves points; `prepare_pose_overlay.py`
registers caches; `static/pose.js` owns synchronisation/drawing. Existing model
implementations remain in their shared modules.

```powershell
.\.venv-integration\Scripts\python.exe -m unittest discover -s tests -p test_recorded_pose_overlay.py -v
node --test tests/test_recorded_pose.js tests/test_recorded_timeline.js
```

Browser checks cover source-frame alignment, playback/seek, 390px/1440px layout,
overlay hiding, partial/missing poses, stale responses, expanded view, navigation
and preserved feedback. These are presentation checks, not new model accuracy.

![Pose Consultant with saved skeleton](../../docs/figures/recorded_pose_consultant.png)

## Half-Court Mapping & Heatmap

Open `http://127.0.0.1:8766/#court` after running
`.\.venv-integration\Scripts\python.exe -m app.main` from the project root.
Restart an older app process with Ctrl+C, then hard-refresh the browser. No
notebook cells, model inference, new dependencies or media preparation are needed
on this existing checkout.

The court page defaults to **Whole recording**, independently of the Shooting
page's playback map. The cards, map, region table and shot library share the
court time scope and filters. Session coverage remains labelled **39/44 mapped**.
**Up to paused video time** shows only attempts that have occurred, with pending
outcomes until the saved decision time. Visit Shooting analysis to seek/play;
hidden video pauses when returning to the court page.

**Attempt heatmap** sums smooth kernels at the existing locations. It is a
relative attempt-density display, not a calibrated probability, accuracy score
or success heatmap. Its smoothing width is fixed in diagram units; the colour
scale uses the maximum from all 39 plotted positions in the recording and does
not rescale when filtering. Toggle **Show shot markers** to inspect the density.
Overlapping markers remain at their exact saved coordinates, with the selected
one drawn last. Use the library/history to select overlapping attempts.

Regions partition the saved local-paint coordinates: paint includes its boundary;
left/right are outside the respective paint sidelines; **Beyond free-throw line**
is beyond the paint end and between the extended sidelines. Baseline-side and
out-of-diagram locations, if present, stay in the statistics but are not clamped
onto the floor or included in heat. Region boundaries are presentation groupings,
not a learned classifier or a change to court tracking. The surrounding court is
illustrative; no measured distance or two/three-point attribution is inferred.

The current full-view breakdown is 9 in paint, 23 left, 3 right, 4 beyond the
free-throw line and 5 unmapped. All 44 predictions remain intact (19 made,
25 missed). Shooting percentages use made / (made + missed); pending/unknown are
excluded, empty denominators display a dash. Filtering to makes naturally gives
100% for populated regions: it describes that filtered subset, not model quality.
Unmapped shots **3, 24, 28, 36 and 40** stay in the library and aggregate counts,
never as fabricated court positions or heat contributions.

### Quick review

1. Open Court map: 44 attempts, 39 located, 19 predicted makes, 43.2% predicted
   shooting percentage. This is not accuracy.
2. Switch **Shot map → Attempt heatmap**, then hide/show markers.
3. Select a region (dropdown or table), and Made/Missed in the library. All four
   views should agree. **Reset filters** restores the complete recording.
4. Set Location to **Unmapped only**: five attempts, no markers or heat. Select
   shot 3: its location stays withheld. Follow **Watch shooting footage** or
   **View pose feedback**; selection remains shot 3.
5. On Shooting analysis, seek to a release before its decision. Return to Court
   map and choose the paused-time scope: the attempt remains pending until the
   saved decision. Seeking backwards removes later attempts.

Implementation is in `static/court.js` (schematic and read-only region/density helpers)
and the shared `app.js`, HTML and CSS. No backend, weights,
notebooks, source labels, predictions, calibrated coordinates or pose caches changed.

```powershell
node --test tests/test_recorded_court.js tests/test_recorded_timeline.js tests/test_recorded_pose.js
.\.venv-integration\Scripts\python.exe -m unittest discover -s tests -p test_recorded_app.py -v
.\.venv-integration\Scripts\python.exe -m integration.verify_preservation
```

Browser checks cover heat toggles, filter intersections, empty/unmapped views,
pending outcomes, marker keyboard selection, cross-page selection, 390px/1440px
layout and unchanged records. These checks test presentation, not model accuracy.

![Court heatmap and filters](../../docs/figures/recorded_court_heatmap.png)
