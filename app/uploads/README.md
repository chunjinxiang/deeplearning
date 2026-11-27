# Uploaded-video analysis

Start `python -m app.main --device cpu` from the repository root and open
<http://127.0.0.1:8766>. Select **Upload video** on Shooting analysis. The existing
recorded snapshot and live-camera routes remain available.

1. Upload an MP4/MOV. The original is retained and a silent, timestamp-verified
   H.264 preview is prepared. The maximum upload size is 4 GiB.
2. Pause before the first action and select **Use paused frame for setup**.
   Draw the active basket and a shooting rectangle containing the basket and
   complete ball flight. Coordinate inputs provide a keyboard alternative.
3. Choose Combined GRU or Trajectory 1D CNN. Enable pose and/or court mapping.
   Select the shooter with a tight rectangle and specify the shooting hand.
4. For pose, name the player and fixed camera setup. Select a compatible profile
   and confirm compatibility, or choose enrolment. For court mapping, mark the
   four visible paint corners A–B–C–D, preview, then confirm. The existing court
   geometry validator and tracking backend are used. Do not guess hidden corners.
   Which lines to click, how to check the preview grid, and a worked example:
   [docs/COURT_CALIBRATION.md](../../docs/COURT_CALIBRATION.md).
5. Select **Analyse video**. Progress reports original frames processed; cancel
   stops the worker and retains the upload. Completed results open across all
   three existing pages. Saved analysis can be reopened without model inference.

For a room or miniature hoop, leave court mapping off. Shooting and pose do not
need calibration. Coordinates are unitless paint estimates: there are no physical
distances or two/three-point labels. Unmapped attempts remain in shooting totals.

Pose scores measure similarity to reference motion, **not correct technique or
scoring probability**. On the Pose page, review and select 10–20 usable enrolment
actions before saving a reference. The frozen models are never fitted. Same-source
assessment must occur after the final reference window with sufficient separation;
earlier/enrolment actions retain their outcomes but receive no assessment score.
Re-encoded or trimmed duplicates across different uploads require the user's
review of recording lineage; byte hashes cannot establish that lineage.

The supplied `sample_navy_v1` profile is offered only for the exact packaged
20-second sample, with navy / left / `practice-sample-camera-a`. Its ten reference
actions were recorded outside that sample. Other live profiles without explicit
player/camera/version provenance are not assumed compatible; enrol a new profile.

## Assets and installation

Use Python 3.13 (3.12 is also supported by the existing model environment). Keep
the frozen package at these project-relative locations:

- `live-demo/assets/best_custom_v2.pt`, `practice_camera_a.json`
- `live-demo/assets/combined/`: three checkpoints, `frozen_manifest.json`, `sampling.py`
- `live-demo/assets/cnn/`: three checkpoints and `frozen_manifest.json`
- `.cache/models/yolo11m-pose.pt`
- `outputs/pose/models/frozen/v1-upper.pkl`, `b2_final.pkl`, `upper_final_lower.pkl`
- `data/pose/frozen_models.json`, `score_calibration_v1-upper.json`
- Optional sample: `live-demo/assets/sample.mp4` and
  `outputs/live_form_profiles_v1/sample_navy_v1.{json,npz}`.

Restore exact supplied bytes; the loaders verify frozen model checksums. There
are no automatic checkpoint downloads or training fallbacks. Legacy recorded
review also needs its existing saved inputs, playback cache and pose caches.

Windows PowerShell, from the repository root:

```powershell
py -3.13 -m venv .venv-upload
.\.venv-upload\Scripts\python.exe -m pip install -r requirements/requirements-upload.txt
.\.venv-upload\Scripts\python.exe -m app.main --device cpu
```

On this checkout the prepared `.venv-integration` can be used instead:

```powershell
.\.venv-integration\Scripts\python.exe -m app.main --device cpu
```

macOS Terminal:

```bash
python3.13 -m venv .venv-upload
source .venv-upload/bin/activate
python -m pip install -r requirements/requirements-upload.txt
python -m app.main --device auto
```

`auto` selects MPS/CUDA when available, otherwise CPU. Use `--device cpu` if an
accelerator fails. macOS/MPS and a physical webcam were not exercised in this
Windows validation. Close the server with Ctrl+C; closing the tab leaves jobs
running. Use `--port 8767` for a different port and `--upload-store <folder>` for
an isolated store. Only one dashboard can own a store at a time.

## Files and runtime boundaries

- `courtvision/uploads/`: source decoding, timestamped preview, settings,
  inference orchestration, profiles, persistence and evaluation.
- `app/uploads/`: bounded same-origin HTTP upload endpoints and cancellable,
  serialized subprocess workers. `app/recorded/static/upload.js` owns setup UI.
- Unchanged shared runtime: `live-demo/engine.py`, `courtvision/live_recovery.py`,
  frozen trajectory scorers, `app/live/pose.py`, `form.py`, `matching.py`, `court.py`,
  `regions.py`, `courtvision/pose/` and the court teammate's backend.

Storage defaults to ignored `outputs/upload_workflow_v1/`:

```text
uploads/<uuid>/original.mp4|mov, playback.mp4, poster.jpg, timeline.json, manifest.json
runs/<uuid>/manifest.json, provenance.json, evidence.sqlite, events.json,
            results.json, <stable-shot-id>.pose.json, checksums.json,
            reference_candidates.npz (when enrolment is usable)
profiles/profile_<uuid>.json + .npz
```

Each frame retains decoded PTS, stable index and native coordinates. Inference
uses the uploaded original, not the preview or browser pixels. Every frame runs
detection. Frozen outcome inputs select the nearest observed frame in each 30 Hz
bin (maximum quantization about 16.7 ms); empty bins stay missing. Pose, calibration,
clips and overlays use the original timestamps. Display rotation is applied to
both native inference and preview pixels. Files without valid increasing PTS,
changing dimensions or unsupported rotation are rejected with an export instruction.

Final shot association uses disk evidence after proposal reconciliation. Selection
loss/overlap revokes identity; the worker never silently chooses another player.
Use a new run with a later clear setup frame if needed. Mapping uses the existing
stable near-release/pre-jump contact policy and fails closed after calibration or
identity loss. Camera movement is not repaired automatically.

Run results, settings, selected profile provenance, dependency versions, model and
code hashes are retained. Result and overlay checksums are verified on reopening;
playback checksum is verified when a file's size/mtime changes. Failed/cancelled
partial runs are never exposed as completed. Interrupted runs are labelled and
must be rerun; there is no automatic resumption inside a model call.

## Validation

```powershell
.\.venv-integration\Scripts\python.exe -m scripts.run_upload_checks
.\.venv-integration\Scripts\python.exe -m scripts.validate_upload_workflow
.\.venv-integration\Scripts\python.exe -m scripts.check_upload_preservation
```

Real-model validation creates new uploads/runs using the bundled development
sample, with GRU + pose/court and CNN + pose/room mode. It does not change old
predictions. See [handoff](../../docs/upload_workflow_handoff.md) and the separate
[evaluation notebook](../../notebooks/integration/upload_workflow_evaluation.ipynb)
for measured results, failure examples and limitations. Tracking experiments and
threshold changes are outside this feature branch.
