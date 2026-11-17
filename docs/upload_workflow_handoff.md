# Upload workflow handoff — 17 November 2026

> **Evaluation correction (17 November 2026):** the sample was paired with labels from the wrong recording. The historical 0/2 outcome result below is invalid. See [the correction](upload_validation/source_label_correction.md) and the updated evaluation notebook. The saved predictions are unchanged; the two complete shots are reviewed misses.

Implemented on **`feature/upload-video-analysis`**, created from the fetched
`origin/feature/live-pose-court` at **`37b4b9f`**. The dark dashboard retains its
Shooting analysis, Pose consultant and Court map pages, with a new Upload video
source. Existing recorded results and the live inference path are retained.

The workflow supports MP4/MOV upload, source-frame setup, CNN/GRU selection,
optional pose/court analysis, ten-shot reference enrolment, progress, cancellation,
stable shared shot IDs, saved skeletons and reopening completed runs. Inference
runs on every original decoded frame. Model weights and tracking thresholds were
not changed. All new processing lives in shared Python modules under
`courtvision/uploads/`; HTTP/UI adapters remain in `app/`.

## Measured sample results

The supplied 20-second, 720p development sample contains **three manually reviewed
attempts**: made, made, missed. It was already used in project development and is
not an independent test. Its final action has incomplete ending context.

| Measure | Combined GRU + pose/court | Trajectory CNN + pose, court off |
|---|---:|---:|
| Original frames processed | 600/600 | 600/600 |
| Detected / labelled attempts | 3/3 | 3/3 |
| Attempt precision / recall | 100% / 100% | 100% / 100% |
| Extra / missed attempts | 0 / 0 | 0 / 0 |
| Correct resolved classifications | **0/2** | **0/2** |
| Unknown outcomes | 1 | 1 |
| Pose feedback | 2/3 (66.7%) | 2/3 (66.7%) |
| Court locations | 0/3 | Disabled; no coordinates |
| CPU processing time, including model load | 270.3 s | 249.4 s |

Both classifiers predicted missed, missed, unknown. **The workflow works, but
these classification results are poor and do not establish reliable deployment
accuracy.** Detection metrics are separate from conditional outcome accuracy.
Unknowns are excluded from its denominator. The two associated shots had usable
pose windows, but no accepted stable ground-contact block; the third lacked a
reliable selected-shooter association. No guards were relaxed to improve coverage.

The [executed evaluation notebook](../notebooks/integration/upload_workflow_evaluation.ipynb)
includes separate metric plots, per-attempt reasons, original video failure frames
with supported skeletons, and a VFR timing plot. Its
[reviewed sample report](upload_validation/reviewed_sample.json) records the
label checksum, matching method, run IDs, timings and individual results.

Final saved runs, available in this checkout's upload library:

- GRU: `936cc27d2f264a9fb255498dbd85b951`
- CNN: `c8884eec5d394b6fb6fd28ac1ac34998`

The ten-shot bundled sample profile is checked against the exact sample hash;
its reference actions are outside the 20-second clip. General profiles additionally
bind player, camera setup, hand, preprocessing and pose-model versions. Same-source
enrolment/earlier actions are excluded from later assessment.

## Validation

**129 Python tests passed; one archived-fixture test is blocked. All 47 JavaScript
tests passed.** The blocked test is
`test_recorded_app.RecordedAppTests.test_unprocessed_shots_and_missing_media_are_explicit`:
the archived v1 snapshot requires missing
`outputs/integration_recorded_v1/pose_sidecar.json`. It was already missing at the
initial recorded-review check. The active v6 44-shot snapshot, its API, protected
inputs, playback ranges and saved skeletons passed their checks.

Headless Microsoft Edge checks at 1440px and 390px passed without JavaScript
exceptions or mobile horizontal overflow. They exercised upload/setup, a real CNN
room-mode job, empty-result handling, reopening, all three pages, live-sample
start/process/stop, and combined-result playback. Selected-shot identity persisted
across pages; the uncertain third action hid its skeleton and score. A microsecond
timestamp-boundary regression was fixed: the checked skeleton frame aligned to
the displayed video timestamp within rounding precision (`-0.000s` displayed).
Real worker cancellation withheld partial results and retained uploaded media.

Tests also cover nonzero source PTS, VFR gaps, phone rotation, pending endings,
nearest-observation training bins, multiple/overlapping people, missing detections,
ambiguous releases, supported/unsupported contact, ten-reference boundaries,
profile compatibility, reference holdout, corrupted results, multiple servers
sharing storage, and orphan-worker shutdown. Injected-model contract tests are
identified separately from real neural inference.

See [machine-readable checks](upload_validation/checks.json). Detailed local logs,
browser screenshots and hash snapshots are retained under
`outputs/upload_validation/`. `scripts/run_upload_checks.py` returns a nonzero exit
when any suite fails, including the documented missing archived fixture.

## Preservation and change separation

- All **28 subsequently supplied asset files** match their pre-inference hashes,
  including the detector, both three-seed ensembles and frozen pose models.
- **1,540/1,544** initially snapshotted files remain byte-identical. The other four
  are user-supplied label/pose metadata files from the asset bundle; their text is
  identical to the integrated branch and only checkout line endings differ.
- No existing saved result, shared detector/classifier implementation, pose
  model code, court backend or live tracking implementation changed.
- User-supplied `ASSETS_MANIFEST.json`, `ASSETS_README.txt` and the four metadata
  files are excluded from feature commits. They remain in the working tree.
- No tracking experiment is included. Future experiments should use separate
  branches/commits and separate saved runs against this integration baseline.

## Changed files and commits

[Complete feature-file list](upload_validation/changed_files.txt).

| Area | Files |
|---|---|
| Shared processing | `courtvision/uploads/{storage,media,settings,pipeline,profiles,worker,evaluation,__init__}.py` |
| Server and jobs | `app/uploads/{routes,jobs,__init__}.py`, `app/recorded/server.py`, `app/main.py` |
| Existing dashboard | `app/recorded/static/{upload,app,dashboard-live,pose}.js`, `index.html`, `style.css` |
| Regression tests | `tests/test_upload_workflow.py`, `test_upload_evaluation.py`, `test_upload_timing.js` |
| Validation tools | `scripts/validate_upload_workflow.py`, `audit_upload_browser.py`, `audit_uploaded_results.py`, `run_upload_checks.py`, `check_upload_preservation.py`, `build_upload_evaluation.py` |
| Dependencies / instructions | `requirements-upload.txt`, `.gitignore`, `README.md`, `app/uploads/README.md` |
| Evaluation / handoff | New notebook, this handoff and `docs/upload_validation/` reports |

Commit messages:

1. `feat(upload): integrate durable video analysis with the dashboard` — `9b0366f`.
2. `fix(upload): terminate worker process trees on cancellation` — tested Windows
   launcher/child-process cleanup, without model or tracking changes.
3. `test(upload): document reviewed sample evaluation and handoff` — separate
   notebook/evidence/documentation commit, with no tracking changes.

The branch is committed locally; it has not been pushed or merged.

## Run instructions, required assets and limits

The [upload run guide](../app/uploads/README.md) lists exact asset locations and
Windows/macOS environment commands. On this prepared Windows checkout:

```powershell
.\.venv-integration\Scripts\python.exe -m app.main --device cpu
```

Open <http://127.0.0.1:8766>, then **Upload video**, or select a completed analysis
from the saved-run list. Model inference is not rerun when opening a completed run.
Profiles, uploads and run artifacts live under ignored
`outputs/upload_workflow_v1/`. Playback copies are silent. A new run is required
after cancellation, identity loss or a changed setup; partial inference is not resumed.

The full original 4K recording, physical miniature-hoop footage, a hardware webcam
and macOS/MPS were not available for validation. Room mode was exercised by disabling
court mapping. The three-shot clip cannot validate real ten-shot enrolment coverage;
the new and existing reference contract tests cover its rules. Pose consistency is
similarity to reference motion, not a claim about good technique or scoring. Court
coordinates remain unitless; no physical distance or two/three-point classification
is inferred. Profiles from re-encoded/trimmed copies require the user's review of
recording lineage because different file hashes cannot prove independent actions.

To regenerate the notebook after another real sample run, install `nbformat`,
`nbclient` and `ipykernel` in the selected environment, then run
`python -m scripts.build_upload_evaluation`. The original evaluation notebooks
are untouched. Timestamp handling follows PyAV's documented
[PTS and time-base contract](https://pyav.org/docs/stable/api/time.html).
