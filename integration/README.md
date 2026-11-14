# Recorded shooting + pose + court integration

This is a **development integration smoke test**, not a new model or a finished
three-component live app. Work lives on `integration-shots_pose_court`.

## What is connected

1. Re-score the **44 saved automatic development attempts** with the unchanged
   Combined GRU in the existing shooting environment.
2. Extract real YOLO11m-pose keypoints for the **first six automatic attempts**.
   Use the teammate's frozen `v1-upper` scorer and original preprocessing.
3. Join by exact video SHA256 and stable shot ID. Convert the live replay's
   30 Hz ticks to source frames using the recorded source FPS.
4. Pass all outcomes through the court teammate's **Shot Event 1.1** validation,
   counts and chart renderer. Pose feedback stays in a separate linked record.

The existing shooting, pose and mapping algorithms have not been edited.
`upstream_manifest.json` records the exact source revisions and imported bytes.
Shared shooting files were retained where branches differed. Runtime sources,
their small metadata and relevant tests were imported; teammates' research
notebooks and large training artifacts remain on their own branches.

## What this test does NOT establish

- No fresh accuracy claim: the recording was already used in development.
- The pose player name/hand is **annotation-assisted**, using the teammate's
  reviewed index. This does not demonstrate automatic cross-component re-ID.
- Twenty disjoint later attempts (ten per player, independent of make/miss)
  supply **provisional integration references**. They are not approved examples
  of correct technique. Consistency scores are not shooting probabilities.
- One of six query shooters was ambiguous; its pose score was withheld.
- In the original smoke test, calibration was unconfirmed and all coordinates
  were null. The subsequent confirmed-calibration check below maps five of six
  release estimates. The original smoke-test snapshot remains unchanged.
- The calibrated mapping connection is exercised with a generated-video fixture
  in `test_integration_recorded.py`. That checks data flow, not real court accuracy.
- This is recorded replay, not a real-time throughput or Mac/iPhone test.

## Run and view

Open `notebooks/shot_03_evaluation.ipynb`, the **Recorded shooting + pose + court
integration** section near the end. Its display cell reads the committed small
result snapshot and figure; it can run alone after a kernel restart, using the
normal shooting kernel. No inference runs from that display cell.

From the project root, reproduce the work in order:

```powershell
# 1. Original shooting environment: verify unchanged frozen predictions.
& .\.venv-video\Scripts\python.exe -m integration.verify_shooting
# 2. Separate pose/court runtime: extract only missing pose windows, then score.
& .\.venv-integration\Scripts\python.exe -m integration.pose_recorded
# 3. Validate joins and generate the table, six-shot preview and court artifacts.
& .\.venv-integration\Scripts\python.exe -m integration.run_recorded
# 4. Software checks in their respective environments.
& .\.venv-video\Scripts\python.exe -m integration.checks shooting
& .\.venv-integration\Scripts\python.exe -m integration.checks integration
# Review audit: requires the supplied ZIP and local pre-integration snapshot.
& .\.venv-video\Scripts\python.exe -m integration.verify_preservation
```

Local runtime outputs are in `outputs/integration_recorded_v1/`. A changed input
requires a new version/output directory rather than reusing an old feature cache.
The all-frames replay must already exist in `outputs/live_development_replay_v1/`.
There is no automatic full-video inference fallback.

## Isolated dependencies and assets

The recorded run used Python 3.13.7 and the core numerical/model versions from
`pose/dev`, with PyTorch CUDA 13.0 on Windows. Do **not** install these over
`.venv-video`, whose shooting runtime remains unchanged.

For a new Windows NVIDIA machine, create a separate Python 3.13.7 environment,
then install `requirements-integration.txt` with the appropriate PyTorch index:

```powershell
uv venv .venv-integration --python 3.13.7
uv pip install --python .venv-integration/Scripts/python.exe -r requirements-integration.txt --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match
```

`requirements-pose.lock.txt` is retained verbatim as the teammate's complete
freeze reference. Optional ONNX/OpenVINO/TensorRT export engines are not installed
for this PyTorch-only smoke test. The full SPL fingerprint test needs SPL data and
was not run here; loading the frozen model and mappings is hash-verified instead.

The supplied `courtvision_pose_models_20261114.zip` was checked against all nine
entries in `SHA256SUMS.txt` before extraction. It populates ignored `.cache/models/`
and `outputs/pose/models/`; none of those weights belong in this commit.
The court walkthrough's optional stock detector is also local/ignored:
`notebooks/analytics/yolo11n.pt`, SHA256
`0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`.
Its upstream tests require that file even though the integration uses cached
shooting outcomes. It is not the trained ball/hoop/player detector.

## Confirmed paint calibration and release association (2026-11-14)

Justin confirmed the displayed yellow **paint** corners at frame 0 and the same
physical corners at frame 300. A-D is the basket baseline; B-C is the free-throw
line. These are **not three-point lines**. The two small calibration JSON files
record the exact source hash, native pixel coordinates, confirmation and limits.

`calibrate_recorded.py` reuses saved YOLO player boxes (1280x720), scales them to
native 3840x2160 pixels, and calls the teammate's unchanged court service.
`release_matching.py` compares the existing pose-selected box with court boxes
at the estimated release frame. It requires unique overlap, a reliable court
track, and the same ID on at least one of the two preceding frames. This selects
the recipient of feedback; it does not classify made/missed. Pose selection
remains annotation-assisted and release timing remains an estimate.

Observed results:

- First segment: frames 0-94 accepted; frame 95 rejected by the reserved-feature
  alignment check. A nearby red-shirted player obscures the court in that frame.
  Occlusion is a plausible contributor, not a proven exclusive cause.
- After Justin confirmed the clearer frame 300, all 912 frames through 1211
  completed. Frames 95-299 are not mapped; no implicit reset bypasses a failure.
- Five of six attempts have associated court tracks and release-position
  estimates. Shot 3 remains unassociated because the upstream pose selection
  was ambiguous. Shots 1 and 4 are extrapolated just outside the paint.
- Calibration-segment track IDs stay separate; `T1` in one segment is not
  automatically the same person as `T1` in another segment.
- Coordinates are unitless and bbox-based, not verified floor contacts,
  distances, two/three-point labels, or new accuracy measurements.
- All 44 frozen GRU outcomes were reproduced unchanged. No YOLO or pose
  inference or training was needed for this milestone.

In `notebooks/shot_03_evaluation.ipynb`, run **cell 112** under **Confirmed paint
calibration and release matching**. It works alone after a kernel restart and
shows the table and saved figures. **Cell 114** plays the full-frame shot 3
review clip if the ignored local video exists. Existing experiments are retained.

Reproduce (separate integration environment, from repository root):

```powershell
& .\.venv-integration\Scripts\python.exe -m integration.calibrate_recorded
& .\.venv-integration\Scripts\python.exe -m integration.calibrate_recorded --calibration integration/calibration_practice_restart_v1.json --output outputs/integration_court_release_restart_v1
& .\.venv-integration\Scripts\python.exe -m integration.visualize_release_review --review-video
& .\.venv-integration\Scripts\python.exe -m integration.checks integration
```

Saved runs are not overwritten. Changed inputs require a new output version.
`integration/results/court_release_v1.json` and `docs/figures/integration_*.png`
or `.jpg` provide small reviewable evidence; raw runs and the review video stay
under ignored `outputs/`. No dependency or model changes are required.

Next: resolve the ambiguous shot 3 identity/release from its full replay, then
extend mapping coverage and test the actual demo view. This recorded test does
not establish continuous automatic calibration recovery or a combined live app.
