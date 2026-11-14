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
- Four paint corners could not be confidently established from this footage.
  **Calibration is unconfirmed and all real shot coordinates remain null.**
  No nearest player, later footpoint, or guessed corner is substituted.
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

## Next integration milestone

Confirm four visible paint corners on suitable development footage, then replay
consecutive native frames through `CourtVisionService`. Link the pose-selected
shooter to a reliable court track at the **same release frame**, using observed
boxes; leave ambiguity unassociated. The adapter already accepts validated
release associations. Only then demonstrate real shot locations and build the
combined dashboard/live interface. This test does not promote any model or
change the default shooting classifier.
