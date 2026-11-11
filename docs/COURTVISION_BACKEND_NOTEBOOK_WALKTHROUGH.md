# CourtVision Backend MVP notebook walkthrough

Updated and validated 2026-11-11. The notebook uses the existing CourtVisionService, LocalYoloDetector, RegistrationTracker and player mapping functions.

## Why Mode B was restricted

The previous `video_catalog()` required every input to match historical source-specific research clearance evidence. Only three Court A recordings passed. `WalkthroughRun` applied that allowlist to both modes, so an ordinary authorized user video could never reach calibration. This confused eligibility for a reviewed research dataset with permission for a user inference session.

Mode A still uses the exact reviewed IMG_3110 baseline and annotation. Mode B now requires a session rights declaration and validates the supplied source. It reads project restriction metadata to enforce exclusions, quarantine and held-out protection, but requires no historical registry membership or annotation. Research `train`/`validation` roles and unverified training-license status do not themselves authorize or prohibit ordinary inference. Explicit restrictions still take precedence. Training/evaluation gates and all historical records are unchanged.

## Open in local VS Code

Open `notebooks/backend/CourtVision_Backend_MVP_Walkthrough.ipynb`, select `.venv/Scripts/python.exe`, and Run All. This builds controls only; it does not select files, affirm rights, confirm calibration, start inference or train a model. No HTTP server is needed.

## Mode A: Run verified baseline

1. Choose **A - Run verified baseline**, then **Open verified baseline**.
2. Load reference frame **0**. The source SHA256, reviewed annotation hash, native grid, corner confirmations and physical orientation are checked before using the fixture.
3. Press **Preview calibration**, inspect the overlay, enter your reviewer name, tick the confirmation box, then press **Confirm calibration**.
4. Set end frame **150** and press **Run selected range**. Inspect or export the results in sections 8-11.

Mode A is fixed to `data/videos/IMG_3110.MOV` with SHA256 `9d5cefded6059f305db22fc9f94e9ac706e7778f3e2efd6a6db5fa1c9dde12c2`. It cannot be redirected to another recording. A different reference requires fresh points.

## Mode B: User-Provided Video

1. Choose **B - User-Provided Video** and click **Choose your video**. The native desktop file picker accepts MP4/MOV files from any accessible local folder. Leave the recording where it is; no copy into `data/videos` or dataset registration is needed. Cancelling retains the current selection.
2. Check the displayed path. Tick **I affirm that I have the right to process this video with CourtVision for inference**, optionally enter your name, then click **Open my video**. Selecting a different file clears the declaration and session.
3. Choose and load a clear reference frame. New sessions start with **no corner coordinates and no physical anchor descriptions**.
4. Describe the basket end and the two physical venue sides. These are persistent physical identities, not screen left/right.
5. Open the desktop corner picker and click all four visible named corners in the following order.

| Marker | Named corner | Unitless paint target |
|---|---|---|
| 1 / B0 | `paint_baseline.side_0` | (0, 0) |
| 2 / B1 | `paint_baseline.side_1` | (1, 0) |
| 3 / F0 | `paint_freethrow.side_0` | (0, 1) |
| 4 / F1 | `paint_freethrow.side_1` | (1, 1) |

The baseline is the basket-end boundary. Free-throw corners use the far stripe edge, away from that basket, with consistent paint boundary edges. If a required corner is hidden, select a clearer reference; do not guess.

The fixed-size popup preserves aspect ratio and converts display pixel centres to original video pixels. **U / Backspace** undoes, **R** resets, **Enter** accepts the four-point draft, and **Esc** cancels. Accepting a draft is not calibration confirmation.

6. Press **Preview calibration**. Check all four corner identities and physical orientation against the overlay. Enter a reviewer name, tick the confirmation box and press **Confirm calibration**.
7. Choose a short inclusive end frame and **Run selected range**. More than 600 frames requires a separate acknowledgment. The notebook uses real local YOLO; it supplies no external detection boxes.
8. Inspect the source/court panels, per-frame results and optional CSV tables. Close the notebook service when finished.

The session declaration includes the selected SHA256, UTC timestamp, exact statement, optional name, `scope="inference_only"` and `grants_dataset_eligibility=false`. It is stored in `service/sessions/<sid>/admission.json`, exposed in session metadata and copied into the walkthrough inputs record. It is a user declaration, not independently verified ownership or fabricated historical provenance.

## Input validation and restrictions

The shared admission layer validates file existence, a supported extension, nonempty size up to **8 GiB**, SHA256 identity, a decodable first frame, positive FPS/frame count and agreement between decoded pixels and native resolution. Native dimensions are limited to 8192 per side and 8192 x 4320 total pixels. Source identity is checked again before calibration, processing and notebook export. Decoder failures later in a segment stop processing.

The desktop picker offers MP4/MOV; the existing backend's other supported extensions remain available to API/Python callers when the decoder supports them. An extension alone is not proof of valid media.

Known excluded/quarantined/protected held-out names are rejected before payload access. Stored source SHA256 identities reject identical bytes under renamed or uploaded filenames before decoding. This uses existing metadata, never builds an index by opening protected media. In this project, test2 is quarantined, test3 is held out and test4 is explicitly excluded. A declaration cannot override those restrictions. Hash protection covers byte-identical copies, not arbitrary re-encoding or edited derivatives. Missing restriction metadata fails closed.

No registry rows, annotations, datasets, checkpoints, readiness gates or training permissions are changed. Uploading or selecting a video does not add it to a training dataset.

## Upload/session workflow for a future frontend

See [the API handoff](COURTVISION_FRONTEND_API.md) for all endpoints and named-point payloads.

1. Send the raw file as `application/octet-stream` to `POST /videos?filename=game.mp4`.
2. Obtain the user's rights affirmation, then send the returned token to `POST /sessions`:

```json
{
  "video_source": "uploads/<returned-token>_game.mp4",
  "rights_confirmed": true,
  "declared_by": "Optional operator name"
}
```

3. Fetch the chosen reference frame; collect four native-pixel named points and physical anchors; call calibration preview, explicit confirmation, then process.
4. Call `POST /sessions/{sid}/calibration/reset` when starting a new reference/draft and clear displayed player positions. A rejected preview also revokes earlier calibration and current results.

The Python equivalent is `service.create_session(absolute_path, rights_confirmed=True, declared_by="operator")`. HTTP filesystem paths remain confined to configured roots or uploads. Upload receipt is unvalidated storage; session creation performs media validation. Rejected/oversized/interrupted uploads remove their partial files. The API remains a local single-worker prototype; deployment/authentication is outside this change.

## Failure and reinitialization

A tracking failure stops the segment with null homographies and null player coordinates. Rejected player projections also retain null coordinates; CSV cells are blank. Extrapolated points retain their warnings and may lie outside [0,1]; they are never clipped to look valid.

Collect/export the stopped segment first. Select a later suitable reference, load it, click four fresh points, preview and explicitly confirm. Physical anchors remain fixed within a session. Another basket end needs a new session. Reference/draft changes clear active calibration, current result access and displayed result panels. Earlier exports remain separate on disk; no continuity across the gap is claimed.

Interrupting notebook polling does not cancel the background worker. Use **Refresh / collect run**; cleanup waits for active work. Kernel restart loses in-memory sessions. Every walkthrough run creates a new folder under `outputs/backend_walkthrough/`.

## Real validation results (2026-11-11)

- **47 backend tests passed**, including HTTP upload/session flow, strict rights declaration, unknown synthetic MP4 admission, safe picker callback/cancellation, empty corner state, named manual clicks, preview/confirmation, corrupt/unsupported/missing inputs, byte/resolution limits, source mutation, protected names/hashes, renamed/reuploaded synthetic protected files, tracking cut/nulls, stale calibration, reinitialization, changed-source export and readable outputs.
- **6 existing research policy/gate tests passed**: exclusions still apply to annotation/propagation/training/evaluation paths, and unverified research usage still blocks training readiness. No optimizer or training run was started.
- A fresh project ipykernel ran the notebook's actual button callbacks from `notebooks/backend` with real local YOLO and the existing tracker.
- **Mode A:** frames 0-150, 151 valid registrations, 171 person observations: 151 `mapped_extrapolated`, 20 rejected with null coordinates. All **151 frames** matched the historical baseline's mapping statuses and coordinates; maximum coordinate difference **0.0**. All 151 exported MP4 frames decoded.
- **Mode B:** a newly encoded authorized eight-frame derivative of Court A, stored outside the research dataset, had a new SHA256 and no registry entry. Selection started empty, simulated manual clicks passed preview/explicit confirmation, and real YOLO produced eight extrapolated observations across eight valid tracked frames. Every result carried that selected video's SHA256 and its actual 1920 x 1080 native grid. All eight exported frames decoded.
- **Zero notebook UI errors and zero training calls** in the integration run. **523 historical JSON metadata, baseline checkpoint and core-code files** were SHA256-identical before/after execution. Protected media was neither opened nor decoded. Renaming/reupload tests used generated files and existing hash metadata.

The native file dialog and corner mouse events were driven with mocks; this does **not** establish human OS interaction or VS Code webview playback. The new-video real-YOLO fixture is a derivative of the authorized baseline, not evidence of accuracy on a new physical venue. Independent synthetic inputs also exercised admission and mapping with a declared synthetic detector.

Evidence under [outputs/backend_inference_validation_20261111](../outputs/backend_inference_validation_20261111):

- [Backend test log](../outputs/backend_inference_validation_20261111/unit_tests.txt)
- [Research gate test log](../outputs/backend_inference_validation_20261111/research_gate_tests.txt)
- [Integration results and exact output folders](../outputs/backend_inference_validation_20261111/integration_results.json)
- [Executed notebook](../outputs/backend_inference_validation_20261111/Walkthrough.executed.ipynb)
- [Preservation hashes](../outputs/backend_inference_validation_20261111/preservation.json)
- [Reproducible notebook validation harness](../outputs/backend_inference_validation_20261111/validate_notebook.py)

Optional HTTP test dependencies were installed only in ignored `outputs/backend_inference_validation_deps` (FastAPI 0.162.4, Starlette 0.52.1, Pydantic 2.14.3). The project .venv and dependency files were unchanged. To repeat backend tests with these isolated dependencies:

```powershell
$env:PYTHONPATH = (Resolve-Path outputs/backend_inference_validation_deps).Path
.venv/Scripts/python.exe -X utf8 -B -m unittest discover -s tests -p "test_backend*.py" -v
```

The interactive notebook contains no validation harness or automatic confirmation; those appear only in the executed output copy.

## Remaining limits

Successful admission does not guarantee mapping. Four corners must be visible, the paint must support a usable planar homography, and video quality/camera motion must allow tracking to pass validation. The reference preview checks geometry, not semantic correctness; users must inspect it. Corruption after the first frame is discovered when that frame is requested or processed.

Coordinates are unitless local paint coordinates, not measured full-court positions, distances or speeds. Bounding-box footpoints approximate floor contact; spectators, jumping and occlusion can mislead detections. Persistent player IDs and independently verified player-position accuracy are unavailable. MP4 playback depends on local codecs; JPG panels remain available. The native pickers require a local desktop kernel, and source hashing adds startup time for large files.

## Exact changed files

- `notebooks/backend/CourtVision_Backend_MVP_Walkthrough.ipynb`
- `tools/backend_walkthrough.py`
- `courtvision/backend/video_inputs.py` (new shared inference admission layer)
- `courtvision/backend/service.py`
- `courtvision/backend/http_api.py`
- `tests/test_backend_video_inputs.py` (new)
- `tests/test_backend_walkthrough.py`
- `tests/test_backend_mvp.py`
- `docs/COURTVISION_BACKEND_NOTEBOOK_WALKTHROUGH.md`
- `docs/COURTVISION_FRONTEND_API.md`

`workflow_policy.py` was inspected and reused unchanged. The detector, tracker and mapping modules are unchanged. Generated fixtures, dependencies, logs and results are confined to ignored outputs. No commits or pushes.
