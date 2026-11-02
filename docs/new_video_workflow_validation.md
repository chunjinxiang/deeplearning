# New-video workflow validation

Validated on 2026-11-02. The notebook retains Q1-Q15 and its reusable Python modules. The working player identity/shooter association implementation is preserved: **6/8 automatic mappings** on actual IMG_3111 frames 0-1799. No frontend, commit or push was added.

## Selection and processing

Q2 reads FPS, native resolution, total frame count and content SHA256 from `VIDEO_PATH`. With `MAX_TEST_FRAMES=None`, `FRAME_COUNT` is the video's total frame count. A positive `MAX_TEST_FRAMES` explicitly selects a development prefix starting at frame 0. There is no implicit 300-, 1800- or 1851-frame cap.

Player detection, persistent identities, camera alignment, player mapping, shot analysis, shooter association and rendering share that selection. Q11 requires `SCORING_FRAME_COUNT == FRAME_COUNT`. Rerun from Q2 after changing the video/range; restart the kernel after changing modules. Q2 clears dependent notebook variables, and stage manifests reject a changed scope.

Q3 checks video-bound court/hoop references before expensive inference. If they are missing, run Q7-Q8 for setup, then return to Q4. Court points and independent geometry checks must be reviewed. Basic mode also provides a reviewed rim/support-template fallback in Q7-Q8, always in tracked mode. Default reference frame 0 and full selected segment bounds are conveniences for a continuous view, not proof of stationary camera or successful tracking. Existing reference bounds are never extended automatically.

Automatic predictions and manually reviewed outcomes remain separate. No Ground Truth CSV is needed for normal processing. Optional saved review JSON can be disabled with `USE_REVIEWED_LABELS=False`; it never supplies automatic events or modifies the scorer.

## What is automatic

| Step | Current behavior | Manual setup / remaining limit |
|---|---|---|
| Video metadata and frame selection | Automatic; full file by default | Select the file and an existing compatible checkpoint |
| Player detection and stable identity | Automatic over every selected frame | Occlusion/ambiguous identity remains unresolved rather than forced |
| Court initialization | No reliable automatic physical-landmark initializer exists | Four native-pixel court points plus independent marks and visual review |
| Camera alignment | Existing dynamic LK/RANSAC alignment follows reviewed anchors | Drift/cuts/obscured landmarks can need more anchors; failures stay unmapped |
| Basic hoop localization | Template tracking after reviewed initialization; complete coverage is checked | COCO has no hoop class; supply rim/support template and further segments if tracking is lost |
| Custom hoop localization | Compatible ball/hoop/player detector can supply hoop detections | Unseen-video reliability of such a checkpoint was not validated here; court initialization still requires review |
| Ball tracking, shot detection, Made/Miss scoring | Original teammate pipeline; exact selected range or exact compatible cache | Existing observation gaps/unknown outcomes remain; no events invented |
| Shooter association and court mapping | Existing improved evidence-based implementation | Insufficient release evidence or invalid homography remains excluded |
| Rendering and exports | All selected source frames plus separately counted five-second summary | Silent, precomputed output; large MP4s use file links |

The court model covers one FIBA-style half court. An entire file is supported as a processing scope; a full game alternating between two baskets is **not** automatically supported geometrically. It needs additional mapping design, not just larger reference bounds. The real court/model geometry is approximate; accepted homographies are not surveyed player-location accuracy.

## Actual tests and results

All complete-workflow tests executed Q1-Q15 in fresh Jupyter kernels. Source notebook outputs are cleared to avoid displaying an old prefix result beside the new full-video default; executed copies retain the evidence.

| Test | Selected/analyzed source frames | Valid court alignments | Automatic events: Made / Missed / Unknown | Automatic mappings | Encoded output frames |
|---|---:|---:|---|---:|---:|
| Actual IMG_3111 regression, explicit `MAX_TEST_FRAMES=1800` | 1800 / 1800 | 1800 / 1800 | 8: 1 / 2 / 5 | **6 / 8** | 1950 = 1800 + 150 summary |
| Complete new clip, `MAX_TEST_FRAMES=None`, one reviewed court anchor | 180 / 180 | 20 / 180 | 1: 0 / 0 / 1 | 0 / 1 | 330 = 180 + 150 summary |
| Same complete clip after additional reviewed court anchors | 180 / 180 | 176 / 180 | 1: 0 / 0 / 1 | **1 / 1** | 330 = 180 + 150 summary |

The regression reused the verified existing 1800-frame prediction cache. It preserved the eight automatic predictions and associated identities `[P1, P1, P1, P2, P1, null, null, P2]`. Events 006/007 remain excluded for insufficient observed release/departure evidence. The six mapped shots and both P2 attempts are preserved. See [the existing identity report](shooter_identity_validation.md) for their per-event diagnostic table.

The new complete-file test used `new_complete_clip.MOV`: actual IMG_3111 source frames 0-179, encoded as a separate 180-frame, 3840x2160, 30 FPS, six-second file with lossless H.264 settings. Its SHA256 is `855ec052ccf7892315e9c8795b675fda36ef1a6190520bbfdc09a7b87850c130`. It is a **source-derived clip, not an unseen camera or a test of the full 44,311-frame recording**. Small RGB decoding differences remain (sampled maximum four channel levels); the geometry is unchanged. Provenance and native-frame overlay inspection are saved with the evidence.

Initially the new clip discovered **zero** matching court/hoop references and no matching analysis; IMG_3111's references/cache were not reused. A court anchor and tracked hoop reference were explicitly initialized and reviewed for the new file. Shot analysis ran fresh (`analysis_reused=false`) across all 180 frames. There were no reviewed outcome labels and no Ground Truth CSV inputs. The one automatic event remained Unknown and associated with P1. With only the frame-0 anchor, the original `accumulated_drift_failed_anchor_check` rejected frames 20-179, so the shot was unmapped due to homography failure, not association failure.

After inspecting native-frame court overlays, additional manual court anchors at frames **10, 20, 32, 44 and 150** restored the shot's mapping. The unchanged event cache was reused; no scoring or association changes were made. Its location is frame **50**, P1, **(10.308382 m, 2.287928 m)**. Frames **94-97** still fail the same accumulated-drift check and remain unmapped. All 180 source frames are nevertheless present in analysis and rendering. No threshold was relaxed to force these frames or the event to map.

### Full IMG_3111 default preflight

Actual metadata: **44,311 frames**, **30.0017942442 FPS**, **3840x2160**, **1476.945 seconds**. SHA256: `e6536106024e41e950b25d54ad737ac264a6bf1080473926fe9177c72c43647b`.

The default notebook selected **0-44310**, rejected existing shorter analyses as complete results, and stopped Q4 before inference with these missing reference ranges:

- Court: **1851-44310**.
- Hoop: **1800-44310**.

The full 44,311-frame source was **not analyzed or rendered**. It needs reviewed reference coverage and may need additional anchors after actual tracking failures. The preflight does not silently reduce the request to the previously tested range, nor claim tracking success from reference coverage alone.

## Cache, resource and integrity checks

- Short, foreign, reordered and falsely enlarged observations are rejected. Analysis validates video/model hashes, FPS, resolution, exact contiguous frame coverage, configuration and provenance; Basic scoring also binds hoop references and adapter revision. Player, identity and alignment cache identities bind their inputs and selected range.
- Playback timelines/shot rows bind the selected video; render preparation checks exact requested length. A forged proxy sidecar claiming four frames over a two-frame MP4 is rejected using the actual encoded container, then regenerated.
- Render completion validates frame count, FPS, resolution and final-frame decoding. Summary frames are separate from analyzed source frames.
- Stage progress includes scope, elapsed time, available counts/ETA and a 30-second heartbeat. Run JSON records completion/failure/interruption and alignment/event coverage. Disk reserve checks stop rather than truncate. JSON publication is atomic; interrupted stages restart, while completed verified stages may be reused.
- Decode buffers are bounded/incremental; observations, identities and result tables still grow with duration. The disk reserve is a heuristic, not a guarantee of output size or bounded total RAM. Very long/high-resolution videos can remain slow and memory intensive. No long-video throughput benchmark or crash-resume within an unfinished stage is claimed.
- **133 backend tests passed**, including default full scope beyond the old 300-frame limit, short/foreign cache rejection, reference gaps, corrupt proxies, interruption and low-disk behavior. Synthetic fixtures verify software behavior only; they are not shot-accuracy evidence.
- Notebook JSON validated and every code cell compiled. Its 32-cell layout and 15 numbered stages remain. **62 protected files** matched their starting hashes, including teammate tracking/scoring code/configuration, working player identity/shooter association code, prior reference/review JSON and the original 1800-frame pipeline outputs.

## Evidence

Under [`outputs/integration/new_video_validation/`](../outputs/integration/new_video_validation/):

- `regression_1800_executed.ipynb`, `regression_1800_result.json`.
- `new_complete_executed.ipynb`, `new_complete_result.json` (initial single-anchor run).
- `new_calibrated_executed.ipynb`, `new_calibrated_result.json` (additional-anchor fallback).
- `full_preflight_executed.ipynb`, `full_preflight_result.json`.
- `clip_provenance.json`, `new_clip_manual_anchor_review.jpg`, `added_manual_anchors.json`.
- `tests.log`, `protected_hashes.json`, `final_integrity_checks.json`.

Each result JSON identifies the exact output directory and run manifest. Exports include the actual MP4, automatic/reviewed shot rows, player rows, alignment diagnostics and geometry reports. Existing source-video references, predictions and reviewed labels were preserved.
