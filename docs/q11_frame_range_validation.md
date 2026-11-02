# Q11 full-range scoring validation

Validated on 2 November 2026 using the actual `IMG_3111.MOV`, frames **0–1799**. The unchanged teammate pipeline produced **8 automatic events: 1 Made, 2 Missed, 5 Unknown**. Seven additional real attempts were detected beyond the old 300-frame limit. No events or outcomes were inserted by hand.

## Inputs and implementation

- Video: `C:/Users/limxi/Downloads/basketball_video/IMG_3111.MOV`, SHA256 `e6536106024e41e950b25d54ad737ac264a6bf1080473926fe9177c72c43647b`.
- Original resolution: 3840 × 2160; FPS: 30.00179424420002; full source: 44,311 frames. The tested prefix is 59.996 seconds, not the entire source file.
- Checkpoint: `notebooks/analytics/yolo11n.pt`; `basic_demo`, CPU; unchanged `configs/pipeline.json`, confidence 0.1, image size 1280. Existing ball crop recovery remains enabled with its original settings.
- Q11 now defaults to `SCORING_FRAME_COUNT = FRAME_COUNT`. Q4 remains player-only and is never accepted as scoring coverage.
- Both tracked and verified fixed-camera references are supported. Saved reference bounds are never extended automatically. A missing segment or failed template match stops scoring.
- `RUN_TEAM_ANALYSIS=True` reuses an exact compatible cache or performs inference. False now requires a complete compatible cache; it cannot fall back to Q3's shorter cache. `REUSE_SCORING_CACHE=False` forces inference when running is enabled.
- Cached results must match the requested frame count, contiguous observations, video/model hashes, config and relevant code/reference identity. The actual old 300-frame result was explicitly requested as an 1800-frame result and rejected with `Cached resolution, FPS or frame scope differs (partial/full caches are separate).`

Only Q11's markdown and code sources changed in the notebook. Its 32 cells and Q1–Q15 sequence are retained, and the user's earlier cell edits are preserved. Dependent Q12–Q15 displays were cleared to avoid showing stale results. Q11 now contains the verified full-range cached output. Restart the project `.venv` kernel after updating the Python modules, then rerun the notebook in order.

## Hoop verification

The two existing IMG_3111 references (one fixed, one tracked) both covered **0–299** and used the original rim box `[1291.8857, 748.3249, 1450.9714, 803.1472]`. They remain unchanged on disk. Extending the original tracked template failed at frame **54**, when the shot ball obscured the backboard texture. Source-frame inspection also showed camera movement, so extending the fixed box was inappropriate.

Two new **tracked** references use rigid hoop-support texture outside the relevant ball paths. The original rim annotation was retained; the frame-1500 anchor was transferred from verified tracking and visually checked against the source image. No floor homography was used for the elevated hoop.

| Inclusive segment | Anchor | Tracking rectangle, original pixels | Valid frames | Minimum match score | Minimum uniqueness margin |
|---|---:|---|---:|---:|---:|
| 0–1499 | 0 | `[850, 600, 1190, 930]` | 1500/1500 | 0.840530 | 0.180349 |
| 1500–1799 | 1500 | `[600, 800, 900, 1080]` | 300/300 | 0.994952 | 0.243674 |

All frames passed the existing 0.82 matching and 0.035 uniqueness thresholds and the existing geometry-continuity checks. The first segment's tracked position spans **12 pixels horizontally and 24 vertically**. The second has no measurable translation at the existing tracking resolution, but is still validated frame by frame. The segment-boundary displacement is zero to floating-point precision. No tracking threshold was relaxed.

Saved references:

- `outputs/integration/hoops/e6536106024e41e9/hoop_20261102T062608Z_e6230d6cba/hoop.json`
- `outputs/integration/hoops/e6536106024e41e9/hoop_20261102T062609Z_a18f544030/hoop.json`

The new references stop at **1799**. Increasing the selected range requires additional verified coverage; these results do not establish hoop validity later in the recording.

## Exact automatic events

The adapter decoded and inferred every selected frame, then called the original `pipeline.analyze_video()` with `max_frames=1800`. The original ball tracker, hoop tracker, attempt detector and geometric scorer executed over the full prefix. This first run had `reused=False` and took 943.355 seconds including notebook setup. Subsequent verified cache reuse was tested separately.

`start_frame` and `release_frame` are the teammate's estimates, not manually annotated release times. The trigger column is `geometric_start_frame`, when the above-rim candidate actually started.

| Shot ID | Estimated window | Automatic trigger | Automatic outcome | Pipeline reason |
|---|---|---:|---|---|
| IMG_3111_001 | 51–148 | 57 | Unknown | `timeout` |
| IMG_3111_002 | 293–436 | 345 | Unknown | `timeout` |
| IMG_3111_003 | 501–591 | 561 | Made | `downward_inside_crossing` |
| IMG_3111_004 | 693–730 | 702 | Missed | `downward_outside_crossing` |
| IMG_3111_005 | 838–988 | 897 | Unknown | `timeout` |
| IMG_3111_006 | 1140–1233 | 1142 | Unknown | `timeout` |
| IMG_3111_007 | 1363–1456 | 1365 | Unknown | `timeout` |
| IMG_3111_008 | 1606–1639 | 1608 | Missed | `downward_outside_crossing` |

Source overview frames sampled every 15 frames, detailed sequences every 5 frames, and overlays of the actual tracked ball at all eight triggers were inspected. The eight events correspond to eight visible attempts, with approximate release brackets **45–50, 325–330, 545–550, 690–695, 885–890, 1120–1125, 1340–1345 and 1590–1595**. These brackets are diagnostic visual observations, not new input labels or a formal ground-truth accuracy benchmark.

Thus seven additional real attempts were detected after frame 299. Event 002's estimated start is 293 because of the existing lookback logic; its actual detection trigger is 345. Counting only `start_frame >= 300` would incorrectly omit it from the newly detected attempts.

## Why five outcomes remain Unknown

No one of the eight visually inspected attempts is absent as an automatic event in this run. The remaining failure is resolving outcomes. Each Unknown event loses the observed ball across the rim crossing:

| Event | Missing ball frames at the crossing | Consecutive missing frames |
|---|---|---:|
| 001 | 71–94 | 24 |
| 002 | 351–379 | 29 |
| 005 | 914–920 | 7 |
| 006 | 1150–1156 | 7 |
| 007 | 1372–1388 | 17 |

Each gap exceeds the configured **six missing frames** allowed for interpolation. The ball is last observed above the rim and next observed below it, but the scorer does not invent a crossing over a longer gap. Subsequent ball observations keep the pending candidate alive until the existing 90-frame candidate timeout expires. Consequently the recorded reason is `timeout`, not a guessed Missed outcome. All five have null crossing coordinates.

Across the full range, full-frame YOLO detected a ball in **381/1800** frames. Existing crop recovery increased this to **1037/1800** frames; the original tracker accepted real observations in **864/1800** and supplied **311** bounded interpolated frames. The remaining **625** observation rows have no ball position. There were 6264 crop inference calls. Some candidates are rejected by the unchanged 45-pixel-per-frame association speed limit; the per-frame diagnostic trace identifies them. Full hoop coverage does not remove detector occlusion, rim/net confusion, or ball-track gaps.

Other limitations remain:

- The single automatic Made uses a crossing at frame **587.606976** interpolated between observations at 584 and 591; frames 585–590 are interpolated. A 2D crossing is a geometric prediction, not independent proof of passage through the 3D net. Rim-contact and depth ambiguity remain.
- Events 006–008 use partial descending arcs and have no estimated release frame. Other estimated releases can start early in the lookback window, affecting shooter association and chart location.
- Hoop localization retains the original manual rim annotation and a translation-only template model. Matching scores are consistency checks, not surveyed pixel-accuracy measurements. Cuts, zoom, changed perspective and occlusions can require new references.
- This is a verified single-video prefix run, not a general detector-accuracy evaluation or validation of the rest of the recording.

## Reviewed labels remain separate

The existing review store was not changed. In the selected range there is **one completed reviewed Made** (release 50, decision 98). The saved reviewed Missed (release 1807, decision 1842) is **outside 0–1799**. These labels do not contribute to the automatic totals above. Existing review links remain bound to their original prediction fingerprints; changed automatic event windows are not silently relinked.

Fresh-kernel execution with reviewed labels disabled returned exactly the same eight automatic predictions. Q11 prints completed, pending and out-of-scope review counts separately. No new Made/Missed review labels were created during this investigation.

## Verification and artifacts

**105 backend tests passed**, including new regressions for cache-only behavior, 300-versus-1800 reference coverage and a falsely enlarged metadata frame count with only 300 observations. Q1/Q2/Q3/Q11 executed in a fresh `.venv` Jupyter kernel; the full cache and cache-only mode passed, and disabling reviews preserved predictions. A diagnostic replay using the unchanged tracker and attempt-detector classes reproduced every automatic event field exactly. SHA256 checks confirm `pipeline.py`, `core.py`, `scoring.py`, `retry.py`, `hoop_recovery.py` and `configs/pipeline.json` are unchanged.

Actual prediction files, including the full observations and integrity manifest:

`outputs/integration/basic_runs/IMG_3111_20261102T062641Z_2b05d8088c/pipeline/`

Validation evidence is in `outputs/integration/q11_range_validation/`:

- `actual_run.json`, `audit_summary.json`, `visual_comparison.json`: exact run results and separate visual comparisons.
- `hoop_verification_summary.json`, `verified_references.json`, `candidate_tracks_v3.json`: reference geometry, coverage and per-frame matching evidence.
- `source_samples.jpg`, `hoop_tracking_review.jpg`, `final_segment_review.jpg`, `automatic_event_starts.jpg`, `automatic_made_review.jpg`, `attempt_detail_*.jpg`: actual source imagery used in review. The earlier `hoop_tracking_review.jpg` records the rejected final-segment candidate; `final_segment_review.jpg` and `candidate_tracks_v3.json` record its successful replacement.
- `attempt_gate_trace.json`, `frame_trace.json`: unchanged scorer evidence and tracker rejection diagnostics.
- `cache_regression.json`, `tests.log`, `Q11_executed.ipynb`: regression and fresh-kernel execution evidence.
- `notebook_before.ipynb`, `original_references.json`, `inputs.json`, `review_hashes.json`: preserved input state and provenance.

No front-end was built. No commit or push was performed.
