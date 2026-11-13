# Integration prototype validation records

Historical research evidence collected on 2026-11-14. Each section preserves its original source text except relative link destinations. Statements such as "current", frame defaults, dates and test counts belong to the stated experiment, not the latest backend. These records do not authorize new training or access to protected media.

Read the [current experiments summary](../../../docs/COURTVISION_EXPERIMENTS_AND_EVALUATION.md) first. Original bytes are recoverable from Git commit `053d288895796fdead861447fc42123babbbb6ef`; the [cleanup manifest](../../../docs/COURTVISION_DOCUMENTATION_CLEANUP_MANIFEST.csv) records source hashes and decisions.

<a id="full-range-scoring"></a>

Original source: `docs/q11_frame_range_validation.md`

<!-- BEGIN PRESERVED SOURCE: docs/q11_frame_range_validation.md -->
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

<!-- END PRESERVED SOURCE: docs/q11_frame_range_validation.md -->

---

<a id="shooter-identity"></a>

Original source: `docs/shooter_identity_validation.md`

<!-- BEGIN PRESERVED SOURCE: docs/shooter_identity_validation.md -->
# Shooter association and player identity validation

Validated on the actual **IMG_3111.MOV, frames 0–1799**, on 2 November 2026. Automatic mappings increased from **3/8 to 6/8**. The six accepted shooter identities and their observed floor contacts were checked against source images. Two uncertain events remain unassigned. No events, labels or coordinates were manually inserted into the automatic results.

The eight original events and outcomes remain unchanged: **1 Made, 2 Missed, 5 Unknown**. This work reused the integrity-checked full 1,800-frame inference from the [Q11 validation](Integration_Validation_Records.md#full-range-scoring), decoded the original frames for identity appearance, and reran association and projection. It did not claim a new detector inference run.

## Exact automatic diagnostic table

P1 is the foreground **blue-shirt player** and P2 the **red-shirt player** in this video. These are video-scoped track IDs, not names or identities across different videos. Coordinates are court metres, with the existing baseline-origin court convention. The trigger is the original `geometric_start_frame`; departure is the association estimate, not a manually annotated hand-release frame.

| Event | Original trigger | Outcome | Before | Shooter after | Estimated departure / location frame | Association evidence or reason | Mapped (x, y), m |
|---|---:|---|---|---|---|---|---|
| IMG_3111_001 | 57 | Unknown | Unassigned; only 1 qualifying tracked-ball frame | P1 | 51 / 50 | 6 observed support frames; ratio 1.00 | (10.307268, 2.289941) |
| IMG_3111_002 | 345 | Unknown | Mapped at 293, before release | P1 | 328 / 327 | 6 observed support frames; ratio 1.00 | (4.956237, 1.853581) |
| IMG_3111_003 | 561 | Made | Mapped at 501, before release | P1 | 548 / 547 | 4 observed support frames; ratio 1.00 | (4.833258, 2.589106) |
| IMG_3111_004 | 702 | Missed | Unassigned; only 1 qualifying tracked-ball frame | P2 | 695 / 694 | 6 observed support frames; ratio 1.00 | (10.513719, 1.853797) |
| IMG_3111_005 | 897 | Unknown | Mapped at 838, before release | P1 | 886 / 885 | 4 observed support frames; ratio 1.00 | (4.762091, 2.629969) |
| IMG_3111_006 | 1142 | Unknown | Partial arc rejected immediately | Unassigned | — | Only 2 qualifying departure observations (1122, 1123); at least 3 required | — |
| IMG_3111_007 | 1365 | Unknown | Partial arc rejected immediately | Unassigned | — | 9 missing observations between 1334 and 1344 hide departure | — |
| IMG_3111_008 | 1608 | Missed | Partial arc rejected immediately | P2 | 1590 / 1589 | 5 observed support frames; ratio 1.00 | (10.568717, 1.753492) |

The ratio measures agreement among qualifying observations; **1.00 is not 100% probability of correctness**. The CSV also includes identity match scores, exact evidence frames, original pipeline release estimates, flight-fit residuals, ground-contact reasons, and alignment provenance. Numerical precision above supports reproducibility, not centimetre-level accuracy.

The baseline's three accepted mappings do point to the blue-shirt shooter in the source frames. They are reasonable coarse locations, but they were selected while the player was holding/dribbling rather than releasing the ball. Their location frames were 34, 46 and 47 frames earlier than the revised floor observations. The before count is therefore **three correctly associated coarse locations**, not three verified exact release positions. The after count is **six source-checked shooter locations near departure**, including both P2 attempts. No manual review record contributes to either count.

## Why each stage failed or succeeded

**Shot detection:** All eight events already exist in `shots.json` and correspond to the eight previously inspected attempts. No event is added or removed here. An Unknown outcome means the scorer could not resolve Made/Miss; it is not an absent shot or a Homography failure. This investigation is not an exhaustive ground-truth detector-recall benchmark.

**Old shooter association:** It rebuilt local box tracks for each event and searched only around the scorer's estimated release. For 002, 003 and 005, those estimates were 293, 501 and 838, substantially earlier than the actual launch. For 001 and 004, the original ball track supplied only one qualifying observation in that narrow window; useful saved ball detections had been rejected by the unchanged speed gate. Events 006–008 were excluded immediately because `partial_arc=True`, without examining independent earlier release evidence. Labels like `local_2` were not persistent player identities.

**New shooter association:** `shooter_association.py` examines the bounded 60-frame lookback from the existing geometric trigger and avoids reusing a preceding event's window. It requires a uniquely supported persistent person, observed departure from that person's upper body, repeated nearby ball observations, and an observed flight consistent with that same event. Saved detector candidates are read only after their integrity hash is checked. The original tracked observations remain available; interpolated ball points do not count as observed evidence. Multiple competing ball candidates are withheld rather than assigned to the nearest desired player.

The release rule requires at least three unambiguous nearby observations with agreement at least 0.8. The upper-body distance is normalized by person height, with a competing-person margin of 0.15 height. The witnessed departure step may span at most six missing frames. A straight horizontal / quadratic vertical fit checks consistency of the *observed* subsequent flight, with residual below half a detected ball diameter. A bounded gap later in the flight can pass this fit; no missing positions are generated or supplied to the scorer. For 008, an eight-frame gap later in the flight passes the consistency check, while the departure itself has five directly observed nearby points.

**006 remains unassigned:** There are 16 missing ball observations from 1106 through 1121. The first reappearance at 1122 is already above the player's hands. Only 1122 and 1123 satisfy the nearby-departure evidence gate; at 1126 the ball is too far from the current upper-body box. Earlier possession contributes 14 proximity observations but does not substitute for the three required observations of departure. Source inspection suggests P1, but that visual interpretation is deliberately not inserted as an automatic assignment.

**007 remains unassigned:** The ball is near P1 at 1334, then absent from the detector evidence through 1343, and next observed away from the hands at 1344. Earlier possession gives 24 proximity observations, but the nine missing frames conceal the transition. The automatic shooter and coordinates stay null. The source images show the likely player; no manual assignment was used to force the result.

**Ground contact:** After association, the selected person's observed box bottoms must remain stable over the preceding eight-frame window. An actual pre-departure box supplies the coordinate, not a fitted or interpolated foot point. Missing or unstable feet receive the separate `ground_contact` failure stage. This is a temporal consistency check, not pose-based proof that the feet touch the floor.

**Homography:** The existing reviewed calibrations and dynamic LK/RANSAC alignment are unchanged. All **1,800/1,800** frames have valid alignments in this run. All six accepted contacts pass the existing in-court and projection-sensitivity checks. For the two unassigned shots, Homography is `not_attempted`, not failed. Consequently this run has **two shooter-association failures and zero ground-contact or Homography failures among the accepted associations**.

## Persistent player tracking

`player_identity.py` assigns boxes one-to-one using motion prediction, overlap, size consistency and a central-torso colour histogram from the actual video. Detection confidence/order never serves as the label. New identities require a confident birth (0.6) and three observations; established tracks accept detections above 0.25. Ambiguous matches remain unlabelled, IDs are never recycled, and missing detections do not create synthetic boxes. Tracks expire after a 15-frame absence rather than asserting uncertain reidentification.

- P1 has **1,789** identified observations across 0–1799. It is not detected/identified in frames **195–205**, then resumes the same identity after the short occlusion.
- P2 has **1,721** identified observations, continuously from **79–1799** after entering the image.
- Their positions in the raw detection list change **138 and 139 times**, respectively. The persistent IDs remain attached to the same visible players in the inspected source sequences.
- Background people also exist: P3/P4 receive 10/58 observations. They are not mistaken for either shooter in the accepted associations. Low-confidence/background and ambiguous duplicate detections remain visible as `?` rather than stealing P1/P2 labels.

Identity caches bind to the video, complete input observation content, options and tracker code hash. They live separately under `outputs/integration/player_identities/`. Raw inference output is never overwritten. Q4, Q5, Q10, Q12, the court renderer and exported player records now use the same persistent IDs; `player_index` remains an explicitly frame-local diagnostic index.

## Notebook, tests and reproducibility

The notebook retains **32 cells and Q1–Q15**. Its default selected prefix is now explicitly 1,800 frames for this investigation. Q11 retains the exact-range cache checks from the earlier fix. Q12 prints all eight automatic rows and separate review rows and writes `automatic_shot_diagnostics.csv` plus `associations.json`. Q14/Q15 retain the existing standard video/CSV export workflow. Restart the project `.venv` kernel and run from Q1 after updating the modules.

**119 backend tests passed.** Added regressions cover detection-order changes, short occlusion, expired identities, ambiguous crossings, low-confidence births, early release estimates, partial arcs with independent release evidence, held/interpolated balls, hidden releases, competing people, unstable feet, stage-specific mapping failure, and corrupt detector sidecars. Old stationary/abrupt synthetic trajectories no longer imply a valid release; positive association fixtures now include actual observed ascent/departure. These are software tests, not real-video accuracy measurements.

Q1–Q13 executed in a fresh `.venv` Jupyter kernel and reproduced **1,800 frames, eight unchanged automatic events and six automatic mappings**. The verified Q12 table is saved in the main notebook. SHA256 checks preserve `pipeline.py`, `core.py`, `scoring.py`, `retry.py`, `hoop_recovery.py`, `configs/pipeline.json`, the full-range `shots.json`/`observations.json`, and every existing review document.

Evidence under `outputs/integration/shooter_identity_validation/`:

- `automatic_shot_diagnostics.csv`, `after_associations.json`, `after_mapped.json`, `validation_summary.json`: exact outputs and stage counts.
- `baseline_associations.json`, `baseline_mapped.json`, `baseline_locations.jpg`: saved pre-change comparison, including source-checked original locations.
- `tracked_observations.json`, `player_identities.csv`, `identity_samples.jpg`: complete identity observations and sampled source overlays.
- `event_001_evidence.jpg` through `event_008_evidence.jpg`: actual release/ground-contact evidence; green marks are observed ball detections, magenta marks are selected floor points.
- `release_observations.json`: exact saved-detector/observed-track provenance used only for association.
- `Q1_to_Q13_executed.ipynb`, `tests.log`, `protected_hashes.json`: execution and preservation evidence.
- `validate_actual.py` and `verify_notebook.py`: repeatable local validation scripts. Run the former with `--tables-only` to skip regenerating source-image sheets.

## Remaining limitations

Two events remain intentionally unlocated. The five Unknown Made/Miss outcomes, including 006/007, are unchanged. The automatic Made still relies on the original scorer's interpolated crossing; improved association does not verify the outcome.

Appearance plus motion is not a learned reidentification system. Similar clothing, longer occlusions, exits, cuts, abrupt motion or major scale changes can leave identities unresolved or start new IDs. The inspected single-video result does not establish a zero-switch rate for other scenes. Identity confirmation uses a few later frames, consistent with this precomputed notebook workflow.

The departure estimate is based on observed ball/box separation, not hand keypoints. The fitted image trajectory is a conservative consistency heuristic and can reject real shots with occlusion, perspective curvature or sparse observations. It never changes the teammate's tracking, shot detection or scoring rules. Box bottoms, tiptoe posture and small jumps remain approximate floor-contact measurements. The calibrated court is also approximate; no surveyed metric accuracy is claimed.

No front-end was built, no new manual outcome/shooter labels were saved, and no commit or push was performed.

<!-- END PRESERVED SOURCE: docs/shooter_identity_validation.md -->

---

<a id="new-video-workflow"></a>

Original source: `docs/new_video_workflow_validation.md`

<!-- BEGIN PRESERVED SOURCE: docs/new_video_workflow_validation.md -->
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

The regression reused the verified existing 1800-frame prediction cache. It preserved the eight automatic predictions and associated identities `[P1, P1, P1, P2, P1, null, null, P2]`. Events 006/007 remain excluded for insufficient observed release/departure evidence. The six mapped shots and both P2 attempts are preserved. See [the existing identity report](Integration_Validation_Records.md#shooter-identity) for their per-event diagnostic table.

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

Under [`outputs/integration/new_video_validation/`](../../../outputs/integration/new_video_validation):

- `regression_1800_executed.ipynb`, `regression_1800_result.json`.
- `new_complete_executed.ipynb`, `new_complete_result.json` (initial single-anchor run).
- `new_calibrated_executed.ipynb`, `new_calibrated_result.json` (additional-anchor fallback).
- `full_preflight_executed.ipynb`, `full_preflight_result.json`.
- `clip_provenance.json`, `new_clip_manual_anchor_review.jpg`, `added_manual_anchors.json`.
- `tests.log`, `protected_hashes.json`, `final_integrity_checks.json`.

Each result JSON identifies the exact output directory and run manifest. Exports include the actual MP4, automatic/reviewed shot rows, player rows, alignment diagnostics and geometry reports. Existing source-video references, predictions and reviewed labels were preserved.

<!-- END PRESERVED SOURCE: docs/new_video_workflow_validation.md -->

---

<a id="video-file-management"></a>

Original source: `docs/video_file_management.md`

<!-- BEGIN PRESERVED SOURCE: docs/video_file_management.md -->
# Video file management

Notebook navigation was updated on 2026-11-14. Historical changed-file lists and validation paths below retain their original names; use the [rename manifest](../../../docs/COURTVISION_NOTEBOOK_RENAME_MANIFEST.csv) and [numbered index](../../../notebooks/README.md) for current canonical paths.

## Add and select a video

1. Copy your basketball video into **`data/videos/`** inside this checkout. Keep a distinct filename for each recording.
2. Open `notebooks/integration/11_Video_to_2D_Shot_Chart_Prototype.ipynb` and run Q1.
3. In Q2, set **only the filename**:

   ```python
   VIDEO_NAME = "video_test_5.mp4"
   ```

4. Leave `MAX_TEST_FRAMES=None` for the entire file. A positive value explicitly selects a development prefix. Rerun from Q2 when changing the selection; restart the kernel after changing Python modules.
5. Q3 reports matching court/hoop readiness. Continue through Q4-Q6: player detection, identity and pixel foot positions do not require references. Create/review references in Q7-Q8 before Q9-Q10 court mapping and Q11 Basic shot analysis. File selection does not initialize physical court geometry automatically. See [stage prerequisite validation](Integration_Validation_Records.md#stage-prerequisites) for the corrected dependency boundaries.

The remaining cells consume the same `VideoInfo` and selected frame count. You do not edit paths in player detection, identity tracking, alignment, association, scoring or rendering modules. Ground Truth CSV files are not needed for this workflow. The standalone diagnostic/annotation/legacy analytics tools have independent selections; they are not prerequisites for running the main notebook.

## Shared resolver and compatibility

`courtvision/video_paths.py` supplies:

- `get_project_root()`: this checkout's root, derived from the module location rather than the working directory.
- `video_directory()`: `<project root>/data/videos`.
- `available_videos()`: supported files immediately inside that folder, sorted by name.
- `resolve_video_path(value)`: a validated absolute path, with helpful missing-file errors listing available filenames.

Bare filenames always resolve in `data/videos/`. An explicit project-relative path such as `data/court_mapping/IMG_3110.MOV` still addresses that exact legacy dataset file. Absolute paths remain supported for existing callers. Relative paths cannot escape the checkout; use an explicit absolute path for an external file. There is no fallback to Downloads, `videos/`, the current working directory or another file with the same basename. Videos are never discovered by guessing a recording from its name.

`shot_chart.inspect_video()` uses this resolver before the existing metadata/first-frame/SHA256 checks. Existing lower-level pipeline APIs continue accepting resolved paths; their tracking/scoring implementations and cache validation rules are unchanged. Historical dataset and training loaders still use their explicit manifests rather than redirecting dataset entries into the test-video folder.

Accepted suffixes are case-insensitive: `.mp4`, `.mov`, `.avi`, `.mkv`, `.m4v`, `.webm`, `.wmv`, `.mpg`, `.mpeg`, `.mpe`, `.m1v`, `.m2v`, `.ts`, `.mts`, `.m2ts`. Actual support depends on OpenCV's decoder and valid metadata, not the filename extension alone. MPEG program/transport streams receive a sequential frame-count check before selection; this adds a full read pass with progress messages and bounded image memory. If their container count differs from the decodable count, selection stops with instructions to remux/convert to indexed MP4/MOV. This avoids accepting an estimated shorter count as a complete video without changing the teammate pipeline.

Calibration, hoop references and automatic predictions remain bound to video content SHA256, resolution, FPS and frame scope. Copying the same bytes to the central folder preserves that identity. Replacing a file with another recording under the same name does not make its old references valid. Some caches also include the path and will conservatively recompute after relocation. Raw detection-cache replay retains its original stricter path checks; it is not automatically rewritten or migrated.

## Files changed

| File | Change |
|---|---|
| `courtvision/video_paths.py` | New dependency-free shared root, discovery, suffix and resolution utilities |
| `courtvision/shot_chart.py` | Route video inspection through the resolver; reject inconsistent MPEG frame counts before selecting a range; retain the `VIDEO_SUFFIXES` import for existing callers |
| `notebooks/integration/CourtVision_Video_to_2D_Shot_Chart.ipynb` | Q2 `VIDEO_NAME`, available-file list and shared resolution; preserve metadata/full-video defaults and Q1-Q15 |
| `notebooks/integration/CourtVision_Integration_Diagnostics.ipynb` | Replace the Downloads path with filename selection through the same utility |
| `notebooks/analytics/CourtVision_Player_Court_Tracking.ipynb` | Use shared resolution for explicit legacy input and general video selection; replace the file-picker selection with a filename; reuse `inspect_video()` metadata; save/check content identity for new manual calibrations |
| `shotannotation.py` | Resolve its independently selected annotation filenames through the shared utility; retain annotation behavior and label destination |
| `.gitignore` | Ignore central-folder contents except `.gitkeep`, additional video formats and generated run/cache folders; preserve existing output rules |
| `data/videos/.gitkeep` | Keep the central folder in Git without committing media |
| `tests/test_video_paths.py` | 17 resolution, decode, identity, scope and notebook-contract tests |
| `README.md` | Short copy/select instructions and workflow link |
| `notebooks/integration/README.md` | Updated Q2 instructions, supported path behavior and format limitations |
| `docs/video_file_management.md` | These instructions, repository audit and exact validation results |

An ignored, byte-identical **4,715,821,656-byte** copy of `IMG_3111.MOV` was added to `data/videos/`; the original recording remains untouched. Its SHA256 is `e6536106024e41e950b25d54ad737ac264a6bf1080473926fe9177c72c43647b`. Existing video files were neither deleted nor overwritten. Current notebook copies were backed up before edits under `outputs/integration/video_paths_validation/`. The integration notebooks' stale outputs were cleared; executed validation copies are stored separately. Unrelated legacy teaching-cell outputs were retained.

## Repository audit boundaries

The audit covered Python modules, scripts, notebook code cells, configurations and current usage documentation. Both active integration Downloads paths were removed. General video selection in the player-tracking notebook and the standalone annotation entry point now use the same resolver.

The following were deliberately preserved:

- `notebooks/archive/**`: historical experiments, their old paths and saved outputs are evidence, not the new-video entry point.
- `06_Shooting_Analytics_and_Court_Calibration.ipynb` and the original IMG_3110 teaching section of `07_Player_to_Court_Mapping.ipynb`: specific calibration-image/annotation examples tied to `data/court_mapping`, not interchangeable new-video runs. The latter's general MVP3 section now rejects old calibration metadata lacking content identity and directs the user to recalibrate.
- Basketball51/Colab training manifests, dataset preparation/validation scripts and `video_classifier.py`: explicit curated dataset paths remain unchanged. No dataset was moved into `data/videos/`.
- `scripts/verify_hoop_recovery.py`: replays fingerprinted historical runs from their saved metadata; it must not substitute a similarly named new recording.
- Existing saved references, review labels, prediction caches and historical validation reports: no paths or fingerprints were rewritten.
- Teammate `pipeline.py`, `core.py`, `scoring.py`, `retry.py`, `hoop_recovery.py`, the Basic adapter, camera alignment, player identity/shooter association code and scoring configuration: unchanged.

Git ignores all contents of `data/videos/` except `.gitkeep`. The `.ts` suffix is also used for TypeScript, so extra transport-stream ignore rules are scoped to media/data folders rather than excluding unrelated source code globally. Existing large `outputs/` and cache exclusions remain in place. No files were staged, committed or pushed.

## Validation on 2026-11-02

The validation below records the earlier path-centralization change. Its Q4 preflight stop was subsequently corrected: missing references now block only mapping/Basic scoring, as detailed in the [stage prerequisite report](Integration_Validation_Records.md#stage-prerequisites). The earlier missing-file result for `video_test_5.mp4` is historical; that file was added locally for the later validation.

**150 automated tests passed**, including the existing 133 tests and 17 new tests. The new cases cover root/notebook working directories, actual module-derived root, valid/missing/unsupported files, supported and uppercase suffixes, sorted discovery, nonexistent folders, explicit legacy/absolute paths, no same-name fallback, actual AVI metadata/full scope, decoder failure, inaccurate MPEG counts, video-copy identity, foreign-reference rejection and the notebook's single selection/15-stage contract.

Fresh-kernel notebook results:

| Run | Exact result |
|---|---|
| Main notebook Q1-Q3 plus Q4 preflight, project-root working directory | Resolves `data/videos/IMG_3111.MOV`; default selects all **44,311 frames**, 3840x2160, 30.0017942442 FPS. Short caches rejected. Stops before inference for missing court coverage **1851-44310** and hoop coverage **1800-44310** |
| Main notebook Q1-Q15, `notebooks/integration` working directory, explicit 1800-frame test | **1800 analyzed frames**, **8 automatic events**, **1 Made / 2 Missed / 5 Unknown**, **6/8 mappings**, **1800 valid alignments**. Reuses the verified automatic predictions. Shooter IDs remain `[P1,P1,P1,P2,P1,null,null,P2]`; coordinates match the prior validated output within **1e-6 metres** |
| Same 1800-frame run, rendering | **1950 encoded frames**: 1800 source plus 150 static summary. Container count/FPS/resolution and final-frame decoding verified |
| Main notebook selection of `video_test_5.mp4` | Not found in the project or searched Downloads tree. Q2 produced the canonical folder instructions and `Available videos: IMG_3111.MOV`; it did not substitute that recording. No analysis of `video_test_5.mp4` is claimed |
| Standalone integration diagnostics | All four code cells passed in a fresh kernel from `notebooks/integration`, using the centralized recording and matching verified predictions |
| Legacy analytics general selection/loading | Native metadata resolved from the central copy; old calibration metadata without a content fingerprint was rejected with setup instructions |

Real encoded format fixtures (software I/O checks, not basketball accuracy evidence): AVI, MP4 and MOV each decoded with **25 frames, 25 FPS, 160x120**. MPEG-1 `.mpeg` reported 23 frames while 25 decoded; MPEG-2 `.mpg` reported 21 while 25 decoded. Both now fail explicitly before a shortened range can be selected. Extension resolution is tested for every accepted suffix; successful real-file decoding of every codec/container combination is not claimed.

All three edited notebooks validate as notebook JSON and their code cells compile. The main notebook remains **32 cells with 15 numbered stages**. **65 protected source/reference/cache files** match their pre-edit hashes; five saved hoop-reference files also match the prior validation's recorded hashes. Git ignore checks cover 18 media/output/cache paths and verify that `.gitkeep` remains trackable.

The full 44,311-frame recording was not reanalyzed: it still needs reviewed reference coverage. New-video automatic court initialization remains unavailable; Basic hoop localization still requires a reviewed initial rim/template. Path centralization does not relax these requirements or improve uncertain shot detection/association outcomes. The annotation tool and legacy interactive calibration cells were not run interactively; no human labels or calibration datasets were changed.

Evidence is under [`outputs/integration/video_paths_validation/`](../../../outputs/integration/video_paths_validation): `tests.log`, `migration.json`, `protected_hashes.json`, `integrity.json`, `actual_format_decoding.json`, and `*_executed.ipynb` / `*_result.json`. The regression result identifies its exact MP4/export directory and run manifest.

<!-- END PRESERVED SOURCE: docs/video_file_management.md -->

---

<a id="stage-prerequisites"></a>

Original source: `docs/stage_prerequisites_validation.md`

<!-- BEGIN PRESERVED SOURCE: docs/stage_prerequisites_validation.md -->
# Stage-specific reference prerequisites

Notebook navigation was updated on 2026-11-14. Historical changed-file lists and validation paths below retain their original names; use the [rename manifest](../../../docs/COURTVISION_NOTEBOOK_RENAME_MANIFEST.csv) and [numbered index](../../../notebooks/README.md) for current canonical paths.

Validated on 2026-11-02 using the actual local `video_test_5.mp4` and the existing IMG_3111 regression. The main notebook retains its 32 cells and 15 numbered steps. The selected `VIDEO_NAME = "video_test_5.mp4"` and `MAX_TEST_FRAMES=None` were preserved.

## Fix and first-time workflow

Q4 incorrectly called the combined `workflow.require_references()` check before YOLO inference. That coupled player detection to unrelated court/hoop setup. The corrected dependencies are:

| Cells | Operation | Reference prerequisite |
|---|---|---|
| Q1-Q3 | Imports, video selection, model loading and readiness report | None; Q3 reports missing/invalid downstream references as advice |
| Q4 | Player detection and persistent identity tracking | None |
| Q5 | Bounding-box bottom-center positions in native image pixels | Q4 observations only; no court/hoop references |
| Q6 | Draw the canonical court model | None |
| Q7-Q8 | Enter, preview, validate and save references | No previously saved references needed; new references require explicit review |
| Q9 | Dynamic homography/alignment | Matching reviewed court anchors covering the selected range |
| Q10 | Player-to-court mapping | The same court checks plus complete Q9 output from the current anchors |
| Q11 Basic mode | Original ball/shot detection and Made/Miss scoring | Matching confirmed hoop references covering the selected range; court calibration is independent |
| Q12-Q15 | Associate/map shots, chart and render | Completed observations, scoring and mapping from the preceding stages |

For a new video, run Q1-Q6 first. Q7 shows the native reference frame and instructions when court points have not been entered; it no longer raises merely because the video lacks a saved anchor. Q8 leaves missing setup visibly incomplete instead of inventing a matrix. Enter court points plus independent checks for Q9-Q10, and a rim/support-template reference for Q11 Basic mode. Preview in Q7 and explicitly confirm in Q8. Court and hoop references can be prepared independently: hoop-only saving works even while court calibration is missing.

Restart the kernel after the module changes, then run from Q1. Completed player/identity caches from the validation can be reused. Once references are reviewed, rerun Q7-Q8 and continue to the stages whose prerequisites are complete; there is no need to repeat inference simply because references were added.

## Strict checks retained

`video_workflow.py` now exposes `require_court_references()`, `require_hoop_references()` and `require_alignments()`.

- Q9/Q10 validate the actual in-memory court anchors, including content identity, native resolution, FPS, frame bounds, confirmation and passing independent geometry checks. A pending/unreviewed candidate cannot be approved by finding some different saved anchor. Missing range coverage stops these stages.
- Q10 requires every selected frame to have a Q9 record. Valid records must refer to the current anchors and their covered bounds. Explicit failed alignment records remain unmapped; they are not filled with invented homographies.
- Q11 Basic mode delegates to the original strict hoop selector. Missing, foreign or incomplete references stop before the analysis adapter runs. Existing template-tracking checks and cache provenance remain unchanged.
- Q3/Q8 use advisory readiness (`strict=False`) so a reference error can be reported without blocking unrelated player detection. This does not disable the strict checks at Q9-Q11. The combined `require_references()` API remains available for callers that need all prerequisites together, but Q4 no longer invokes it.
- Every stage retains the same selected video/frame range. Q5 additionally verifies complete ordered identity observations. Q9 clears old alignments before a rerun so a failed setup check cannot leave old alignment results active.

No teammate tracking/scoring thresholds, detection settings, identity association rules or shooter-association rules changed. No ground-truth labels or manual outcomes were used to fill automatic events.

## Actual new-video results

Source: `data/videos/video_test_5.mp4`; SHA256 `33c8337dca309217b8ec3608ed5baa4a204a13e1a9c0f7edbfa8612fb14ae3e5`.

Metadata: **3378 frames**, **29.9700299700 FPS**, **960x540**, **112.7126 seconds**. No court or hoop references were present before or after this validation.

The actual Q1-Q8 cells executed in a fresh kernel from the notebook directory, with `MAX_TEST_FRAMES=None`:

| Measurement | Result |
|---|---:|
| Selected/processed source frames | **3378 / 3378**, frames 0-3377 |
| Identity observation frames | **3378** |
| Frames with at least one detected person | **3376** |
| Detected person boxes | **3385** |
| Native-pixel foot-position rows | **3385** |
| Boxes assigned an identity ID | **3374** |
| Boxes with unresolved identity | **11** |
| Distinct emitted track IDs | **26**, P1-P26 |

These are observed detector/tracker outputs, not ground-truth accuracy. The 26 track IDs are **not a verified count of distinct people** or a guarantee of stable real-world identities on this new clip. The existing identity logic was preserved; this change tests its ability to run without calibration, not its identity accuracy on a new scene.

Player inference ran fresh using the existing COCO `yolo11n.pt` configuration, taking about 233.5 seconds on the configured CPU; identity processing took about 3.0 seconds in this run. Frame count was not reduced. Q7-Q8 displayed setup instructions without creating references.

The actual Q9, Q10 and Q11 cells were then invoked individually and their expected setup errors captured:

- **Q9:** blocked before alignment; court gaps **0-3377**.
- **Q10:** blocked before player mapping; court gaps **0-3377**.
- **Q11 Basic:** blocked before shot analysis; no confirmed hoop reference covers frame 0, and saved hoop coverage is missing for the entire range.

No automatic scoring, shooter association, 2D mapping or rendered chart/video was produced for this new clip. Its shot-event count is **not evaluated**, not zero. `analysis` stayed `None`, alignments stayed empty, and no court/hoop references were fabricated. The run manifest records the completed player stages and the three deliberately attempted downstream setup failures separately.

## Existing calibrated-video regression

Actual `IMG_3111.MOV` frames **0-1799**, using an explicit 1800-frame override only in the executed validation copy, completed Q1-Q15 in a fresh kernel:

- **1800** player observations, identity frames, valid alignments, analyzed frames and rendered source frames.
- **8 automatic events:** **1 Made / 2 Missed / 5 Unknown**.
- **6/8 successful automatic mappings**; shooter IDs remain `[P1, P1, P1, P2, P1, null, null, P2]`.
- Mapped coordinates match the preceding validated output within **1e-6 metres**. Events 006/007 remain unresolved; no association was forced.
- Verified original scoring predictions were reused; no scoring rules or outcomes changed.
- **1950 encoded frames:** 1800 source frames plus the existing 150-frame static summary. Container frame count, FPS, resolution and final-frame decoding were verified.

This regression covers the established 1800-frame range, not the entire 44,311-frame IMG_3111 recording. For that full recording, Q4-Q5 can now run independently; court references after frame 1850 and hoop references after frame 1799 still need setup before the relevant downstream stages.

## Tests, files and evidence

**159 automated tests passed**: the existing 150 plus nine additional prerequisite regressions. New tests cover independent court/hoop gates; missing range coverage; foreign, pending and invalid court geometry; advisory handling of invalid references; Q10 alignment provenance; actual Q4/Q5 code without reference inputs; actual downstream cell rejection before processing; and Q7/Q8 hoop-only save flow using a controlled temporary fixture. Fixture confirmation is software-contract evidence, not real-video calibration evidence.

Notebook JSON validates and every code cell compiles. **73 protected source/configuration/reference/cache files** match their starting hashes, including the original player identity, shooter association, mapping, rendering and teammate tracking/scoring implementations. Prior notebook outputs were backed up; stale outputs in the editable notebook were cleared.

Files changed for this fix:

- `courtvision/video_workflow.py`
- `notebooks/integration/CourtVision_Video_to_2D_Shot_Chart.ipynb`
- `tests/test_video_workflow.py`
- `README.md`
- `notebooks/integration/README.md`
- `docs/video_file_management.md`
- `docs/stage_prerequisites_validation.md`

Evidence is under [`outputs/integration/stage_prerequisites_validation/`](../../../outputs/integration/stage_prerequisites_validation): `new_video_executed.ipynb`, `new_video_result.json`, `regression_executed.ipynb`, `regression_result.json`, `tests.log`, `integrity.json`, `protected_hashes.json` and the original notebook backup. Result JSON files identify the exact run manifests and regression export directory.

Court geometry still needs manual review; Basic mode still needs a reviewed hoop/template. Camera drift, cuts, ambiguous identities and weak ball/release evidence retain their existing limitations. No frontend, commit or push was added.

<!-- END PRESERVED SOURCE: docs/stage_prerequisites_validation.md -->

---

<a id="prototype-guide-before-cleanup"></a>

Original source: `notebooks/integration/README.md`

<!-- BEGIN PRESERVED SOURCE: notebooks/integration/README.md -->
# CourtVision: cell-by-cell computer vision demo

This is the earlier integration prototype (reading steps 10-11). See the [numbered research journey](../../../notebooks/README.md) and [current backend walkthrough](../../../notebooks/backend/13_CourtVision_Backend_Integration_Walkthrough.ipynb) for step 13.

Open `11_Video_to_2D_Shot_Chart_Prototype.ipynb` and run its 15 numbered Python cells. There are no dashboard widgets, browser viewer, upload controls or session objects. The MP4 uses ordinary `IPython.display.Video` playback.

## Run in VS Code

1. Open the repository and select `.venv\Scripts\python.exe` as the notebook kernel. If needed, install the existing `requirements.txt`; `ipywidgets` is no longer required. No notebook cell installs packages or trains a model.
2. Restart the kernel and run Q1.
3. Copy your basketball video into the project's `data/videos/` folder. In Q2, set only `VIDEO_NAME`, for example `VIDEO_NAME = "video_test_5.mp4"`. `VIDEO_PATH` is resolved automatically from the actual project root; Q2 lists available files and missing-file errors show that list. The default is `IMG_3111.MOV`. Metadata supplies FPS, native resolution and total frame count. `MAX_TEST_FRAMES=None` selects the **entire video**; use a positive integer only for an explicit development prefix. Do not set independent limits in later cells. All processing begins at original frame 0.
4. Run Q3-Q6 in order. Q3 loads the model and reports reference readiness as advice. **Q4 player detection/identity and Q5 native-pixel foot positions run without any court calibration or hoop references.** Q6 draws the court model. Change `MODEL_PATH` and `DETECTOR_MODE` in Q3 for a compatible existing checkpoint. This is inference, not training. Ground Truth CSV files are not required.
5. Use Q7-Q8 for setup when needed. With no saved court anchor and no entered points, Q7 shows the native frame and instructions; Q8 reports the missing setup without inventing references. Enter/review A/B/C/D points and independent geometry checks for Q9-Q10; enter/review a rim/support template for Q11 Basic mode. Court and hoop setup are independent, so either can be saved first. Exact video identity, resolution, FPS and frame bounds are checked. Old calibration files remain on disk but are excluded unless they have independent geometric evidence.
6. Run Q9-Q10 after court setup. Both cells enforce reviewed court geometry for the entire selected range; Q10 also requires Q9 output from the current anchors. Hoops are not required for these cells. Inspect dynamic camera alignment, failure ranges, sample player projections and coverage. Individual tracking failures stay unmapped. Coverage means at least one accepted player observation per source frame, not geometric accuracy or complete detection of every player.
7. Run Q11-Q13 to analyze the selected prefix with the unchanged team pipeline, associate the shooter, optionally import reviewed outcomes and display the cumulative chart. `SCORING_FRAME_COUNT` defaults to `FRAME_COUNT`; Q4's player-only observations cannot substitute for scoring. `RUN_TEAM_ANALYSIS=True` reuses an exact compatible cache or runs inference. False permits cache reuse only and raises if no complete matching result exists. Basic Mode selects saved tracked or verified fixed-camera hoop references covering every scoring frame; Custom Mode needs the teammate's ball/hoop/player checkpoint. Reference bounds are never automatically extended. Actual frame count, automatic event count and Made/Missed/Unknown counts are printed separately from reviews.
8. Run Q14-Q15 to render the same selected source range and inspect the PNG/CSV/JSON paths. Large MP4s are linked externally; smaller files use ordinary inline playback. A five-second summary is counted separately. For full processing after a test, restore `MAX_TEST_FRAMES=None` and rerun from Q2. IMG_3111 contains 44,311 frames, but current court references cover only 0-1850 and tracked hoop references only 0-1799. Q3 reports these gaps; Q4-Q5 can still process the full video. Missing court coverage blocks Q9-Q10 and missing hoop coverage blocks Q11 Basic mode. Reference bounds and frame counts are never silently changed. After updating Python modules, restart the kernel and run from Q1.

Each stage prints its selected scope, progress/elapsed time and completion or failure. A run manifest under `outputs/integration/workflow_runs/` binds the video hash and exact frame count. Completed compatible caches may be reused; interrupted stages restart. A working-disk reserve is checked before stages, frame decoding is incremental, and observation tables still grow with duration. The reserve is not an output-size or RAM guarantee. Decode/storage failures stop the run; unfinished or short outputs cannot be published as complete.

Video selection uses `courtvision.video_paths.resolve_video_path()`. Bare filenames always select `data/videos/`; explicit project-relative and absolute paths remain available to existing Python callers. It never searches Downloads or substitutes a same-named recording elsewhere. MOV/MP4/AVI/MKV and supported MPEG-family formats are accepted case-insensitively, subject to decoder and metadata validation. MPEG program/transport streams get an additional frame-count scan; inconsistent counts require remuxing/conversion to indexed MP4/MOV. See [video management and validation](Integration_Validation_Records.md#video-file-management) for compatibility details and exact tests. The standalone diagnostics notebook has its own filename selection but is not needed to run the main notebook.

## Notebook sections

| Cell | Visible result |
|---|---|
| Q1 | Imports, project paths and required-file checks |
| Q2 | Video metadata and original-resolution sample frames |
| Q3 | Loaded checkpoint, player classes and compatible saved analysis |
| Q4 | Real player detection boxes and persistent video-scoped IDs |
| Q5 | Bottom-center coordinates and source-frame foot dots |
| Q6 | Original 15 m by 14 m court with coordinate axes and A/B/C/D |
| Q7 | Saved/new calibration, optional CVAT mask guide, point correspondences |
| Q8 | Homography matrix, fitted-corner error, independent checks and back-projected lines |
| Q9 | Dynamic alignment, early/middle/late overlays and failed ranges |
| Q10 | Mapped players, side-by-side comparisons and coverage |
| Q11 | Team shot events and separately identified reviewed records |
| Q12 | Release/shooter evidence, stage-specific failures and mapped shooting coordinates |
| Q13 | Cumulative Made/Missed/Unknown chart with A/R attribution |
| Q14 | Silent synchronized MP4 and standard inline video player |
| Q15 | Mapped player/shot CSVs, images, diagnostics and output paths |

## Calibrate a new video

Use the actual basketball paint corners in Q7: A = canonical left baseline, B = left free-throw, C = right free-throw, D = right baseline. Image coordinates are native pixels, top-left origin; court coordinates are metres, baseline y=0. Screen-left is not necessarily court-left. Do not mix multi-sport line colours or use a matrix from another timestamp/view.

Set `NEW_IMAGE_POINTS` to four `[x, y]` pairs, `REFERENCE_FRAME` inside the selected segment, and `NEW_COURT_CHECKS` to at least three independently observed court marks on two features. Arc checks accept `kind="free_throw_arc"`, `"three_point_arc"` or `"no_charge_arc"` with `image_xy=[x,y]`; point checks also need `court_xy=[x,y]`. These must not be the four fitted corners. Optional `CVAT_MASK_PATH` accepts the original mask PNG or a ZIP with one SegmentationClass PNG; set `CVAT_REFERENCE_FRAME` to its actual frame. Multiple masks require explicitly selecting the correct PNG. No image mask is silently treated as a calibration.

Run Q7-Q8 to preview, then set `CONFIRM_NEW_CALIBRATION=True` at the top of Q8 and rerun Q8 only after visually confirming the physical lines and court orientation. Failed independent checks stop mapping. The 0.6 m limit is a coarse annotation/model-consistency gate, not a measured player-location accuracy bound. Saved anchors bind to video content, FPS, resolution and frame scope. To add more anchors, repeat with new actual reference frames, save each reviewed result, then set `NEW_IMAGE_POINTS=None` to reload them together.

The default `REFERENCE_FRAME=0`, `COURT_SEGMENT_START=0`, `COURT_SEGMENT_END=None` initialize dynamic alignment over the selected range. They do not certify a fixed camera. There is no reliable automatic court-landmark initialization in this project. Camera cuts, drift and hidden landmarks may require additional reviewed anchors/segments. Only the existing one-half-court coordinate model is supported; a full game alternating between two baskets needs additional mapping design.

In Basic mode, also set `NEW_HOOP_RIM_BOX` to a tight native-pixel rim rectangle and `NEW_HOOP_TRACKING_BOX` to textured rigid support, avoiding the ball. `HOOP_REFERENCE_FRAME=0` and the selected segment are defaults; use other frames/bounds when needed. Inspect Q7's overlay, set `CONFIRM_NEW_HOOP_REFERENCE=True` in Q8, then save. The fallback always uses tracked mode. Set both new inputs back to `None` after saving. Template loss stops scoring and requires a new reviewed reference. The COCO model has no hoop class; Custom mode can initialize from a compatible ball/hoop/player checkpoint, but its reliability on an unseen scene is not established by this validation.

The existing bidirectional LK/RANSAC implementation and its drift/cut rejection thresholds are preserved. Failed alignment remains unmapped. Foot locations use the original bounding-box bottom-center convention; jumping, occlusion, duplicate boxes and image-edge truncation remain limitations. Excluded detections and reasons are exported, not replaced with fabricated positions.

## Reviewed outcomes and exports

`USE_REVIEWED_LABELS=True` explicitly loads separately saved, video-bound reviews. Set it False for automatic results only; or set `REVIEW_JSON_PATH` to a compatible review document. A = automatic model prediction; R = reviewed video outcome. Green circle = Made, red X = Missed, gray diamond = Unknown/pending. Outcomes become visible at their decision frames; locations appear at release. Manual labels never modify `shots.json` or scoring rules. Missing events or locations remain empty/unknown.

Each export goes to a new directory under `outputs/integration/notebook_exports/` and includes:

- `video_and_court.mp4`: original video and synchronized court, followed by the retained five-second static chart summary. It is silent and precomputed.
- `shot_chart.png`, `final_summary.png`: cumulative chart with R/A labels.
- `mapped_players.csv`: every detected ground contact, accepted court coordinates or an exclusion reason, confidence, frame/time and alignment provenance. `player_id` is persistent within the video; `player_index` is only the frame-local detection index. Ambiguous IDs remain blank (`?` in plots).
- `mapped_shots.csv`, `reviewed_shots.json`: automatic and reviewed fields remain separate, including excluded/out-of-scope records.
- `summary.json`, `alignment_diagnostics.csv`, `geometry_checks.json`: explicit source-frame and static-summary counts, mapping/alignment coverage and calibration evidence.

## Backend reuse and front-end removal

Removed `courtvision/demo_ui.py`, `integration_ui.py`, `demo_viewer.html` and the old mixed `demo_viewer.py`. Its useful rendering/provenance logic moved to `video_rendering.py`, and player observations/projection moved to `player_mapping.py`. Verified prediction discovery moved to `shot_chart.py`. `camera_alignment.py` adds independent geometry diagnostics and cache access while retaining the existing dynamic alignment algorithm. UI-only tests and the direct ipywidgets requirement were removed; backend rendering, cache, review-provenance and scoring tests remain.

The original `06_Shooting_Analytics_and_Court_Calibration.ipynb` and `court_utils.py` supply the court drawing, CVAT/manual calibration concepts, A/B/C/D perspective transform and bottom-center player mapping. No file named `CourtVision_Shooting_Analytics_Cleaned.ipynb` exists in this checkout. The original analytics notebooks, datasets, test videos, annotations, model checkpoints, existing calibration files and previous outputs are preserved. Teammate ball tracking, detection/scoring rules and configuration files are unchanged.

`10_Integration_Diagnostics.ipynb` now contains ordinary Python diagnostics for saved team outputs, source Frame 54 and camera alignment. It is separate from the 15-step integration prototype.

## Validation evidence

The reference prerequisites were subsequently separated by stage: Q4-Q5 run without references, Q9-Q10 require reviewed court anchors, and Q11 Basic mode requires reviewed hoops. See [stage prerequisite validation](Integration_Validation_Records.md#stage-prerequisites) for the actual complete `video_test_5.mp4` run and preserved IMG_3111 regression. Earlier preflight stops at Q4 described below are historical.

The new-video workflow defaults to the complete file with `MAX_TEST_FRAMES=None`. **133 tests passed**. Fresh-kernel Q1-Q15 validation preserved **6/8 mappings on IMG_3111 frames 0-1799** and processed/rendered a separate complete 180-frame source-derived clip. The clip needed reviewed court/hoop setup; additional court anchors recovered its one shot mapping, while four drift-rejected frames remain unmapped. Default selection of all **44,311 IMG_3111 frames** correctly stops before inference for missing reference coverage. The full recording was not analyzed. See [new-video workflow validation](Integration_Validation_Records.md#new-video-workflow) for the automatic/manual boundary, exact counts, cache checks and evidence paths. The results below describe earlier validations.

Shooter association and player identity were subsequently validated on the same actual **IMG_3111 frames 0–1799**: automatic mappings improved from **3/8 to 6/8**, with P1 (blue shirt) and P2 (red shirt) stable across detection-order changes. Both P2 attempts now map. Events 006/007 retain null shooter/coordinates because observed departure evidence is insufficient. No Homography failures caused these two exclusions. Q12 prints and exports the per-event diagnostic table, separately from reviewed labels. **119 tests passed**, and Q1–Q13 reproduced the result in a fresh kernel. See [the shooter identity report](Integration_Validation_Records.md#shooter-identity) for exact coordinates, evidence, before/after comparison and limitations. The notebook now defaults to the complete selected video; longer ranges still require matching reviewed references. See [new-video validation](Integration_Validation_Records.md#new-video-workflow).

The Q11 frame-range fix was verified on actual IMG_3111 frames **0–1799**: **1800 analyzed frames, 8 automatic events, 1 Made / 2 Missed / 5 Unknown**, with seven additional real attempts beyond the old prefix. Two verified tracked hoop references cover the selected range. See [the exact run report](Integration_Validation_Records.md#full-range-scoring) for event frames, crossing gaps, cache checks, separate reviewed counts and remaining limitations. The earlier demonstrations below are historical results.

Evidence and executed notebook copies are under `outputs/integration/notebook_rebuild_validation/`. They use actual IMG_3110/IMG_3111 frames and verified detection caches, not synthetic Made/Missed outcomes. Controlled unit fixtures test software behavior only.

The original IMG_3110 prefix anchors selected white multi-sport intersections instead of the yellow basketball paint corners. Their fitted-corner residual was near zero despite visibly wrong geometry. On independently identified yellow arc points, the old frame-0 anchor had a maximum 3.009 m residual; corrected paint corners reduce it to 0.253 m. These are court-model consistency residuals, not ground-truth player errors. The historical legacy calibration references approximately 324 seconds, while the tested prefix begins at frame 0; it is not applied as a fixed matrix to that different view. The standard 15-by-14-m model remains approximate for this real court.

All 15 main cells executed successfully in fresh Jupyter kernels for both videos, first at 60 frames, then at 300; IMG_3111 additionally completed the full 1851-frame demonstration. All four diagnostic cells also executed without widgets. **101 backend tests passed**, including geometry rejection, native-pixel foot mapping, clipped-foot exclusion, reviewed-label provenance and H.264 export. Decoded MP4 source panels were compared with the corresponding actual video frames, and early/middle/late/summary images were visually inspected.

| Real-video scope | Valid alignments | Frames with accepted mapped players | Mapped observations | Shot chart |
|---|---:|---:|---:|---|
| IMG_3110, 0-299 | 290/300 | 253/300 | 254 | No saved predicted shot events; no invented labels |
| IMG_3111, 0-299 | 300/300 | 300/300 | 489 | One reviewed Made; original model event remains unknown |
| IMG_3111, 0-1850 | 1851/1851 | 1851/1851 | 3594 | One reviewed Made and one reviewed Missed, both marked R |

IMG_3110 frames 31-40 retain the unchanged accumulated-drift rejection. Frames 263-299 contain no accepted in-court player contact; distant/out-of-court or low-confidence detections remain excluded. The initial short test stopped at frame 40; a measured and visually checked frame-60 anchor recovered the short 60-frame segment, while the expanded run still conservatively rejects the stated ten-frame range. No rejection threshold was relaxed.

IMG_3111 excludes 23 image-edge-truncated ground contacts that the earlier viewer accepted, explaining the reduction from 3617 to 3594 mapped observations while retaining at least one mapped player in every source frame. Remaining estimates can still be affected by jumps, occlusion, duplicate detections and approximate physical court dimensions. Independent reference-check residuals reach about 0.426 m; they are not a claim of surveyed player accuracy. Those historical demonstrations scored only the existing 300-frame cache, with zero automatic Made/Missed predictions; their longer player-mapping and reviewed-label coverage did not establish longer automatic scoring coverage.

The final IMG_3110 MP4 has 450 frames (about 15 seconds); IMG_3111 has 2001 frames (66.696 seconds). Each includes 150 static summary frames, excluded from mapping coverage. The latter visibly retains both R-labelled outcomes together. `final_video_validation.json` identifies the exact exports, frame coverage and decoding checks; `IMG3110_mapping_comparison.png` shows the same real detected contact before/after the corrected homography. Saved original calibrations and previous exports were not overwritten.

Run the backend checks with:

```powershell
.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

<!-- END PRESERVED SOURCE: notebooks/integration/README.md -->
