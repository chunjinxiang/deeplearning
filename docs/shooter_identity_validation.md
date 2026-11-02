# Shooter association and player identity validation

Validated on the actual **IMG_3111.MOV, frames 0–1799**, on 2 November 2026. Automatic mappings increased from **3/8 to 6/8**. The six accepted shooter identities and their observed floor contacts were checked against source images. Two uncertain events remain unassigned. No events, labels or coordinates were manually inserted into the automatic results.

The eight original events and outcomes remain unchanged: **1 Made, 2 Missed, 5 Unknown**. This work reused the integrity-checked full 1,800-frame inference from the [Q11 validation](q11_frame_range_validation.md), decoded the original frames for identity appearance, and reran association and projection. It did not claim a new detector inference run.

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
