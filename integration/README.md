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

Open `notebooks/integration/recorded_pipeline_evaluation.ipynb`, the **Recorded shooting + pose + court
integration** section (cell 4). Its display cell reads the committed small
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
then install `requirements/requirements-integration.txt` with the appropriate PyTorch index:

```powershell
uv venv .venv-integration --python 3.13.7
uv pip install --python .venv-integration/Scripts/python.exe -r requirements/requirements-integration.txt --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match
```

`requirements/requirements-pose.lock.txt` is retained verbatim as the teammate's complete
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

In `notebooks/integration/recorded_pipeline_evaluation.ipynb`, run **cell 7** under **Confirmed paint
calibration and release matching**. It works alone after a kernel restart and
shows the table and saved figures. **Cell 9** plays the full-frame shot 3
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

### Shot 3 identity review (follow-up)

Justin confirmed the navy-shirted shooter after the full replay. The review in
`reviews/shot_003_identity_v1.json` binds that statement to the exact source,
saved pose tracks and court run. Visual inspection identified the primary pose
track as navy and the runner-up as red. The unchanged pose release estimator
returned frame 547. Unique box matches on frames 545-547 link navy to court T2.

`review_shooter.py` records this as **user-assisted identity**, not automatic
shooter-detection accuracy. Six of six shooters are now associated, but only
five locations remain available: the original court estimate at shot 3's release
is suppressed (`floor_contact_uncertain`, `prolonged_contact_uncertainty`).
The raw bbox footpoint is not substituted. The original ambiguous pose/form
score stays unavailable; no model or shot outcome changes.

Run `python -m integration.review_shooter` in the integration environment to
reproduce the cached-data join and figures. No video inference/training runs.
The original five-match snapshot remains `results/court_release_v1.json`; the
reviewed result is `results/court_release_v2.json`, with detailed local output in
`outputs/integration_shooter_review_v1/`. Integration notebook cell **12** displays this
updated table, before/after coverage, and release-frame evidence without setup.
Cells 7 and 9 retain the earlier result and the original full replay.

### Combined result contract and notebook organization

One dedicated integration notebook now holds the 11 original integration cells,
moved intact from shooting evaluation with their outputs and graphs. Shooting
cells 1-107 stay unchanged; a link replaces the moved sections. No teammate
research notebooks or model code were moved. Pose research still lives on
`pose/dev`, court research on `feature/automatic-court-segmentation`.

**Latest display: cell 15** in
`notebooks/integration/recorded_pipeline_evaluation.ipynb`. It runs alone after a
kernel restart and shows the combined six-shot table and all-recording coverage.
*(Historical, 14 Nov: the pose notebooks were placeholders on the integration branch then. Since the `pose/dev` merge, `notebooks/pose_0*.ipynb` on `feature/live-pose-court` are the full pose notebooks.)*

`combine_results.py` joins exact source/shot IDs into one app-facing record per
shot, with separate `shooting`, `shooter`, `pose` and `court` objects. It preserves
all 44 GRU decisions and explicitly represents the 38 events without pose/court
processing. Feedback and coordinates are nullable with reasons; absence never
changes an outcome or creates a success. `results/combined_recorded_v1.json`
contains the versioned saved result. Reproduce with:

```powershell
& .\.venv-integration\Scripts\python.exe -m integration.combine_results
& .\.venv-integration\Scripts\python.exe -m unittest discover -s tests -p test_combined_results.py -v
```

This is the data boundary for a recorded-video app view, not a new fusion model
or finished dashboard. Pose/card rendering belongs in `app/pose/`, court services
in `courtvision/backend/`, court registration in `courtvision/court_registration_v2/`,
and cross-component joins in `integration/`. The combined UI remains `app/main.py`.

The recorded view is now implemented in `app/recorded/`, launched by
`python -m app.main` in the integration environment. Follow
[the app guide](../app/recorded/README.md) to prepare playback and test shots
1, 3 and 7. It verifies the saved inputs and leaves all predictions intact.
Notebook cells 16–17 show the app milestone and screenshot; no training runs.

Next: extend mapping coverage and test the actual demo view. This recorded test
does not establish continuous automatic calibration recovery or a combined live
app. Matching a confirmed shooter does not prove their physical release location.

## Full-recording extension and cumulative map

`integration/extend_recorded.py` adds the `pose`, `court`, and `combine` stages.
It extracted only the 38 missing automatic query windows, reused the frozen
pose/model assets, and replayed cached player detections from the confirmed
frame-300 court calibration. The first six result records remain byte-equivalent
as JSON data, including shot 3's withheld form score and location.

The pre-restart milestone snapshot is `results/combined_recorded_v2.json`. All 44 attempts
were checked: **32 pose cards, 30 matched shooters, 25 accepted location estimates**.
Twelve pose cards are withheld (nine ambiguities, two missing identities, one
incomplete window). Nineteen locations are withheld (11 pose/identity limitations,
five ground-contact/mapping limitations, three after registration stopped).
Nineteen accepted positions are extrapolated outside the calibrated paint;
these are not measured distances or a full-court shot chart.

The court run accepted 8,704 frames, then stopped at frame 9004 with
`reserved_track_check_failed` while a player occluded the view. The missing cache
entry at frame 8253 remained explicitly unavailable. No detections were invented.
The two proposed frame-9120 restarts were rejected by Justin and were **not used**.
`reviews/court_restart_9120_pending.json` records that pending review. Shots 42-44
retained their shooting and pose outputs, but their locations were unavailable
at this milestone. The reviewed user-selected restart below supersedes that pending action.

To place exact restart corners, run `python -m integration.extend_recorded pick-restart`
in the integration environment. This uses the unchanged teammate desktop picker
and saves an **unconfirmed draft** under `outputs/integration_full_recorded_v1/`.
The draft needs preview review before any subsequent court replay.

The app's **Play full recording** button follows attempts and builds a map/history
from playback time. Locations appear at release; map outcome colours wait until
the saved decision. Missing-release attempts enter history at decision time.
Backward seeking removes future entries. Every attempt remains in the history,
including those with no coordinates. This is recorded playback, not live inference.

Notebook **cell 19** shows the comparison, coverage graph, full table and app
screenshot; it runs independently in `.venv-video`. All previous evidence cells
remain. Checks: `python -m integration.checks integration` (190 tests: 189 pass,
one optional-data skip), plus `node --test tests/test_recorded_timeline.js` (four
pass). The original GRU still reproduces 44/44 saved outcomes.

## Reviewed late restart (latest app results)

Justin selected the four paint corners at frame 9120 using the existing picker.
The preview was checked against the same yellow paint before processing. The
reviewed calibration is `calibration_practice_restart_v2.json`; the raw draft and
both rejected proposals remain unchanged. `reviews/court_restart_9120_resolved.json`
records the resolution. This is approximate visual calibration, not measured accuracy.

Run `python -m integration.restart_recorded` to reuse the cached 672-frame court
replay and combine only shots 42-44 into `results/combined_recorded_v3.json`.
That milestone uses the v3 snapshot. Previous snapshots remain intact. The first 41
records, all shooting outcomes and all pose feedback are exactly preserved.
The new result records the late court run scope so its track IDs are not treated
as global identities across restarts. Shared teammate runtimes and weights are unchanged.

All 672 frames passed registration. All three late shooters matched. Shots 42
and 43 gained extrapolated locations; shot 44's position remains suppressed for
`abrupt_footpoint_change` / `possible_airborne_or_box_change`. The raw projection
is deliberately not substituted for the withheld position estimate.

Late-restart coverage was **44 outcomes, 32 pose cards, 33 matched shooters and 27
locations**. Seventeen locations remain unavailable; 21 accepted estimates are
outside the calibrated paint. The 9004-9119 registration gap remains. These are
coverage counts, not new classification accuracy or evidence of automatic recovery.

Notebook **cell 21** runs independently and shows the before/after table, reviewed
corners, three release images, latest map and app screenshot. Cell 19 preserves the
previous milestone. Checks: 192 Python tests (191 passed, one optional-data skip),
four timeline tests, and browser verification of 44 history entries / 27 markers.

## Pre-release position fallback

`python -m integration.pre_release_location` reuses saved court frames and pose
boxes to recover contact-related missing locations. The same policy applies to
all shots: search only the preceding 0.5 seconds within the attempt, require a
0.17-second consecutive stable block (six frames here), and maintain the same
verified shooter, source and registration scope through release. Position spread
must be at most 4% of body height in the image and 0.05 in local paint units.
The adapter copies an accepted middle observation; it does not interpolate a
landing or overwrite the backend's suppressed release observation.

Only **shot 44** passes: frame **9697**, **0.17 seconds before release**, local
coordinates **(0.530, 1.451)**, extrapolated beyond the calibrated paint. The preserved
`results/combined_recorded_v4.json` therefore has **28 locations**, leaving 16
withheld. The 27 existing locations, all 44 shooting outcomes, pose feedback,
shooter matches, teammate runtimes and model weights are unchanged.

Of the remaining 16, twelve lack eligible pose/release identity evidence, three
lack a stable continuous block, and one is outside supported mapping rather than
a contact-related suppression. These remain unavailable rather than guessed.
This is a conservative integration estimate, not a learned jump detector or
measured floor-contact accuracy. The app labels it separately and reveals the
marker at release, not at the earlier position frame.

Notebook **cell 23** runs alone after a kernel restart and contains before/after
counts, source images, a footpoint trace, an audit table and the app screenshot.
Cell 21's original evidence is retained. Checks: 201 Python tests (200 passed,
one optional-data skip), with explicit continuity, identity, causality and
preservation tests in `tests/test_pre_release_location.py`.

## Independent release eligibility for incomplete form windows

`python -m integration.location_without_form` creates the preserved v5 milestone snapshot.
The previous adapter blocked court matching whenever form feedback was unavailable.
A narrow exception now accepts saved release evidence when the only pose failure
is an incomplete longer form window. Extraction must still be unambiguous and
valid, with an annotation-assisted identity and an observed, unchanged release
box. The original release matcher, reliable adjacent track requirement, registration
scope and accepted-position checks all still apply. No teammate runtime is edited.

Only **shot 37** is recovered: release frame **7717**, local estimate **(0.931, 0.432)**.
Court track T32 is confirmed on frames 7716 and 7717. The saved pose output remains
unavailable (27% incomplete), and no feedback or confidence score is manufactured.
Coverage at this milestone is **29/44 locations**, **34 shooter matches**, **32 pose cards**.
All 28 existing locations, all shooting predictions and all pose records are exact.

The remaining 15 need different evidence: eight ambiguous extractions, two missing
reviewed identities, four contact/pre-release cases (including user-confirmed shot
3), and one outside the supported mapping area. The new adapter does not resolve
those cases by relaxing thresholds or guessing points.

Notebook **cell 25** runs independently, showing the comparison, release images,
coverage chart and remaining-case audit. Previous code cells and outputs are kept.
The app labels the valid release separately from the incomplete form window.
This is annotation-assisted recorded coverage, not new measured location accuracy.

## Batch review of the remaining 15 (active v6)

`python -m integration.batch_location_review` reproduces the batch from saved
inputs and `integration/reviews/unmapped_batch_v1.json`. No inference or training
runs. The review records assistant visual decisions separately from Justin's
confirmed red-shirted identities for shots 28 and 40. Release frames remain the
unchanged estimator's outputs; they are not user-confirmed timing labels.

Recovered shots: **7, 10, 11, 12, 13, 17, 19, 30, 32, 38**. Each uses a visually
reviewed pre-release position, not a newly passed automatic six-frame stability
gate. The chosen point must already be accepted by the backend, within 0.5 seconds
before release, and have the same reliable, uniquely matched court track throughout
the interval, in the same valid registration scope. No suppressed point is forced
onto the map. These are approximate reviewed positions, not measured floor contact.

Withheld: **3/28** persistent contact suppression; **24** court track changes;
**36** outside mapping support; **40** overlap prevents reliable association.
Identity confirmation alone does not create a location or repair pose feedback.

Coverage: **39/44 locations**, **43 matched shooters**, **32 pose cards**. All 29
old locations and all shooting/pose records remain exact. Added automatic locations:
**zero**. Do not report this review-assisted coverage as live performance or accuracy.

Notebook **27** contains executed comparison tables, the all-15 audit, coverage
chart and three source-evidence pages. **29** selects full-action clips using
`REVIEW_SHOTS`; all 15 clips are saved locally under the ignored
`outputs/integration_unmapped_batch_v1/clips/`. Earlier notebook history remains.
Tests in `tests/test_batch_location_review.py` check causality, identity continuity,
scope, abstention and preservation. The integration suite runs 219 tests: 218 pass
and one optional-data test is skipped.

## Evidence audit of the remaining five (no snapshot change)

`python -m integration.remaining_location_audit` reads the frozen v6 snapshot,
cached pose boxes/keypoints and court observations. It writes a small tracked
summary to `integration/results/remaining_location_audit_v1.json` and per-frame
diagnostics to ignored `outputs/integration_remaining5_v1/frame_evidence.json`.
Re-running verifies input hashes and the unchanged active snapshot. It does not
run models, choose new coordinates, modify tracking or alter acceptance thresholds.

Notebook **cell 31** runs independently in the shooting kernel. It contains the
executed five-shot table, a state timeline across release and 15 source-frame views
with saved pose boxes and confident ankle detections. Earlier cells remain intact.
The existing six-frame / half-second stability checks yield **zero supported
continuous pre-release blocks** for these five. Coverage remains **39/44**.

- **3/28:** contact suppression predates release by **3.37/6.00 seconds**. Both
  ankle keypoints are visible throughout the recent window. Investigate persistent
  contact-state recovery using pose evidence, but validate actual grounded/airborne
  examples before clearing suppression. Visibility or a timer alone is insufficient.
- **24:** the release track becomes reliable at **4860**, three frames before
  release **4863**. Eleven accepted recent observations straddle different tracks;
  they cannot form a single stable history. New accepted points after a reset do
  not independently establish grounded feet.
- **36:** the first later accepted point is **0.40 seconds after release**.
  Additional court landmarks and a validated wider calibration are needed; do not
  simply expand projection limits or reuse a later landing location.
- **40:** the first reliable accepted point is **0.17 seconds after release**.
  Overlap prevents a release match. Use better association evidence or another view
  of the exact same shot if available, not an unrelated or later position.

No further shooter identity confirmation is needed for this audit. The most useful
next experiment is pose-assisted contact-state recovery for 3/28, evaluated on
grounded, airborne and occluded examples and checked against all currently mapped
shots. It is not implemented/promoted by this audit. Six new tests protect causal
frame selection, track/scope continuity and abstention; no changes to the app/model
interfaces are required.

## Pose-supported contact experiment (not promoted)

Run `python -m integration.run_pose_contact_probe` in `.venv-integration` to
reproduce the experiment from saved detections. `integration/pose_contact_probe.py`
contains the fixed hypothesis: continuous same-run identity, supported registration,
confident lower-body joints, 12-frame ankle stability with hip rise and knee
extension, agreement with the box footpoint, and stable court projection. It uses
only pre-release observations within the shot and the preceding half-second.
Thresholds were declared before the first run and were not changed to fit 3/28.
The helper is an experimental integration check, not a new learned model.

All **44 attempts** were inspected. Neither **3 nor 28** produced a qualifying
candidate. The diagnostic pass without the persistent-warning prerequisite found
the strict motion signature in only **1/39 already mapped shots**. This is not
ground-contact accuracy and does not invalidate the other 38 locations: the test
is too restrictive to act as a replacement mapping system, particularly for
upright shooters. Ankle joints are above the soles and cannot simply be projected
onto the court as floor-contact points. Image compensation also has planar-warp
limitations when depth/parallax changes.

The active v6 snapshot, all **39 existing locations**, shooting/pose outputs and
trained weights remain unchanged. No candidate was promoted or manually forced.
The tracked summary is `integration/results/pose_contact_probe_v1.json`; detailed
window diagnostics are ignored under `outputs/integration_pose_contact_v1/`.
Notebook **cell 33** displays the executed target tables, pass/fail heatmap, native
source-image pose overlays and the complete 44-shot diagnostic table. Earlier
experiment cells and outputs are retained.

`tests/test_pose_contact_probe.py` covers planted extension, stationary apex,
rising/moving feet, unreliable joints, unstable projection, missing identity and
future-only evidence. Synthetic checks validate software behaviour, not real-video
contact accuracy. Before additional threshold changes, build a small separately
reviewed grounded/airborne/occluded reference set and test contact recovery across
shots. The current app remains on v6; no restart or model update is needed.


## Reviewed foot-contact reference (frozen checks)

Notebook **cell 35** displays 180 unique frames from 15 twelve-frame intervals
across shots 3, 13, 28, 40 and 44. It runs independently after a kernel restart.
The selected raw-sheet viewer uses `REVIEW_WINDOW`; choose a window ID from its
results table to inspect all 12 frames and their provisional labels.

`integration/reviews/contact_reference_v1.json` records assistant visual review
of source pixels before this evaluation: **154 grounded, 18 airborne and 8
uncertain** frames. Visibility is separate from contact: **22 frames are partly
obscured**, but at least one supporting foot remains visible. This set does not
establish performance on fully hidden feet. Labels are provisional, not user
confirmed or instrumented physical ground truth. The five development shots were
purposefully selected, and adjacent frames are correlated, so these counts are
not an independent accuracy estimate.

Run `python -m integration.evaluate_contact_reference` in `.venv-integration`.
The frozen backend accepts position estimates on 56/154 grounded frames, 0/18
airborne frames and 3/8 uncertain frames. Withholding 98 grounded frames suggests
an availability limitation; accepting a position does not establish coordinate
accuracy. The frozen pose hypothesis rejects all eight clear-grounded intervals
and all four intervals containing airborne frames. Three partly obscured grounded
intervals lack reliable identity/data. No threshold was changed or recovery
promoted. Post-release windows are offline stress checks, not replacement release
positions.

The reproducible evaluation is `integration/results/contact_reference_evaluation_v1.json`.
The notebook includes comparison plots and labelled image examples from
`docs/figures/integration_contact_reference_*`. Full review sheets remain ignored
under `outputs/integration_contact_reference_v1/`. The active v6 snapshot, all
39 existing court locations, shooting/pose results and model weights are unchanged.
No app restart is needed. Next, test recovery from persistent warnings with
identity and registration safeguards; additional examples would be needed to
validate any revised check rather than reporting tuning on this reference as a
fresh test.

## Persistent-warning recovery experiment (not promoted)

Run `python -m integration.run_persistent_contact_recovery` in `.venv-integration`.
This replays cached observations only. `integration/persistent_contact_recovery.py`
tests at least 0.6 seconds of consecutive stable ankles and box-bottom estimates,
confident lower-body joints, continuous identity/registration and stable court
projection. It removes the earlier knee-extension/hip-rise requirements, retains
the previous stability limits, and never resets the active tracker. Candidate
points must be inside the attempt, within 0.5 seconds before release; support
history may include preceding context. No shot-specific thresholds or labels
enter this check. The alternative was designed after the reference review, so
this is development analysis, not independent validation.

**Result:** no recovery. Shot 3 fails projection stability in all 14 eligible
windows; shot 28 fails ankle and box-bottom stability in all 15 windows. All 180
reviewed frames fail the rolling stability check, including 154 grounded frames.
Zero passes among 18 airborne frames therefore does not demonstrate useful
discrimination. The airborne sample has no prolonged warnings; the separate
stability-only column ensures the motion guard is still examined on those frames.
A synthetic stationary elevated skeleton also passes motion-only constraints,
showing why stability alone cannot establish floor contact.

Notebook **cell 37** runs independently after a kernel restart and contains the
five-withheld-shot table, reviewed-frame comparison, all eligible window metrics,
and source-image overlays for shots 3/28. Cyan marks pose ankles, magenta marks
the box-bottom estimate, and amber shows the old anchor's projected image level
(not a physical court marking). The current warnings are about 3.37 and 6.00
seconds old respectively. Visible contact does not establish the accuracy of a
replacement coordinate.

Tracked result: `integration/results/persistent_contact_recovery_v1.json`.
Figures: `docs/figures/integration_persistent_recovery_checks.png` and
`docs/figures/integration_persistent_recovery_source.jpg`.
Eight added tests cover causality, identity/scope interruptions, joint confidence,
projection failure, preservation, and the limitation of motion-only evidence.
All 39 existing locations, shooting/pose outputs, trained weights and the active
v6 app snapshot remain unchanged. No candidate is promoted and no app restart is
needed. Further recovery needs better shoe/ground-point evidence and coordinate
validation, not a threshold sweep to force these two development shots through.
