# Stage-specific reference prerequisites

Notebook navigation was updated on 2026-11-14. Historical changed-file lists and validation paths below retain their original names; use the [rename manifest](COURTVISION_NOTEBOOK_RENAME_MANIFEST.csv) and [numbered index](../notebooks/README.md) for current canonical paths.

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

Evidence is under [`outputs/integration/stage_prerequisites_validation/`](../outputs/integration/stage_prerequisites_validation/): `new_video_executed.ipynb`, `new_video_result.json`, `regression_executed.ipynb`, `regression_result.json`, `tests.log`, `integrity.json`, `protected_hashes.json` and the original notebook backup. Result JSON files identify the exact run manifests and regression export directory.

Court geometry still needs manual review; Basic mode still needs a reviewed hoop/template. Camera drift, cuts, ambiguous identities and weak ball/release evidence retain their existing limitations. No frontend, commit or push was added.
