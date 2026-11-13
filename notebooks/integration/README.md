# Earlier Video-to-Court Integration Prototype

This folder contains [10 - Integration Diagnostics](10_Integration_Diagnostics.ipynb) and [11 - Video-to-2D Shot Chart Prototype](11_Video_to_2D_Shot_Chart_Prototype.ipynb). The current user-facing tool is [13 - CourtVision Backend Integration Walkthrough](../backend/13_CourtVision_Backend_Integration_Walkthrough.ipynb).

Step 11 is a separate Q1-Q15 research workflow with nominal metric court coordinates and a full-video default. It is not the current session-based notebook. Its original instructions, exact validation results and failed cases are preserved in the [prototype records](../../archives/documentation/research/Integration_Validation_Records.md#prototype-guide-before-cleanup).

## Run a deliberate prototype reproduction

Use the existing project `.venv` kernel. Run Q1, then select a filename in Q2 with `VIDEO_NAME`. Bare filenames resolve only in `data/videos/`; explicit compatible project-relative or absolute paths remain available to Python callers. No Downloads or same-name fallback is used.

`MAX_TEST_FRAMES=None` selects the **entire file**. A positive value selects an explicit prefix beginning at original frame 0. All stages share that range; rerun from Q2 after changing it. Restart the kernel after module changes. Do not confuse this default with the short beginner range in step 13.

| Stage | Prerequisite and result |
|---|---|
| Q1-Q3 | Imports, source metadata, local checkpoint and advisory readiness |
| Q4-Q5 | Person detection/identity and native-pixel footpoints; court/hoop references are not prerequisites |
| Q6 | Draw the nominal court template |
| Q7-Q8 | Enter, preview and explicitly confirm source-specific court/hoop references |
| Q9-Q10 | Court alignment and player mapping; reviewed court anchors covering the selected range and current alignment output required |
| Q11 Basic | Ball/shot analysis; reviewed hoop references covering the same range required |
| Q12-Q13 | Supported shooter association, separate reviewed outcomes and cumulative chart |
| Q14-Q15 | Synchronized export and explicit source/summary frame counts |

For court setup, use four actual native-pixel A/B/C/D corners, `REFERENCE_FRAME` and `NEW_COURT_CHECKS` with at least three independently observed marks on two features. Preview Q7-Q8 before setting `CONFIRM_NEW_CALIBRATION=True`. Fitted corners alone are not independent validation. Screen-left is not necessarily canonical court-left. Unknown venue dimensions and the nominal 15-by-14-m template limit metric interpretation.

Basic scoring also needs `NEW_HOOP_RIM_BOX` and rigid support texture in `NEW_HOOP_TRACKING_BOX`, previewed and explicitly confirmed with `CONFIRM_NEW_HOOP_REFERENCE=True`. Court and hoop references can be saved independently. Set new-input fields back to `None` to reload saved references. Template loss, drift, cuts and hidden landmarks can require additional reviewed segments; existing bounds are never extended automatically.

Source hashes, resolution, FPS, range, configuration and cache identity must match. Q4 person-only output cannot substitute for Q11 scoring. `RUN_TEAM_ANALYSIS=False` requires an exact complete cache; it does not silently use an old short prefix. Failed alignments and unsupported shooter releases remain unmapped. Reviewed labels remain separate from automatic events.

Exports under `outputs/integration/notebook_exports/` include MP4, chart/summary images, player/shot tables and diagnostics. A five-second static summary is counted separately from processed source frames. Decoding is incremental, but observation tables grow with duration; disk reserve checks are not a RAM or throughput guarantee.

## Evidence and reproduction details

The [evaluation summary](../../docs/COURTVISION_EXPERIMENTS_AND_EVALUATION.md) distinguishes the successful IMG_3111 prefix from the new-video run that stopped for missing geometry. The preserved collection contains:

- [Full-range scoring](../../archives/documentation/research/Integration_Validation_Records.md#full-range-scoring): exact eight events, hoop segments and observation gaps.
- [Shooter identity](../../archives/documentation/research/Integration_Validation_Records.md#shooter-identity): 3/8 to 6/8 mappings, precise coordinates and remaining abstentions.
- [New-video workflow](../../archives/documentation/research/Integration_Validation_Records.md#new-video-workflow): source-derived 180-frame clip and manual-anchor recovery.
- [Video paths/formats](../../archives/documentation/research/Integration_Validation_Records.md#video-file-management): resolver, MPEG-count checks, provenance and format fixtures.
- [Stage prerequisites](../../archives/documentation/research/Integration_Validation_Records.md#stage-prerequisites): 3,378-frame player run with mapping/scoring correctly blocked.

Earlier short-prefix success does not establish whole-file coverage or arbitrary-video accuracy. Saved outputs retain their historical context; the two prototype notebooks, algorithms, annotations and source-bound caches are unchanged.
