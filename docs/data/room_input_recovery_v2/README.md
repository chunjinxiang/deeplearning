# Room CNN recovery v2 — 21 November 2026

This changes input preparation and evidence checks only for CNN with room recovery enabled. The trained weights, training normalisation, frozen sampler asset and 0.5 decision threshold are unchanged. GRU keeps `miniature_half_time_v1`; CNN reports `miniature_observation_window_v2` in session snapshots and diagnostic headers. Court mode still bypasses both room profiles.

## Why and what changed

The old room gate required three near-basket observations in the first 10 ticks after the original interaction anchor. This rejected delayed net exits. CNN now also accepts a run of three real observations, each no more than three ticks apart, within 20 ticks after the anchor. The run must be within 1.5 hoop widths horizontally of the hoop centre and vertically of the detected box top. The check stops at the first observed departure, so a later floor rebound cannot supply delayed evidence. This permits the neural classifier to run; it does not label the shot made.

The one-second input remains the default. If it contains fewer than 16 distinct observations, CNN falls back to its original two-second training span with velocity scale 1.0. The choice uses observation coverage, never model confidence or predicted class. Supported secondary measurements may fill missing coordinates, but do not replace primary measurements. Timestamp snapping remains at most one 30 Hz tick; there is no interpolation. The original 1.25-second ending-completion guard still applies.

The final sparse-window choice is two seconds. Intermediate 4/3-second trials did not fix the final primary event for shot 19. Fixtures are tied to accepted event IDs, not simply anchor/time windows, because a suppressed secondary proposal can share the same anchor and boundaries. Full runtime validation checks primary positions, metadata and outcomes against these fixtures.

## Results and limits

| Recording | Previous room CNN correct | Updated correct | Wrong | Unknown | Lost correct |
|---|---:|---:|---:|---:|---:|
| demo2 | 13/13 | 13/13 | 0 | 0 | 0 |
| demo3 | 17/21 | 17/21 | 1 | 3 | 0 |
| demo4 | 14/20 | 17/20 | 0 | 3 | 0 |

All 44 previously correct room-CNN outcomes are retained; correct count increases to 47/54. All GRU outcomes are unchanged. Demo4 shots 1 and 20 recover from unknown to made, while shot 19 changes from missed to made. Its made score rises from 0.480 to 0.543, still close to the unchanged boundary. Demo4 shots 8, 9 and 18 remain unknown. Their accepted tracks do not provide enough reliable interaction evidence; removing that check produced wrong classifications. The reviewed miss in demo4 is still unresolved. No claim is made that all room failures are fixed.

These are **development and regression results**, not independent accuracy estimates: demo4 now informed selection. Labels remain provisional assistant visual reviews (48 makes, 6 misses), not user-confirmed ground truth. The five previously recognised misses remain correct. Unknowns stay in the denominator. These checks cannot guarantee preservation on new footage.

## Evidence

- `inputs.json`: 54 saved event inputs, labels, original coordinates and secondary observations; no raw video or private browser chrome.
- `verification.json`: 108 model/event comparisons, four full room replays (demo2/demo4 × CNN/GRU), ten actual cutoff checks, 26 exact court replay fingerprints covering both architectures, and 16 unchanged frozen asset hashes.
- `exploratory_windows.json`: all 30 window/model comparisons, including worse candidates. Simply waiting longer admits floor-return evidence; widening every window loses correct predictions. Applying the new delayed gate to GRU did not improve its correct count and introduced wrong outputs from unknowns, so GRU was left unchanged.
- `unit_checks.json`: 81 automated API, lifecycle, diagnostic and input checks passed.
- Notebook `notebooks/integration/recorded_pipeline_evaluation.ipynb`, cells **99–107**, is executed with comparison tables, graphs, failed trials, remaining unknowns and checks. Cell **100** is standalone setup after restarting the kernel. The previous 98 cells remain unchanged.

Full runtime logs exist locally for demo2 (recovered from `outputs/room_diagnostics_20261119/inputs/`) and demo4 (Downloads). Demo3's original JSONL is no longer local; its exact saved event inputs and recovery observations are checked against previously saved outputs. This distinction is recorded rather than claiming a new full-session demo3 replay.

## Reproduce

From the project root, with the frozen package extracted:

```powershell
.\.venv-integration\Scripts\python.exe scripts\experiments\validate_room_recovery_v2.py --assets outputs\room_input_profile_v1\package_check\CourtVision-dashboard\live-demo\assets --logs C:\Users\zisty\Downloads --output outputs\room_input_recovery_v2\recheck --court
.\.venv-integration\Scripts\python.exe scripts\experiments\explore_room_recovery_v2.py --assets outputs\room_input_profile_v1\package_check\CourtVision-dashboard\live-demo\assets --output outputs\room_input_recovery_v2\window_recheck.json
```

Validation loads current source with the frozen assets. It checks saved baseline predictions before comparing candidates, rejects any lost correct room prediction or new wrong outcome from an unknown, verifies all GRU decisions remain unchanged, and compares court event fingerprints exactly. Runtime replays verify complete primary tracks, all per-event metadata and idempotent Stop. Truncation tests use only observed frames and retain incomplete endings as unknown.

For a new miniature-hoop test, use the rebuilt Mac package, choose CNN and enable **Room / miniature hoop recovery next session** before Start. Keep court mapping off. Save the JSONL and video, with deliberate misses as well as makes. A raw camera recording would enable detector-level investigation of the three unresolved interactions; re-running YOLO on screenshot overlays would not reproduce the original detections.
