# Room CNN reflection averaging — 21 November 2026

Demo5's visually reviewed make around screen time 16.7 s (logged shot 3,
room-mode shot 2; log anchor 51.633 s) remains missed with the v2 room input.
The original score is 0.467353. Horizontally reflecting its trajectory produces
0.562244; averaging both gives 0.514798 and predicts made at the unchanged 0.5
threshold. This is a narrow improvement with a small margin, not a guarantee.

## Deployed change

Only CNN with room recovery ON uses `miniature_reflection_average_v3`.
After the existing evidence checks, evaluate the original input and a copy
with x and horizontal velocity negated **before training normalisation**.
Average the two made scores equally. Apply to every eligible room CNN input,
regardless of its original prediction or confidence. Do not take the maximum,
lower a threshold, or use a shot ID/time to choose an outcome.

The trained weights, frozen sampler, normalisation, quality gates, ending window,
shot proposals and actual ball coordinates are unchanged. GRU remains on its
existing profile. Court mode bypasses the room scorer. Per-event room metadata
records `orientation_made_scores` (original, reflected). This is test-time
augmentation; no retraining or geometric outcome rule was introduced.

## Checked results

| Data | Reviewed labels | Correct before | Correct after | Wrong after | Unknown | Lost correct |
|---|---:|---:|---:|---:|---:|---:|
| demo2 | 13 | 13 | 13 | 0 | 0 | 0 |
| demo3 | 21 | 17 | 17 | 1 | 3 | 0 |
| demo4 | 20 | 17 | 17 | 0 | 3 | 0 |
| demo5 reviewed shots 3 and 4 | 2 | 1 | 2 | 0 | 0 | 0 |

74 event inputs were compared; only the target outcome changes. The remaining
18 demo5 outcomes are unlabelled and unchanged, **not scored as correct**.
All 48 previously correct reviewed outputs, including the five recognised
misses in the earlier recordings, are retained. Total correct becomes 49/56
provisional visual labels; one wrong and six unknown remain.

Three alternative phase averages (original plus ±1, ±2 or ±3 ticks) did not
change outcomes or recover the target. They are retained as unsuccessful trials.
The score direction changes under reflection: this supports orientation
sensitivity as a contributor, not proof of the sole underlying cause.

Full demo5 replay checks all 4,398 accepted-detection frames in each mode:
OFF matches the old 21 events exactly; ON keeps all 20 tracks and proposals,
and only shot 3 changes classification. ON totals are 14 predicted made and
6 predicted missed; they are not accuracy figures. Repeated Stop is idempotent.
Target cutoffs at +0.1 and +0.7 s remain unknown with incomplete endings.

The broader regression checks 54 earlier inputs for CNN and GRU, two complete
demo2 runtime replays, four demo2 cutoff cases, 26 exact court event fingerprints
(both architectures; full/10/5 fps where applicable), and 16 frozen asset hashes.
84 Python tests pass. Demo3 and demo4 are checked through exact saved event
inputs; their unavailable raw logs prevent claiming new full-session replays.
The optional validator flag records unavailable logs explicitly; default
behaviour still fails if a requested raw log is missing.

These are **development/regression checks**, not independent test performance:
demo5 informed selection. Labels are provisional assistant visual reviews.
The new inference doubles the CNN batch per candidate (one to two orientations),
not YOLO frame work. Mac/MPS latency and a new miniature-hoop session remain
to be measured. CPU and Mac numeric/track differences may matter near 0.5.

## Evidence and reproduction

- `inputs.json`: 54 earlier cases plus 20 demo5 cases, primary positions and
  secondary measurements captured at the accepted candidate's event ID.
  Capture is not keyed by anchor alone: suppressed duplicates can share anchors.
- `baseline.json`, `baseline_events.json`: pre-change scores and demo5 events.
- `experiments.json`: initial bounded trial results, including failed variants.
- `verification.json`: independently reproduced trials, production predictions,
  exact full demo5 replay checks and two cutoff checks.
- `regression.json`: room, GRU, court, cutoff and frozen-asset checks.
- `unit_checks.json`: 84 passing Python checks, including horizontal-only
  reflection, averaging rather than choosing maximum score, and quality gates.
- Notebook `notebooks/integration/recorded_pipeline_evaluation.ipynb`, cells
  **114–120**, executed with trajectory/score plots, full shot replay, comparison
  table, rejected trials and caveats. **115** is setup after a kernel restart.
  Earlier 113 cells remain unchanged. Figures also live in `docs/figures/`.

From the project root (adjust the extracted asset and original-log paths):

```powershell
.\.venv-integration\Scripts\python.exe scripts/experiments/validate_room_reflection_v3.py --assets outputs/room_demo5_review/package_check/CourtVision-dashboard/live-demo/assets --log C:\Users\zisty\Downloads\20261121T084525Z-b4225e20.jsonl --output outputs/room_reflection_v3/recheck
.\.venv-integration\Scripts\python.exe scripts/experiments/validate_room_recovery_v2.py --assets outputs/room_input_profile_v1/package_check/CourtVision-dashboard/live-demo/assets --logs C:\Users\zisty\Downloads --output outputs/room_reflection_v3/regression_recheck --court --allow-missing-logs
```

The second command needs the original locally cached court detections. Neither
command changes weights or overwrites previous reports when a new output path
is used. Keep raw recordings, logs and model assets out of Git.

For Mac rehearsal, use the new package in a separate folder, choose CNN and
enable room recovery before Start. Confirm the active-mode banner and new
profile in the JSONL header. Record new makes **and deliberate misses**, and
send the matching video plus JSONL. Do not assume a corrected development shot
proves the entire room setup is solved.
