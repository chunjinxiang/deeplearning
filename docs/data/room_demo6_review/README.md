# Demo6 rehearsal review — 21 November 2026

The supplied `20261121T092843Z-454fc3e7.jsonl` matches all 16 logged code/asset
hashes in the verified v3 Mac package (source commit `63a0553`). It records CNN,
**room recovery OFF**, and a null room input profile. Diagnostic logging does
not enable room recovery. All 5,104 logged frame views and the final view replay
exactly. Repeated Stop returns the same result.

The video panel lacks the current above-video room checkbox and mode banner.
The verified package HTML contains them. A stale open/cached page or mixed
frontend files is plausible; the precise cause and user click sequence are not
known. Logged hashes do not include HTML/JavaScript and cannot verify the page
loaded by Safari. This review does not claim the checkbox was unchecked by the
user or that the new reflection algorithm ran on the Mac during this test.

Counterfactual replay with the same accepted detections and frozen v3 room
profile gives 15 predicted made / 5 missed / 1 unknown, versus the logged
9 made / 11 missed / 1 unknown. **These are prediction totals, not accuracy.**
YOLO was not rerun on screen overlays. Only three outcomes have provisional
visual labels in this review:

| Logged shot | Approximate screen time | Reviewed outcome | Logged OFF | Replayed ON | ON made score |
|---|---:|---|---|---|---:|
| 1 | 15.4 s | made | missed | made | 0.582 |
| 12 | 85.6 s | made | missed | missed | 0.478 |
| 14 | 103.4 s | missed | made | missed | 0.472 |

No model, threshold, tracking or UI code was changed or tuned on demo6.
The 85.6 s make remains a real limitation of the current room pipeline.
Other outputs are not declared correct without review. Proposal membership
also differs: logged shot 3 shifts its anchor by 0.9 seconds, the hoop-adjustment
event around 119 seconds is absent from ON, and ON adds a candidate at log time
171.73 seconds needing review. Report comparisons allow a unique anchor match
within 1.5 seconds; do not equate list indices with shot identity or infer recall
from equal counts.

## Evidence

`report.json` contains hashes, configuration, both prediction totals, all event
comparisons and the three provisional labels. Notebook
`notebooks/integration/recorded_pipeline_evaluation.ipynb`, cells **121–125**,
is executed; **122** is standalone setup. The earlier 120 cells are unchanged.
Figures are saved in `docs/figures/demo6_*`. Camera-only full-action clips and
exact replay events are local in `outputs/room_demo6_review/`. Raw recordings,
logs and personal browser chrome are not added to Git.

The existing replay utility also accepts this log:

```powershell
.\.venv-integration\Scripts\python.exe scripts/experiments/replay_demo5.py --package outputs/room_reflection_v3/package_check/CourtVision-dashboard --log C:\Users\zisty\Downloads\20261121T092843Z-454fc3e7.jsonl --output outputs/room_demo6_review/recheck
```

Its strict console event match uses 0.5 seconds and therefore does not align
shot 3's shifted anchor. Use the saved full events and this report's documented
1.5-second match for the comparison. Exact frame-view assertions are unaffected.

## Mac setup check before another full rehearsal

Stop the old server and close the old page. In the fresh v3 package folder:

```bash
COURTVISION_LIVE_DIAGNOSTICS=1 bash start-dashboard-mac.sh --port 8767
```

Open `http://127.0.0.1:8767/?mode=live`. The different local origin avoids reusing
the old origin's page/assets. Confirm that the room checkbox and banner are
above the video, choose CNN, enable room recovery before Start and verify
**Active session: Room recovery ON**. First run a short one-shot test, Stop and
check the new JSONL header for `room_recovery: true` and
`room_input_profile: miniature_reflection_average_v3`. If these controls are
missing, the expected frontend is still not loaded; do not repeat a long test.
