# Demo5 mode acknowledgement and early shot review

The supplied `20261121T084525Z-b4225e20.jsonl` records CNN with `room_recovery: false` and a null room profile. All 16 recorded source/asset hashes match the latest `bfc7e50` package. All 4,398 frame views and the final snapshot replay exactly. This establishes the running server mode, not the user's checkbox actions.

The user reports checking room recovery. The video starts after setup, so the exact cause cannot be established. A reproducible UI hazard was found: turning off region selection silently cleared the room checkbox; turning regions back on did not restore it. A currently checked room box otherwise reaches the start payload correctly. Do not claim the user necessarily followed the reset sequence.

## Fix

- Preserve checked room recovery and its required region selection. The user must explicitly turn room recovery off to disable the dependency.
- Place the room checkbox above the video with a persistent banner distinguishing next-requested mode from server-confirmed active mode.
- Echo applied room mode/profile in the start response. The client compares it with the requested boolean, refuses frames on disagreement or missing acknowledgement, and can still close the rejected session.
- Serve dashboard HTML and static assets with no-store caching to reduce stale client/server combinations. No classifier, tracking, sampling or model asset changed.

82 Python checks and 18 JavaScript checks passed, including true/false mode acknowledgement, preserving checked state, mismatch rejection, safe finalisation, and unchanged session lifecycle behavior. Results are in the two check JSON files. This is not yet a Mac/iPhone UI rehearsal.

## Early shot findings

Only logged/displayed shots 3 and 4 are provisionally visually labelled here, both made. Their interaction times are approximately 16.7 and 22.5 seconds in the screen recording.

| Logged shot | Actual, provisional | Room OFF | Existing room ON | ON made score | Observed input points |
|---|---|---|---|---:|---:|
| 3 | Made | Missed | Missed | 0.467 | 26 |
| 4 | Made | Missed | Made | 0.644 | 26 |

Shot 3 remains an unresolved classifier/input failure even with room recovery ON. It passes the evidence gate. No threshold or model was tuned on this recording. The UI fix is not presented as a complete classifier fix.

The logged run produces 21 proposals (8 made, 12 missed, 1 unknown); the room replay produces 20 (13 made, 7 missed). **These are prediction counts, not accuracy.** The candidate displayed as shot 2 occurs during ball retrieval and is not proposed by the room replay. Later display indices therefore differ; compare interaction anchors, not equal list indices. All prediction rows are saved in `report.json`, with unreviewed labels left null.

## Notebook and provenance

`notebooks/integration/recorded_pipeline_evaluation.ipynb`, cells **108–113**, contains the executed comparison, score chart, two embedded full-action clips, dense basket frames and test summary. Cell **109** is standalone setup after a kernel restart. The previous 107 cells remain unchanged.

`report.json` records source hashes and alignment. The camera-only crop is x=368, y=780, width=2168, height=1220. Approximate log minus screen time is 34.9 seconds, with 0.5 seconds display uncertainty, matched using moving trails at multiple times. Full clips cover three seconds before the approximate anchor and four seconds after it. They remain screen-camera views with existing overlays, not raw camera footage.

To reproduce the frozen model replay from the project root:

```powershell
.\.venv-integration\Scripts\python.exe scripts\experiments\replay_demo5.py --package outputs\room_input_recovery_v2\package_check\CourtVision-dashboard --log C:\Users\zisty\Downloads\20261121T084525Z-b4225e20.jsonl --output outputs\room_demo5_review\recheck
```

The replay verifies recorded hashes before importing the original package. It evaluates OFF and the already-existing ON profile using saved accepted detections; YOLO is not rerun on the screen recording. Only UI/configuration safety changes were selected from this review. The original replay is kept locally under `outputs/room_demo5_review`.
