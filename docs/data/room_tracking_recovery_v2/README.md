# Room recovery development evidence

`report.json` contains the original/refined ablations, cross-camera failures,
frozen-file checks, input hashes, sparse-room results and Stop checks. The
executed notebook section is cells 61–70 of
`notebooks/integration/recorded_pipeline_evaluation.ipynb`.

The 13 room occurrences were reviewed from `demo2.mov`; outcomes remain
unconfirmed. Detection replay uses the original `20261118T162258Z-1b5b7ff9.jsonl`,
not screenshots passed through YOLO. No independent-test accuracy is claimed.
The two court clips and eight JX/JY clips reuse existing cached detections and
reviewed labels. Camera views of the same shot are correlated.

Reproduce from the repository root (replace the paths with local locations):

```text
python scripts/experiments/evaluate_room_recovery.py --assets PATH_TO_PACKAGE/live-demo/assets --room-log PATH_TO_LOG.jsonl --output outputs/room_replay_check --cross-camera
python scripts/experiments/verify_room_recovery.py --asset-source PATH_TO_PACKAGE --logs FOLDER_WITH_THREE_LOGS --replay-results outputs/room_replay_check --output outputs/room_replay_verification
```

The cached detector files under `outputs/upload_long_clip_v1`,
`outputs/live_development_replay_v1` and `outputs/new_visit_live_cnn_gru_v1` are
required for full reproduction; videos, logs and model files are intentionally
not embedded in Git. The saved tables/graphs can be viewed without those assets.
The 27 archived baseline fingerprints cover the room, two older court clips and
24 cross-camera/frame-rate cases (27 total). Verification compares full event
coordinates, timings and both classifiers, not merely totals.

Room mode remains opt-in. Its stricter flight check regresses some court shots,
and its five-fps room replay detects no reviewed attempts. Stop bypasses the
flight check for terminal candidates, preserving incomplete endings as unknown.
This also means a terminal false proposal can still appear.
