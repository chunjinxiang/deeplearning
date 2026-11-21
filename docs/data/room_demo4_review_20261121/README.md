# Demo4 room-input review — 21 November 2026

The matching session is `20261121T075632Z-0d923473.jsonl`: CNN, 4,987 processed frames, 20 final events. Its `room_recovery` setting is **false**. Selecting an active basket and shooting area does not enable the separate miniature-hoop input profile.

The other three supplied logs have 0, 344 and 308 frames and no completed events. All 5,639 frame snapshots and four finish snapshots reproduce exactly from accepted detections using the original exported package. Every session's 16 recorded source/asset hashes match. The replay also checks that finishing a session twice is idempotent. No detector rerun on screen overlays was used.

## Evidence and interpretation

`report.json` records file hashes, matching evidence, provisional labels, per-shot predictions, scores and summaries. `input_examples.json` retains original accepted tracks, sampled inputs and room-profile metadata for shots 1, 3, 8, 18, 19 and 20. Full replay inputs/results are local under `outputs/room_demo4_review_20261121/`.

Visual labels are **provisional assistant review**, not user-confirmed ground truth: 19 makes and one miss (shot 8). Native-resolution detail shows shot 8 passing outside the left side of the net. Shot 19 passes through the net. The complete-action clips and all 20 dense review sheets support further human review.

| Existing frozen CNN | Correct | Wrong | Unknown | Makes recognised | Misses recognised |
|---|---:|---:|---:|---:|---:|
| Room OFF, actual logged setting | 10/20 | 10 | 0 | 9/19 | 1/1 |
| Room ON, counterfactual replay | 14/20 | 1 | 5 | 14/19 | 0/1 |

Room mode recovers eight correct makes (3, 4, 5, 6, 7, 10, 11, 12), but loses four previously correct outcomes (8, 18, 19, 20). Unknowns are 1, 8, 9, 18, 20; the remaining false miss is shot 19. Unknown is unresolved and remains in the denominator. One miss is insufficient to establish miss accuracy. More correct makes does not mean all existing predictions were preserved.

The first seven shots are provisionally made: OFF recognises only shot 2; ON recognises shots 2–7, with shot 1 unknown. Shot 1 has no accepted nearby ball points in the first 10 ticks after the interaction anchor. The gate can reject actual delayed rim/net exits as well as missing tracks. Shot 19 passes the gate but changes from a 0.562 made score to 0.480. This is a remaining input/classifier failure, not simply an observation-gate rejection. Scores are uncalibrated neural outputs.

The input profile was fixed in commit `6bbed6b` before demo4 arrived. This review does not change weights, thresholds, source code or court results. Demo4 is a new same-room recording, not an independent environment. Do not tune a threshold on this recording and then report it as an untouched test.

## Notebook

`notebooks/integration/recorded_pipeline_evaluation.ipynb`, cells **91–98**, contains the executed comparison, per-shot table, four seven-second camera-only clips, native basket detail and tracking plots. Cell **92** is the standalone setup after restarting the kernel. The original first 90 cells remain byte-equivalent as parsed JSON.

The clips for shots 1, 3, 8 and 19 are embedded in the saved notebook and also stored locally under `outputs/room_demo4_review_20261121/shot_XX_full_action.mp4`. Twenty committed dense review sheets use `docs/figures/demo4_shot_XX_review.jpg`; extra native detail is provided for 8, 18 and 19. Figures exclude browser chrome and notifications.

## Reproduce the model replay

From the repository root, with the original Mac ZIP extracted and its frozen assets available:

```powershell
.\.venv-integration\Scripts\python.exe scripts\experiments\replay_demo4_profile.py --package outputs\room_input_profile_v1\package_check\CourtVision-dashboard --logs C:\Users\zisty\Downloads --output outputs\room_demo4_review_20261121\reproduced
```

`--package` must point to the extracted `CourtVision-dashboard` directory from `CourtVision-dashboard-Mac-20261121-room-inputs.zip`; the script verifies every recorded hash before importing it. `--logs` must contain the four JSONL filenames listed in `report.json`. The script never loads visual labels or changes a model. Its reproduced `events.json` and `replay.json` were checked against the original diagnosis, including input arrays and scores.

## Recreate the camera-only clips

Source: `demo4(slightbtr_but_not_up2par.mov` (SHA-256 in `report.json`). Approximate alignment: log seconds = screen seconds + 26.1, with about 0.4 s display timing uncertainty. For each selected shot, start at `interaction_screen_seconds - 3` and extract seven seconds:

```text
ffmpeg -ss START -i SOURCE -t 7 -vf "crop=2168:1220:368:638,scale=960:540,fps=30" -an -c:v libx264 -crf 22 -preset fast -movflags +faststart OUTPUT.mp4
```

The videos remain screen-recorded camera views with existing overlays, not raw camera footage. The crop removes only the surrounding browser/dashboard; it retains the complete camera view.

## Next test

Stop the current session, select CNN, enable **Room / miniature hoop recovery next session**, then start a new miniature setup session. The existing Mac package already contains this profile. Include several deliberate misses as well as makes and preserve the JSONL and screen recording. Default court mode remains unchanged. Future anchor/late-exit recovery candidates must be evaluated against these new regressions as well as the earlier room and court comparisons.
