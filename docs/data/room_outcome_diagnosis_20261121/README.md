# 21 November room outcome diagnosis

The matching video/log pair is `demo3(not-up-to-par).mov` and
`20261121T065316Z-3740e8c1.jsonl`. The log clock is approximately screen time
+48.4 seconds (allow about 0.4 seconds for display/timing uncertainty).
All three submitted logs have `room_recovery: false`. All original 12,508 frame
views and three final views reproduce exactly with hash-verified frozen assets.

The long session contains 21 logged attempts, GRU counts 3 made/18 missed.
Room recovery on preserves accepted inputs, timings and outcomes on this log;
three internal proposal IDs change, without changing shot counts or predictions.
CNN scores the same original inputs as made on 11 and missed on 10. These are
prediction totals, not accuracy. Only selected visible examples have provisional
assistant-reviewed outcomes; do not turn them into confirmed training labels.

The median room input has 20 valid slots out of 32, compared with 30 in the saved
126 training inputs. Some clear makes remain wrong despite reasonable tracks.
This supports an input-quality problem and a miniature-room transfer problem;
it does not identify a single proven causal feature or justify threshold tuning.

Reproduce with unchanged assets and the original logs:

```text
python scripts/experiments/replay_room_outcomes.py --assets PATH_TO_PACKAGE/live-demo/assets --logs LOG1 LOG2 LOG3 --output outputs/demo3_replay
python scripts/experiments/probe_room_inputs.py --assets PATH_TO_PACKAGE/live-demo/assets --log LONG_LOG --replay-output outputs/demo3_replay --output outputs/demo3_inputs
python scripts/experiments/probe_room_area.py --assets PATH_TO_PACKAGE/live-demo/assets --log LONG_LOG --replay-output outputs/demo3_replay --output outputs/demo3_area
```

Raw logs, original video and local review MP4s are not committed. The new notebook
section embeds the two full-action review clips and displays saved evidence, so
reviewing it needs no inference run. No runtime, model, sampler, threshold or
existing label file was changed. Input masking/expanded-area ablations are
diagnostic experiments only; the unsuccessful results are retained.
