# Fully observed short-window room CNN profile

This directory records an input-only development change. The trained detector,
CNN/GRU/pose weights, training normalisation, frozen sampler, decision threshold,
GRU room behavior and court processing are unchanged.

`miniature_observed_window_v4` tries a roughly 0.75-second view of the basket
interaction only after the previous room input has enough supported evidence.
All 32 slots must contain finite measured coordinates, with at least 16 distinct
observations and six before/after the anchor. Existing one-tick snapping and
supported recovery are retained. No interpolation, label-based branch, shot-ID
exception, or geometric made/missed override is used. If the evidence check
fails, the previous input is retained. `short_window_used` is logged per event.

## Results and limits

- Demo7: 15/22 to 18/22 correct, 61.61% to 80.36% balanced accuracy; all 15
  previous correct outcomes retained. Misses 9, 14 and 18 improve. Makes 5/12
  still predict missed; miss 10 still predicts made; miss 21 remains unknown.
- Saved room corpus: 96 cases, 80 reviewed; 64 to 69 correct, no correct outcome
  lost. No prediction changes among the 16 unlabelled cases. Two additional
  provisional visual reviews of demo5 shots 8/10 show makes and account for the
  other two gains. Evidence is in `docs/figures/room_observed_window_v4`.
- All 96 GRU room results and metadata are exactly unchanged.
- All 5,891 demo7 live frames replayed. Proposal membership, coordinates,
  anchors and timing are unchanged; Stop is idempotent.
- All 26 court cases match complete saved baseline event fingerprints for both
  CNN and GRU: two earlier clips plus eight JX/JY views at original, 10 and 5 fps.
- 138 unit checks passed. Sixteen frozen package asset hashes were verified.

The original 78-label ablations in `experiments.json` and `followup.json` informed
selection. They are retained, including candidates that gained accuracy on
demo7 but lost correct predictions elsewhere. The production policy adds
complete-span, distinct-observation, per-side and unchanged-quality safeguards
to the exploratory fully-observed short window. The production replay is in
`verification.json`; do not substitute an exploratory score table for it.

These are iterative development results using provisional screen-recording
labels, not blind final-test accuracy. Demo7 shot 21 was user-confirmed missed.
No complete census of unlogged attempts was performed. Saved court replays
establish non-regression on those inputs, not universal performance guarantees.

Demo6's original JSONL was unavailable at its supplied path. Its two previously
correct room-ON examples are protected by exact saved observation masks: only
31 and 30 of the 32 short slots are supported, forcing the unchanged fallback.
The other reviewed example has no recovered coordinates; its saved trajectory
reproduces the previous score and remains unchanged. This is not a fresh full
demo6 detector-log replay. `demo6_reference_events.json` preserves this evidence.

## Reproduce

From the project root, with the unchanged v3 baseline package and original log:

```text
python scripts/experiments/evaluate_room_observed_window.py --baseline-package PATH_TO_ROOM_SETTINGS_V1/CourtVision-dashboard --demo7-log PATH_TO/20261121T095906Z-f5ffc58e.jsonl --output outputs/room_observed_window_recheck
python scripts/experiments/verify_observed_window_court.py --asset-source PATH_TO_ROOM_SETTINGS_V1/CourtVision-dashboard --output outputs/room_observed_window_recheck
```

Court replay requires the cached detections under `outputs/upload_long_clip_v1`,
`outputs/live_development_replay_v1` and `outputs/new_visit_live_cnn_gru_v1`.
Models, video and raw detector logs are not committed. `inputs.json` contains
the exact saved trajectory scorer inputs, with newly reviewed labels separate
from inference logic. The original demo7 log hash is checked by the replay.

Notebook: `notebooks/integration/recorded_pipeline_evaluation.ipynb`, section
**Demo7 follow-up: a fully observed short window, frozen CNN**. Setup is cell
141, comparison 142, ablations 144, input visualisation 145, findings 146.
Numbers count Markdown and code cells, not execution counters. The previous
139 cells are preserved. The notebook uses ordinary readable analysis cells;
no training or `%run` loader is required.
