# 24 November live shooting rehearsal audit

These are development experiments, not live-app code. No candidate was promoted.
The notebook section begins at cell 190 of `notebooks/integration/recorded_pipeline_evaluation.ipynb`.

## Evidence

- New input: `~/Downloads/20261124T134010Z-0b6213fc.jsonl` and `demofailed1.mov`.
- Review numbers are chronological accepted attempts, not internal proposal IDs.
- User confirmed makes 2, 3, 4, 7, 10, 11, 15, 16; uncertain 6 and 12; all others missed.
- 10/15 confirmed outcomes correct; unknown prediction 13 counts as incorrect.
- Saved report and plots: `docs/data/live_rehearsal_20261124_v1/` and `docs/figures/live_rehearsal_20261124_v1/`.
- Input caches, review videos, isolated candidate checkpoints and notebook backup remain under `outputs/live_rehearsal_20261124_v1/` (local, not committed).

## Reproduction

Use the existing video Python environment from the repository root. No new dependency is needed for these experiment scripts.

1. Run `replay_baseline.py` to verify logged source/weight hashes and reproduce all 6,624 frames. It requires the unchanged asset bundle at `outputs/room_observed_window_v4/package_check/CourtVision-dashboard/live-demo/assets`.
2. Run `compare_frozen_inputs.py`. This uses existing caches from `room_head_recovery_v1` and `room_demo9_review`; it saves `comparison_cases.json`.
3. Run `evaluate_room_adaptation.py` for the separate three-seed CNN adaptation. AdamW 0.001, weight decay 0.01, class-balanced loss, original normalization, reflected training examples, fixed 5/15/30/60 epochs. Earlier results exclude each recording from training in turn. New recording is never in training. Candidate checkpoints are saved only under the audit output directory.
4. Run `evaluate_basket_recovery.py`, `evaluate_detector_confidence.py`, and `evaluate_input_confidence.py` for the failed tracking/filtering alternatives. `--regression` is available on the confidence scripts if more old-log checks are needed; the new-recording checks already failed, so they were not promoted or expanded.
5. The threshold check applies thresholds 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65 to saved `cnn_baseline` scores, preserves `unknown`, and compares per-attempt outcomes. Full results are in `threshold_trials.json`.

`plot_review_evidence.py` uses the local FFmpeg-decoded 10-fps presentation-timestamp frame sequence in `outputs/live_rehearsal_20261124_v1/frames/`. Do not regenerate review frames by random OpenCV time seeking: this variable-frame-rate MOV returned incorrect moments that way. The reviewed screen-to-log offset is approximately +10.5 seconds, with padded full-action clips used for confirmation.

## Interpretation

The earlier 123 labelled attempts include provisional labels and already informed room-input development; they are regression evidence, not an independent test. Current CNN: 105/123. A 0.40 threshold fixes new make 10, but loses eight previously correct misses while recovering only two earlier makes. The five-epoch adapted copy gives 104/123 in grouped checks and loses new make 2. Raising detector confidence introduces extra proposals; input-only confidence pruning also loses correct outcomes.

The 17 numbered attempts are not a complete independently annotated detection-recall benchmark. Shots 6 and 12 remain excluded; do not infer their truth from the predictions. A screen recording with overlays is not a clean detector-training source. A new raw-camera recording with confirmed makes and near-rim misses is needed to assess changes to YOLO or the camera setup.
