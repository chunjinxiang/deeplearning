# Demo7 review and CNN parameter audit

This is a review-only addition. No model, threshold, tracking rule, room profile,
or court inference code was changed. The source baseline is commit `2f54737`.

## Review evidence

- `report.json`: source fingerprints, alignment, replay verification, review
  provenance, limitations and metrics. Unknown predictions remain in the overall
  accuracy and class-recall denominators.
- `review.csv`: one row per displayed attempt, preserving the internal log event
  ID separately. Shot 21 is user-confirmed missed; the other 21 outcomes are
  assistant visual reviews of the screen recording, open to correction.
- `trajectories.json`: measured proposal tracks and hoop boxes for inspection;
  these are not ground-truth ball coordinates or the exact CNN input tensor.
- `../../figures/demo7/`: all 22 review sequences, error examples, mode/matching
  evidence and executed notebook figures. Browser chrome is excluded.

The video is `demo7.mov`; the matched log is
`20261121T095906Z-f5ffc58e.jsonl`. Both were supplied in Downloads. Source SHA-256
fingerprints are retained in the report. The log-minus-screen offset is about
32.35 seconds, with several tenths of a second of display latency variation.
Do not use this approximate offset as frame-exact synchronisation.

All 5,891 logged accepted-detection frames were replayed with the unchanged
verified Mac package at
`outputs/room_settings_v1/package_check/CourtVision-dashboard`. Categorical
outputs, event membership and counts matched throughout; the largest numeric
difference was 1.1920928955078125e-7. Sixteen logged source/asset hashes matched.
The original logs were not edited and YOLO was not rerun on video overlays.

Full-action clips for all 22 attempts are local under
`outputs/room_demo7_review/shot_XX_full_action.mp4` (ignored by Git). Each uses the
camera rectangle x=368, y=780, width=2168, height=1220 from the 3600×2338 screen
recording. Clips start three seconds before the listed screen anchor and last
seven seconds, resized to 960×540 at 30 fps without audio. These clips preserve
the full camera view and shooting action; they are not clean raw-camera video.
The notebook embeds the default example and saves the other review frames so
the findings remain visible when the optional local clips are absent.

Open `notebooks/integration/recorded_pipeline_evaluation.ipynb` at
**Demo7: room recovery is ON, but outcome errors remain**. Run setup cell 131
after a kernel restart. Cell 135 selects any displayed shot from 1 to 22.
Cell numbers count Markdown and code cells, not execution counters.

Results: 14 reviewed makes and 8 reviewed misses; 12 and 3 correctly classified
respectively. False misses: 5, 12. False makes: 9, 10, 14, 18. Unknown miss: 21.
Accuracy is 15/22 = 68.18%; balanced accuracy is 61.61%. Classified-only accuracy
is 15/21 = 71.43% at 95.45% coverage. This does not establish detection recall,
fresh final-test performance, or a change in court performance.

## Architecture evidence

`cnn_parameters.json` records the loaded checkpoint tensor shapes/counts:
1,122 learned parameters per network, three seeds (17, 29, 43), 3,366 in total.
Reflection averaging uses the same weights. YOLO and pose models are separate.

`architecture_summary.csv`, `architecture_parameters.csv`, and
`architecture_plan.json` are unchanged copies of the existing experiment in
`outputs/trajectory_architecture_comparison_v1`. The three CNN checkpoint hashes
were checked against the deployed frozen manifest. These are reused development
and repeated cross-visit known-attempt results, not new training or live accuracy.
JX/JY mostly show the same attempts from two angles and must not be counted as
independent shots. Comparing different architectures does not isolate the
causal effect of parameter count; a capacity ablation remains future work.

The notebook's parameter explanation is supported by the actual model code and
the TensorFlow discussion of overfitting/underfitting:
https://www.tensorflow.org/tutorials/keras/overfit_and_underfit
