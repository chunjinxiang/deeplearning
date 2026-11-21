# Demo9 outcome review — 21 November 2026

Inputs: Downloads/demo9.mov and 20261121T123524Z-2bbee7d2.jsonl. Room recovery was ON, CNN input profile miniature_observed_window_v4, with the head-recovery package from commit 402e16d. All 16 logged source/asset hashes match. Replaying 3,518 accepted-detection frames reproduces every logged view within 1e-5 (maximum numeric difference 1.1920929e-7); repeated Stop is unchanged.

The camera rectangle is (368,656,2168,1220). Log time minus screen-recording time is approximately 35.6 s, with about 0.4 s display jitter. Orange-trail coordinate matches at six separated timestamps support alignment. The camera-only review figures retain the original detector overlays. Clips are local under outputs/room_demo9_review.

The user confirmed shot 2 made, shot 5 made, shot 7 missed after viewing full-action clips. Other labels are provisional assistant visual reviews. Outcomes: 12/15 correct; makes 10/11; misses 2/4; balanced accuracy 70.45%; no unknowns. False miss 2, false makes 3 and 7. This is classification of matched logged attempts, not a complete audit of undetected shots.

Diagnostic ablation: replay the same accepted detections with courtvision.live_recovery.recovery_head_detections temporarily replaced in the review process by an identity function. Nothing on disk is patched. All 15 event anchors and categorical outcomes remain unchanged. All 14 primary event tracks are identical; the secondary event for shot 15 has changed positions but remains made. Scores change for some attempts. This does not prove all tracking is correct; it isolates the most recent head-box relaxation as neither the cause nor solution for these errors.

features.json records the actual 32x6 pre-normalisation CNN inputs reconstructed from the final retained candidates. Each reconstructed input reproduces its logged score within 1e-6. Candidate input captures must be matched by anchor, start/end and score, because a later candidate can share an anchor without being the retained event. Feature columns are x, y, vx, vy, valid, observed; positions use hoop-width units. The existing reflection average and training normalisation remain unchanged.

Shot 2 has a gap around rim passage and includes a floor rebound. Shot 3 retains a bounce/reversal near the rim, yet its model score is 0.536 (made). Shot 7 descends just outside the estimated rim edge and scores 0.726 (made). These are diagnostic observations, not proof of a single cause or a deployed fix. A score is not calibrated certainty. No thresholds were selected from this rehearsal. Raw captured inputs are local outputs, while features, event metadata and review figures are tracked.

The notebook includes executed results, confusion matrix, score plot, actual input trajectories and selectable full-action clips. Existing models, runtime, earlier results and Mac package are unchanged.
