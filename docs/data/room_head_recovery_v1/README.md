# Approach-only room head recovery

The secondary room tracker may disregard a player detection below 0.5 confidence whose box contains the basket centre at rim height, only while a real ball detection is inside its head region, above the rim and within 1.5 hoop widths horizontally. It preserves the primary stream and all court behaviour. The shared input preparation still requires track agreement before filling gaps and does not overwrite primary measurements. No coordinates, labels or model scores are invented by the guard.

The broader filter was rejected after the user confirmed demo6 shot 10 was made: it would change both models from made to missed. Restricting recovery to the approach retains that correct outcome. All other existing labels are preserved. Additional provisional visual reviews mark demo5 reviewed shot 14 (baseline room ordinal 13) and demo6 shot 6 as made; their dense frame evidence is included. Both model columns refer to the same physical shots and are not independent samples. Unknowns count as failures in all-attempt accuracy/recall. Unlabelled attempts are excluded from accuracy and have no changed categorical outcomes.

Seven full accepted-detection replays cover 34,883 frames and 139 proposals per variant, with repeated Stop checks. No additional or missing proposals and no reviewed correct CNN/GRU predictions lost. Primary history is asserted identical at every frame. 26 court replay cases retain exact event fingerprints (CNN+GRU), with the new room guard forbidden. 145 unit/API checks pass. Frozen detector, model, normalisation and sampler hashes match the baseline release. This is regression evidence, not a guarantee for unseen room/court recordings.

Reproduce room replay from the repository root:

```powershell
python scripts/experiments/evaluate_room_head_recovery.py --baseline-package outputs/room_observed_window_v4/package_check/CourtVision-dashboard --logs C:/Users/zisty/Downloads --output outputs/room_head_recovery_v1
```

Original diagnostic files remain local and their hashes are recorded in `room_trial.json`. The baseline package is the archived v4 package without this guard. `examples.json` retains before/after measured primary and secondary coordinates plus model metadata for plots. `rejected_trials.json` retains failed screening attempts. `room_trial.json`, `checks.json`, `court_regression.json`, and `unit_checks.json` are production-path results, distinct from trial monkeypatches.

The notebook's new section contains executed comparisons, raw evidence and input-window plots. The model weights, thresholds and old notebook cells remain unchanged. The CNN input-profile name remains `miniature_observed_window_v4`; source hashes distinguish the new tracker.

Run `python scripts/experiments/check_room_head_court.py` for the 26 archived court cases. Local archived v4 assets and detection caches are required. `artifact_checks.json` distinguishes unchanged event windows/emission times from changed secondary coordinates, two small anchor shifts and internal IDs. Timestamp matching avoids confusing these bookkeeping differences with extra attempts.
