# Miniature-hoop input profile — development evidence

The installed profile changes room-mode preprocessing only. Detector, CNN, GRU,
pose checkpoints, their normalisation and the original sampler remain unchanged.
The profile is opt-in; court mode remains the default.

`reviewed_outcomes.json` records 34 provisional assistant visual reviews (29
makes, five misses), not user-confirmed ground truth. Dense frame review and
full-action clips support the labels. The nine initially reviewed demo3 cases
informed early timing tests; both complete recordings informed selection.
Therefore these are reused development results, not an independent test.

| CNN | Previous correct | Updated correct | Wrong | Unknown |
| --- | ---: | ---: | ---: | ---: |
| demo2 | 9/13 | 13/13 | 0 | 0 |
| demo3 | 13/21 | 17/21 | 1 | 3 |

No previously correct CNN or GRU outcome was lost in these two full-rate replays.
All five reviewed misses remain correct. Demo3 shot 1 remains a false miss;
shots 5, 7 and 18 lack sufficient observed basket interaction and return unknown.
Unknowns are not counted as correct. These results do not establish fresh-run
Mac/iPhone performance or robustness to other miniature hoops.

## Contents

- `verification.json`: real online engine replay, per-shot changes, eight genuine
  recording cutoffs, 26 exact court event fingerprints including both classifiers,
  input hashes and 16 protected frozen asset hashes.
- `experiments.json`: exploratory input variants and separate fixed-protocol
  fine-tuning trials. The experimental weights were not installed.
- `ablation_inputs.json`: original and secondary accepted coordinates, including
  the rejected head-filter ablation. No coordinates are interpolated. Contains
  no video, audio or browser content.
- `input_examples.json`: selected original/new events for notebook explanations.
- Figures and full-action clips are shown in notebook cells 81–90 of
  `notebooks/integration/recorded_pipeline_evaluation.ipynb`. Cells 1–80 were
  preserved, including their experiment history and outputs.

## Reproduce

Run from the repository root with the project Python environment. `ASSETS` is
the `live-demo/assets` folder in an existing verified extracted package when the
ignored source assets are absent. Paths below are placeholders to replace.

```text
python scripts/experiments/validate_room_inputs.py --assets ASSETS --logs LOG_FOLDER --output outputs/room_input_profile_recheck --court
python scripts/experiments/explore_room_inputs.py --assets ASSETS --output outputs/room_input_ablation_recheck
```

The first command needs the two original Mac logs and existing court detection
caches. The second needs only committed trajectory fixtures and frozen assets;
it checks 60 saved ablation rows. Add `--fine-tune` only to reproduce the separate
80-update trial; that also needs the original protected 126-example training NPZ.
The trial writes new experimental checkpoints under its output folder, never
into live assets. It uses demo2 for adaptation, not demo3; nevertheless model
development has repeatedly inspected both recordings, so do not call demo3 a
fresh independent test.

Historical tracking-only scripts explicitly disable the later room input scorer
to keep their original experiment protocols reproducible.
