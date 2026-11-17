# data/pose

Small, committed files for the pose/form work. See [docs/pose_plan.md](../../docs/pose_plan.md).

## What belongs here

- **Manifests**: which source files a notebook uses, with sizes and hashes.
- **Splits**: player-level assignments (leave-one-player-out), never random by trial.
- **Provenance**: pinned source revisions (for example the SPL Open Data commit), frozen
  evaluation plans and selection records.
- **`shot_index.csv`**: the shared own-footage shot index written by the shooting pipeline
  (video, start/end frame, release frame, outcome, outcome source, shooter box). Pose code reads
  own-footage shot windows and outcomes only from this file.

Current files:

| File | Content |
|---|---|
| `shot_index.csv` | 183 labelled shots (frames of the exported clips in `videos/`): 153 `own`, 30 `external_unconfirmed` (`source` column). Built by `python -m courtvision.pose.shot_index` |
| `unlabelled_index.csv` | 120 own shots mined from the full recordings by the pose-only detector, outside labelled clips (± 2 s). Player from torso hue (with confidence; not checked by hand), extraction status; **no outcome** - pre-training and adaptation only. Written by `python -m courtvision.pose.unlabelled` |
| `shot_detect_validation.csv` | Pose-only shot detector recall/precision on the six labelled clips (`python -m courtvision.pose.shot_detect validate`) |
| `shot_detect_false_positives.csv` | The detector's 27 unmatched detections on those clips, with a type from visual review |
| `results_summary.csv` | One row per model x camera condition x k on the shared SPL protocol (mean AUC with CI, Spearman, identity, make/miss AUC, parameters, ms/shot). Appended by `courtvision.pose.evaluate.evaluate`; full results in `outputs/pose/results/` |
| `splits_own.json` | Own-footage split: test = shots of the shooting side's test clips (holdout 1020-1200 s, MLP test 375-555 s; final results only); adaptation = other labelled shots + mined shots outside those ranges (± 2 s). Written by `python -m courtvision.pose.evaluate own-split` |
| `splits_lopo.json` | Leave-one-player-out folds over SPL P0001-P0005 (test, validation, train players; trial counts) and own shots by recording. Written by `python -m courtvision.pose.datasets` |
| `release_check.csv` | Detected vs manually labelled release frame for 20 own shots. Strips from `python -m courtvision.pose.release_check`, labels with `tools/label_release.py` |
| `player_labels.csv` | Manually confirmed player_id (red / navy / unsure) for own shots with status ok, plus the hue-based proposal. Template written by `python -m courtvision.pose.players`; copied into `shot_index.csv` |
| `own_pose_quality.csv` | Per-shot quality of the own-footage pose extraction (shooter coverage, joint confidence, ambiguity, torso colour). Written by `python -m courtvision.pose.extract extract` |
| `own_pose_model_comparison.csv` | yolo11s-pose vs yolo11m-pose on the 10 pilot shots. Written by `python -m courtvision.pose.extract compare` |
| `spl_manifest_v2.json` | Full SPL free-throw release (583 trials) at the pinned commit: counts and per-file sha256. Written by `scripts/fetch_spl_data.py` |
| `spl_source_manifest.json` | Pinned SPL source for the archived autoencoder pilot |
| `spl_session_evaluation_plan.json` | Frozen evaluation plan for that pilot's 2025 session test |
| `spl_session_evaluation_source.json` | Compatibility/evaluation file roles bound to that plan |
| `stage1_shots.json` | Manual shot windows and crops for the archived 10-shot own-video pilot |

The other four JSON files were moved from `notebooks/pose/` and are used by the archived
notebooks in `archive/notebooks/pose/`. Their contents are hash-checked there, so do not edit them.

## What does not belong here

- Raw data: SPL trials, own videos, rehab datasets. These stay in `data/raw/` (git-ignored).
- Extracted keypoints, features, results and checkpoints. These go in `outputs/pose/` (git-ignored).
- Anything large. If a file is more than a few hundred KB, it probably belongs in `data/raw/` or `outputs/pose/`.
