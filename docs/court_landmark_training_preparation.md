# Court landmark CNN dataset preparation

The reviewed first-experiment release is in
[`data/court_landmark_training/first_experiment_20261102/`](../data/court_landmark_training/first_experiment_20261102/REPORT.md).
It contains **54 training, 5 validation and 4 test images**. Two test images supply
visibility targets only. There are 61 images with coordinate supervision, 63 with
some supervision, and no certified metric homography targets.

The release uses 26 of 27 local images and 37 individually inspected external
images. The other local image has four uncertain points and remains excluded.
Only a reviewed subset of the external archive was converted; the other 1,118
records have explicit dispositions, not automatic approval.

## Reproduce or extend

From the project root, first run the existing validator on the original inputs:

```powershell
.\.venv\Scripts\python.exe tools\validate_court_landmarks.py `
  --output outputs/court_landmarks_validation/new_review
```

Inspect its overlays and native corner crops. Record visual decisions and exact
input hashes in a new findings JSON; use
[`configs/court_landmark_release_20261102.json`](../configs/court_landmark_release_20261102.json)
as the documented snapshot format. **Do not refresh hashes to bypass a changed
label or replace inspection with automatic `pixel_ready` flags.** The existing
snapshot is valid only for its unchanged input files.

Reproduce the existing snapshot into a new directory:

```powershell
.\.venv\Scripts\python.exe tools\prepare_court_landmark_training.py `
  --audit outputs/court_landmarks_validation/20261102_preparation `
  --findings configs/court_landmark_release_20261102.json `
  --output data/court_landmark_training/reproduced_20261102
```

The converter refuses an existing output directory and rejects stale audits,
changed images/labels, duplicate origins, incompatible mappings and split leakage.
It does not load a model. Original labels, ZIP annotations and integration files
are read-only inputs. Releases are ignored by Git; the converter, tests, review
configuration and this documentation are source files.

## Consumer contract for a future training task

Read `splits/train.json`, `splits/validation.json` and `splits/test.json`, rather
than searching all source folders. Paths in records are relative to the project
root. Each record includes image/label SHA-256 values, dimensions, provenance,
group assignments and targets from the existing `training_targets()` function.
Each derived label uses the existing CourtVision annotation schema and reloads
through `Dataset`; external raw 33-point COCO annotations are retained in `sources/`.

- A/B/C/D order is fixed. Left external IDs are `04/12/14/05`; right IDs are
  `38/30/28/37`. IDs are names, **not** positions in the 33-element array.
- Coordinates use the stored native pixels. Normalized targets divide x by width
  and y by height. Resize/letterbox transforms must also transform targets.
- Use `coordinate_mask` and `visibility_mask` independently. Null/hidden points
  must not become `(0,0)` coordinate targets. An all-masked coordinate loss must
  safely contribute zero rather than divide by zero.
- Use `geometry_compatible=false` and `metric_homography_ready=false` as gates.
  The nominal template coordinates are not evidence of an unknown court's size.
- External examples have one fully visible target basket and no labeled opposite
  paint points. Multi-basket views need a later ROI or instance-aware policy.
- All external material is grouped into training because arena aliases/venues
  are not certified independent. Adjacent frames and augmentation origins must
  stay together if the dataset expands. Never inherit the archive's old splits.
- This is a small development experiment. Some local photos were used in earlier
  experiments; a checkpoint trained on them invalidates their use as independent
  holdouts. Visibility-only negatives are scarce, and indoor broadcast images
  differ from the local court videos. Do not interpret this release as proof of
  reliable unseen-video homography.

No CNN training or integration pipeline changes are included.
