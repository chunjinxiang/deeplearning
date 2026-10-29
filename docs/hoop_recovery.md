# Optional hoop-crop recovery

This mode packages the tested detection-recovery experiment. It does not retrain
YOLO or change the geometric make/miss rules. The default retry mode remains
`legacy`.

## Enable it

Use a separate configuration copy for the new candidate:

```python
from copy import deepcopy

candidate_config = deepcopy(existing_config)
candidate_config["retry"]["enabled"] = True
candidate_config["retry"]["mode"] = "hoop_crop"
```

The tracker first checks whether the current ball detections are usable. If none
are usable, the last tracked ball must still be near the hoop and within the
existing maximum tracking gap. The mode then tries the existing full-frame
retry. If that remains insufficient, it runs the same YOLO checkpoint on a crop
four hoop widths across, centred horizontally on the hoop and vertically half a
hoop width below its top. Crop inference uses image size 640. Crop coordinates
are translated back into original video coordinates before normal tracking.

The eligibility check uses a copy of the actual tracker, so it respects any
camera filters without advancing the real tracker. No shot labels are consulted
by the recovery algorithm.

## Caches and verification

Full-frame retry detections remain in `retry_detections.json`. Crop detections
are saved separately in `crop_retry_detections.json`. Metadata records the crop
size, number of crop requests and number requiring new inference. Empty
detections are cached too.

`analyze_video` accepts an additional optional `crop_retry_cache` dictionary,
keyed by `(video_id, frame)` with lists of `Detection` objects. With
`cached_only=True`, missing full-frame or crop entries raise an error. Do not mix
caches across checkpoints, videos or crop settings. The verification script
checks the experiment fingerprints before loading its caches.

Run from the project environment:

```text
python -m unittest discover -s tests
python scripts/verify_hoop_recovery.py
```

Verification needs the existing videos, adapted model and saved experiment
caches in `outputs/track_aware_retry_experiment_v1` and
`outputs/hoop_crop_retry_experiment_v1`. These local assets are intentionally
excluded from Git. It blocks detector creation and checks exact shot events and
tracking observations against the completed experiments.

## Development results

With the adapted detector, the integrated mode reproduces 31/44 correct practice
outcomes (70.45%) and 34/37 original-recording outcomes (91.89%). The comparison
uses the same practice-specific active-area and head filters as the experiment;
enabling this retry mode alone does not configure those filters. They must not
be treated as universal settings for other cameras.

The original retry implementation with this adapted detector gives 29/44 and
33/37 respectively. Tracking-aware retry alone had already recovered one
original shot; crop recovery adds two practice makes. The older detector's
separate original-recording reference remains 36/37.

Practice still contains five wrong, five unknown and three undetected attempts.
Missed-shot recall is 17/28 (60.71%). The footage has been used for development;
these are not independent generalisation results. No previously correct
outcomes were lost in this comparison. Inference overhead should be measured
before claiming real-time performance.

Historical frozen-candidate source hashes are intentionally not updated. They
will detect this pipeline source change. Keep those manifests and saved results
as historical references; do not rewrite their hashes to describe the new mode.
