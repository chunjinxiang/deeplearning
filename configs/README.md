# configs/

Settings and frozen experiment manifests. The frozen manifests record hashes of the inputs they were run with, so change a setting only for a new, named experiment.

| File | Used by |
|---|---|
| `pipeline.json` | Tracker, shot proposer, feature and inference settings (`courtvision/core.py`, `pipeline.py`) |
| `practice_candidate_v2.json`, `scoring_candidate_v1*.json`, `hoop_crop_candidate_v1.json` | Historical geometric-scoring candidates and hoop-crop recovery |
| `video_classifier_v1.json` | Image classifier (ResNet18 + heads) training on Basketball-51 |
| `notebook_paths.example.json` | Template for `.local-notebook-paths.json`: local SAM 2 asset folders for notebook reproduction |
