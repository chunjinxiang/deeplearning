# Application workspace

Dashboard, live-demo and deployment Python code belongs here. This is a skeleton, not a working app.

- Run the placeholder from the project root with `python -m app.main` using the video environment.
- Import visual shooting models from `courtvision.video_classifier` and frozen trajectory GRUs from `courtvision.trajectory_classifier`; do not copy notebook classes into the app.
- Load a selected checkpoint with its label order, frame sampling, crop policy and normalization. Importing the same architecture alone is not enough for prediction parity.
- Model selection must show measured limitations. Do not present the weaker CNN as a reliable deployed alternative just because it is selectable.
- Pose teammate owns future `app/pose/` and `courtvision/pose/`; coordinate edits to `app/main.py` and shared dependencies before merging.
- Automatic attempt detection, learned outcome inference and pose feedback need separate, explicit interfaces. None is implemented by this placeholder.

## Offline shooting review

The dashboard entry point remains a skeleton. A separate shooting review tool now runs with `python -m app.shooting.review_video --models both` from the project root. Use `--models prior` or `--models expanded` to render one frozen GRU. It reuses the evaluated automatic-window caches and verifies predictions against the notebook; it does not yet analyse arbitrary new uploads.

The shared scorer has regression checks against 170 saved predictions. Run `python -m unittest discover -s tests -p test_trajectory_classifier.py -v` with the local experiment artifacts available. The renderer dependency is in `app/shooting/requirements.txt`.

The video is labelled offline replay: bidirectional SAM uses future frames. Report cached-trajectory scoring time separately from detection/tracking and rendering. A full real-time benchmark has not been established. Generated videos and track caches stay under ignored `outputs/`. The pose workspace and `app/main.py` are unchanged.
