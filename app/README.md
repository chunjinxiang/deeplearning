# Application workspace

Dashboard, live-demo and deployment Python code belongs here. This is a skeleton, not a working app.

- Run the placeholder from the project root with `python -m app.main` using the video environment.
- Import shooting models from `courtvision.video_classifier`; do not copy notebook classes into the app.
- Load a selected checkpoint with its label order, frame sampling, crop policy and normalization. Importing the same architecture alone is not enough for prediction parity.
- Model selection must show measured limitations. Do not present the weaker CNN as a reliable deployed alternative just because it is selectable.
- Pose teammate owns future `app/pose/` and `courtvision/pose/`; coordinate edits to `app/main.py` and shared dependencies before merging.
- Automatic attempt detection, learned outcome inference and pose feedback need separate, explicit interfaces. None is implemented by this placeholder.
