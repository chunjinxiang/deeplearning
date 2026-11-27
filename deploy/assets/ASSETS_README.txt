CourtVision frozen assets - 17 November 2026

Extract into the repository root (the folder containing app/ and live-demo/).
There is no enclosing CourtVision folder inside this ZIP. Preserve .cache/,
live-demo/, outputs/, and data/. This is an asset add-on, not the dashboard app.
Use with the compatible feature/live-pose-court checkout and its dependencies.

Includes the trained ball/hoop/player detector, frozen three-seed GRU and CNN
ensembles, their manifests/sampler/runtime helpers, YOLO11m pose detector,
three frozen pose pickle files, pose calibration/configuration, the provisional
10-reference navy-player profile, and the 20-second 720p sample video.
No training, model conversion or edits to source assets were performed.
The sample profile describes reference motion, not ideal/correct shooting form.

Evaluation:
- live-demo/assets/sample.mp4 is the portable 20-second development sample.
- data/independent_test/shot_ground_truth_v2.csv contains 44 reviewed attempts
  for practice_session_01_camera_a_first_330s.mov, not 44 shots in the sample.
- First 20 seconds: shot 1 made (source frames 52-81), shot 2 made (332-364),
  shot 3 missed (552-588). Review corrections are in shot_label_review_v2.csv.
- Source labels use the original roughly 30.0018 fps recording. Match via source
  timestamps when using the re-encoded 30 fps sample; do not treat predicted
  app events as ground truth. The third shot ends near the sample boundary;
  use the longer original for complete ending context/full regression testing.
- This is previously used development footage, not a fresh independent test.

Not included: full-length original recordings, the 4K 20-second input,
recorded-app result caches, dashboard source outside the asset runtime helpers,
or a Python environment. Those remain separate.

Every payload file is listed with its size and SHA-256 in ASSETS_MANIFEST.json.
Configuration and label CSVs retain their existing project-relative paths;
compare any locally modified files before replacing them when extracting.
