# tools/

Interactive and machine-specific tools. Each file's docstring says what it does.

| Group | Tools |
|---|---|
| **Labelling** | `label_session.py` (keyboard shot labelling), `label_release.py` (release frames), `review_shots.py` (mined-shot review), `shotannotation.py` (per-shot start/end and made/missed labeller, linked from the shooting notebooks) |
| **Demo machine** | `setup_demo_machine.md` (guide), `demo_pose_check.py` (CUDA / MPS / CPU check), `benchmark_laptop.py` (speed table), `check_dashboard_package.py` (bundle check) |
| **Exports** | `build_tensorrt.py` (TensorRT FP16 engines for the pose models), `train_m3.sh` (M3 pose fine-tune) |
| **Court backend** | `calibration_picker.py` (desktop calibration UI), `run_backend_demo.py`, `backend_walkthrough.py`, `backend_range_controls.py`, `demo_shot_event_integration.py` |
| **Figures** | `make_figures.py`, `make_gifs.py` (pose notebook figures and GIFs in `docs/figures/`), `make_progress_figures.py` (pose progress charts in `docs/figures/progress/` from saved results), `make_architecture_figure.py` (the architecture figure in `docs/figures/architecture/`, as editable PowerPoint shapes; needs python-pptx) |
