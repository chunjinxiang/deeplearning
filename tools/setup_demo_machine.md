# Setting up a demo machine for the live pose app

For the demo laptop (RTX 4060, with an RTX 3060 laptop as backup) or any other machine. About 30 minutes, plus 5-15 minutes for TensorRT on an
NVIDIA machine. Nothing here changes a model or a result: every file you copy is a frozen model, checked by its hash when the app loads it.

## 1. Clone and make the environment

Use **Python 3.13.7** and install the **exact versions** in `requirements/requirements-pose.lock.txt`. They are the environment the scorers were frozen
in, and `frozen.load`'s fingerprints depend on them: numpy 2.2.6 instead of 2.5.3 changed V1 upper's fingerprint. The app prints a warning
at start if anything installed differs from the lock (`app/pose/environment.py`).

```
git clone <the CourtVision repository> courtvision
cd courtvision
git checkout pose/app
python -m venv .venv-pose
.venv-pose\Scripts\activate       # Windows; on Linux or macOS: source .venv-pose/bin/activate
```

| Machine | Install | Notes |
|---|---|---|
| NVIDIA laptop or PC | `pip install -r requirements/requirements-pose.lock.txt --extra-index-url https://download.pytorch.org/whl/cu130` | the freeze's torch build (2.14.1+cu130). It needs NVIDIA driver **580 or newer**: update the RTX 4060 / 3060 laptop's driver first |
| CPU only, or the cloud | `pip install -r requirements/requirements-pose.lock.txt --extra-index-url https://download.pytorch.org/whl/cpu` | the app warns that the torch build is `cpu`; the lock's TensorRT is installed but unused |
| Apple silicon | `pip install -r requirements/requirements-pose.lock.txt` | TensorRT is skipped; the app warns about the torch build |

```
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -c "from app.pose import environment; print(environment.warning() or 'environment matches the lock')"
```

On an NVIDIA machine, the first line must print `2.14.1+cu130 True`. If it prints `False`, the driver is older than 580 or the CPU build got
installed. The second line must say the environment matches the lock (on a CPU-only machine, only the torch build differs).

Don't install anything else into `.venv-pose`. The export tools need an older numpy, so they have their own environment (section 3), and
Ultralytics' automatic installs are switched off (`courtvision/pose/__init__.py`).

## 2. Copy the model files

These aren't in git. Copy them from the project PC into the **same paths** in the clone, with any USB drive or shared folder. Each is checked
by its sha256 when the app loads it; a missing file makes the app warn and fall back, as noted.

| File | Size | Needed for | sha256 (first 16) | Without it |
|---|---|---|---|---|
| `outputs/pose/models/frozen/v1-upper.pkl` | 72 MB | the default score (v1-upper) | `f494fd832bc6cad0` | falls back to `upper` (A) |
| `outputs/pose/models/frozen/v1-upper-plus-a.pkl` | 73 MB | `--scorer deep` | `d92db7553a065f79` | falls back to `upper` (A) |
| `outputs/pose/models/upper_final_a.pkl` | 1.3 MB | `--scorer upper`, and the fallback | | rebuilt from SPL, which a laptop doesn't have |
| `outputs/pose/models/upper_final_lower.pkl` | 0.05 MB | the legs bar | | as above |
| `outputs/pose/models/b2_final.pkl` | 2.1 MB | identity and `--scorer b2` | | as above |
| `.cache/models/distill-own-trackid-960.pt` | 6 MB | `lite-court`, the default for video files | `2aff9b54a2db6395` | falls back to `lite-general` |
| `outputs/pose/profiles/*.json` and `*.npz` | small | players already enrolled (optional) | | players enrol again in the app |
| `outputs/pose/distill/replay_clips/practice_session_02_first_180s_1080p.mp4` | | the 2-minute check below (optional) | | use any 1080p clip |

Stock `yolo11n-pose.pt`, `yolo11m-pose.pt` and `yolo11x-pose.pt` (for `--model max`, 118 MB) download on first use (internet needed once). To
avoid that, also copy them from `.cache/models/`. The scores' mappings and the frozen hashes are committed (`data/pose/`), so nothing else is needed.

## 3. Optimised pose models

Exports are built in an environment of their own, `.venv-export` (`requirements/requirements-export.txt`), never in `.venv-pose`. nncf (OpenVINO INT8)
needs numpy below 2.3, which would change the app's environment. openvino, onnxruntime and tensorrt are the same versions in both, so the
app loads what the export environment builds.

```
python -m venv .venv-export
.venv-export\Scripts\python -m pip install -r requirements/requirements-export.txt --extra-index-url https://download.pytorch.org/whl/cu130
```

On an NVIDIA machine, build the TensorRT engines. An engine only runs on the GPU and TensorRT version it was built with, so it can't be copied
from another machine:

```
.venv-export\Scripts\python tools/build_tensorrt.py
```

It builds 6 engines into `.cache/models/exports/`, including `--model max` (yolo11x-pose at 1920 px, the slowest to build), and prints, for each, its keypoint difference from PyTorch on 20 frames. It should be about
0.001 box heights, with all people matched.

On a CPU-only machine, make the ONNX and OpenVINO models instead. Or copy the whole `.cache/models/exports/` folder from the project PC, except
the `.engine` files.

```
.venv-export\Scripts\python -m courtvision.pose.export pose
```

## 4. Two-minute check

**The same check on every demo machine** (`tools/demo_pose_check.py`, about 5 minutes): the NVIDIA laptop, a Mac or a CPU-only machine.

```
python tools/demo_pose_check.py --json demo_check_<machine>.json      # --device auto: CUDA, else MPS, else the CPU
```

It prints one table with a PASS or WARN for each row, and `--json` saves the table to send back. All machines run the same
settings, so their tables compare.

| Row | PASS when | What a WARN means |
|---|---|---|
| Pose speed, stock Accurate (PyTorch) at 1280, 960 and 640 px, on 1280x720 frames | 20 FPS or more | live video drops frames; a video file still plays at real time |
| V1 upper scoring time per shot | 50 ms or less | the score card comes later than 0.5 s after the release |
| Score parity: 20 committed old own shot windows against the project PC's CUDA scores | every score within 1 point | see "About parity" in "Mac (Apple Silicon)" below |

- **Options:** `--device cuda`, `mps` or `cpu`, or several, such as `--device mps cpu`; `--clip <court video>` if the replay clip
  (section 2) isn't copied.
- **The pose speed is PyTorch:** on an NVIDIA laptop the app can also use TensorRT, which is faster; see the benchmark below.
- **Parity on an NVIDIA GPU:** both machines run MotionBERT in bf16 there, so it should pass with room to spare.

Then the speed of every backend, and a try in the app:

```
python tools/benchmark_laptop.py --frames 100
python -m app.pose.live_demo --source 0 --backend tensorrt            # NVIDIA laptop, webcam
python -m app.pose.live_demo --source 0 --backend openvino --device cpu   # CPU only
```

The benchmark prints FPS per model and backend, and the scoring time per shot. On the project PC the table is in `pose_03` section 8. In the
app, stand in view, press E to enrol and take a few shots: each gets a 0-100 card within about half a second of release. The first line the
app prints names the model, backend and device it actually uses. A fallback is also printed as a warning.

## Which options to use

| Machine | Command |
|---|---|
| NVIDIA laptop | `--backend tensorrt` (`--device auto` picks CUDA) |
| CPU only | `--backend openvino --device cpu`; add `--int8` with a Lite model for more speed |
| Apple silicon | `--model accurate --device mps` (PyTorch backend, 1280 px): see "Mac (Apple Silicon)" below |

On the project PC's CPU, `--backend onnx` was 3-4 times slower than PyTorch for the pose model, so don't use it on a CPU. OpenVINO was about as fast as PyTorch, and OpenVINO INT8 1.2-2 times as fast. Accurate (1280) runs at about 2-3 FPS on a CPU, which is too slow for live use there.

With `--backend onnx` or `openvino`, `--scorer deep` also runs its MotionBERT through ONNX Runtime: it passed the score check (at most 0.5
points from PyTorch on 50 old own shots, `pose_03` section 8). The default v1-upper didn't (up to 1.17 points), so it always runs MotionBERT on
PyTorch. That difference comes from the GPU's bf16, not from the export: ONNX and PyTorch on the CPU give the same scores. So **any CPU-only
machine scores v1-upper up to about 1 point away from the GPU** where the final tests ran.

The app's default stays `--backend torch`, so with no options it behaves exactly as tested.

## Mac (Apple Silicon)

For a demo on a Mac with an M-series chip. The pose model runs on the GPU through MPS, or on the CPU. There is no TensorRT, ONNX or
OpenVINO step. Nothing here changes a model, a mapping or a score.

**1. Environment.**
- Use Python 3.13.7, as in section 1: `python3.13 -m venv .venv-pose`, `source .venv-pose/bin/activate`, `pip install -r requirements/requirements-pose.lock.txt`.
- The lock's torch 2.14.1 from PyPI includes MPS, and TensorRT is skipped on macOS. The app's warning that the torch build differs from the
  project PC's is expected.
- Check: `python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"` must print `2.14.1 True`.

**2. Model files.** Copy them as in section 2. For scoring you need at least:
- `outputs/pose/models/frozen/v1-upper.pkl`;
- `outputs/pose/models/b2_final.pkl`, `upper_final_a.pkl` and `upper_final_lower.pkl`;
- `.cache/models/yolo11m-pose.pt` (42 MB, sha256 starting `29b17eaf3a3117cb`; it downloads on first use if missing);
- optionally, the replay clip `outputs/pose/distill/replay_clips/practice_session_02_first_180s_1080p.mp4`, which the check below uses for
  pose speed.

**3. The check:** the demo check of section 4, on the Mac's GPU and its CPU (about 5 minutes):

```
python tools/demo_pose_check.py --device mps cpu --json demo_check_mac.json
```

**About parity:**
- MotionBERT runs in bf16 only on CUDA, so a Mac (MPS or CPU, fp32) can differ by about 1 point for that reason alone. On the project PC's
  own CPU, the same 20 shots differ from CUDA by at most 0.85 points.
- The row also prints the difference from that CPU result. If it is near 0, a WARN is only that known effect.
- If the difference from the CPU result is large too, the Mac scores differently: report it and don't show scores in the demo.

**4. Which input size.**
- Score at 1280 px, the validated size: `--model accurate` (1280 by default) with `--device mps`.
- Smaller sizes change the scores a lot, measured on the project PC (`data/pose/resolution_check.json`; old own footage, the same shots and
  enrolment, V1 upper):

| Stock Accurate | Usable shots of 102 | Mean score change from 1280 px | Spearman with 1280 px | Arm-fault AUC (1280 px on the same shots) |
|---|---|---|---|---|
| 1280 px, extracted again | 100 | 0.35 points | 0.999 | 0.583 (0.583) |
| 960 px | 100 | 13.2 points (7.1 lower on average) | 0.80 | 0.578 (0.583), CI of the difference -0.033 to +0.022 |
| 640 px | 95 | 16.0 points | 0.64 | 0.546 (0.581), CI of the difference -0.058 to -0.016 |

- So 960 and 640 px give different scores from the ones that were tested, and 640 px finds the injected arm faults less well. Use them only
  to show the skeleton, as the dashboard's 640 px preview does, never for a score.
- If MPS doesn't reach 20 FPS at 1280 px, use a recorded video (`--source <file>`, which keeps real time by dropping frames) rather than a
  smaller size.

**5. Commands.**
- Video file: `python -m app.pose.live_demo --source <clip> --model accurate --device mps`.
- Camera: `python -m app.pose.live_demo --source 0 --model accurate --device mps`.
- `--model max` is for an NVIDIA GPU; it would be far too slow here.
