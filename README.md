# CourtVision

Open **`deeplearning.ipynb`** for training, all three demos, settings, plots and the results table. There are no separate project Python scripts to run.

## Simple structure

```text
deeplearning/
  deeplearning.ipynb         # Main notebook: training + demos
  best.pt                   # Your uploaded YOLO checkpoint
  my_basketball_video.mp4    # Your uploaded video
  basketball_dataset.zip    # Original training dataset
  data/                     # Raw samples, labels and prepared training data
  outputs/                  # Training runs, videos, plots and metrics
  requirements.txt
  README.md
  previous_version.zip      # Original notebook, scripts, configs and tests
```

Your presentation and diagram are also kept. `.venv`, `.cache` and `.git` are environment/cache/version-control folders; you do not need to edit them.

## Open and run

1. Open `deeplearning.ipynb` in VS Code and select `.venv/Scripts/python.exe` as its kernel.
2. Run all cells. The default settings show the saved trajectory result and run the pose and court-mapping examples.
3. Change settings in the relevant notebook section when needed. Implementation cells are collapsed by default.

If setting up a new environment:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For Colab, upload the notebook, `best.pt`, video and dataset ZIP together. Enable `INSTALL_PACKAGES` for dependencies and `DOWNLOAD_SAMPLE_DATA` for the SPL/TrackID samples. Existing local `outputs/` must also be uploaded to view saved trajectory results; otherwise choose `TRAJECTORY_MODE = "infer"`.

## Use the NVIDIA GPU locally

Select `.venv/Scripts/python.exe` as the notebook kernel, then **restart the kernel** after any PyTorch installation. Run section 1: it prints the PyTorch version, CUDA availability and selected GPU name. `Device: 0` means the first NVIDIA GPU; `Device: cpu` means CPU fallback.

To recreate the CUDA 13.0 environment for this computer's RTX 5070 Ti, close notebook kernels using the environment and run this from the `deeplearning` folder:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade "torch==2.14.1+cu130" "torchvision==0.29.1+cu130" --index-url https://download.pytorch.org/whl/cu130
```

This follows the [official PyTorch CUDA installation method](https://pytorch.org/get-started/locally/) and its [Blackwell/CUDA guidance](https://pytorch.org/blog/pytorch-2-12-release-blog/). The installed NVIDIA driver 617.14 meets the CUDA 13.0 requirement.

GPU selection is automatic for YOLO training (`TRAIN_YOLO = True`) and fresh inference (`TRAJECTORY_MODE = "infer"`). The default `saved` mode displays existing results. Pose comparison, homography, video decoding and plotting continue to use CPU routines.

## Train directly in the notebook

In **section 2**, set `TRAIN_YOLO = True`, then run from the top. This prepares the three-class dataset (`ball`, `hoop`, `player`) and trains YOLO11n for 30 epochs. Change the epochs, batch size and image size in that same settings cell.

New checkpoints go into `outputs/training/`; the notebook uses the new best checkpoint for subsequent demos. Your uploaded root `best.pt` stays unchanged. A GPU is used when the installed PyTorch build supports CUDA. The pretrained `yolo11n.pt` may be downloaded on the first training run.

Set `EVALUATE_DETECTOR = True` for validation/test detection metrics. Training and detector evaluation are disabled by default to keep ordinary notebook runs quick.

| Section | What it does | Main setting |
|---|---|---|
| 2: YOLO | Prepare data, train and evaluate the detector | `TRAIN_YOLO` |
| 3: Trajectory | View saved results, replay detections, or run fresh YOLO inference | `TRAJECTORY_MODE` |
| 4: Pose | Build a same-player reference profile and compare a held-out trial | `REFERENCE_TRIALS`, `TEST_TRIAL` |
| 5: Location | Fit a court homography and map player floor contacts | `CALIBRATION` |
| 6: Results | Display the three results and run quick checks | No extra configuration |

Replay saves to `outputs/trajectory_replay/`, preserving the original detection cache. Fresh inference saves to `outputs/trajectory/`. For a short experiment, choose a separate `TRAJECTORY_OUTPUT` folder before running.

Only YOLO involves neural-network training here. Pose fits a reference from supplied SPL 3D keypoints; court mapping estimates a homography from corresponding floor points. All three workflows live in the notebook.

## Verified results and limits

- Uploaded video: 3,378 frames; 28 shot candidates, with 19 predicted made and 9 unknown. These are heuristic predictions; shot accuracy needs independent human labels.
- SPL P0001/T0008: angular DTW distance **8.266 degrees**, consistency **0.9541** against T0002/T0005/T0007. Consistency is not outcome accuracy or a universal form grade.
- TrackID indoor preview: a manually selected player box mapped using published floor landmarks. The calibration fit residual is not independent player-location accuracy.

The notebook was executed successfully, and its dataset preparation and full cached video replay were checked. A new 30-epoch training run was not performed during restructuring.

The earlier implementation, original notebook outputs and regression tests are recoverable from `previous_version.zip`, which includes a SHA-256 manifest. The active notebook does not import code from that archive.
