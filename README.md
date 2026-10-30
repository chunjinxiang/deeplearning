# CourtVision

AAI3001 basketball shooting analytics: computer vision for detections/inputs and learned deep models for made/missed classification. Submission: November 29.

## Start here

There are **six active notebooks** under `notebooks/`: three shooting notebooks for the shooting teammate and three pose skeletons for the pose/form teammate.

| Notebook | Contents | Status |
|---|---|---|
| [shot_01_data_and_eda](notebooks/shot_01_data_and_eda.ipynb) | Sources, mining/labels, class balance, crop examples, feature caches | Current data workflow |
| [shot_02_modelling](notebooks/shot_02_modelling.ipynb) | Rule baseline, trajectory pilot, shared visual MLP/CNN, adaptation, tuning, planned fusion | Models trained; fusion planned |
| [shot_03_evaluation](notebooks/shot_03_evaluation.ipynb) | Public test, frozen own-footage test, failure cases, planned Grad-CAM/calibration/cross-camera checks | Saved tests; extensions planned |
| [pose_01_data_and_eda](notebooks/pose_01_data_and_eda.ipynb) | Data, EDA, preprocessing, fault injection | Teammate skeleton |
| [pose_02_modelling](notebooks/pose_02_modelling.ipynb) | Baselines, deep model, transformer, pretraining, comparator, tuning | Teammate skeleton |
| [pose_03_evaluation](notebooks/pose_03_evaluation.ipynb) | Final results, own footage, rehab transfer demo, failures | Teammate skeleton |

Use the existing `.venv-video` Jupyter kernel for shooting. Start each notebook with its setup cell; each has its own imports and project-root discovery. Default **Run All is review mode**: displays saved artifacts/plots and a few crop examples, with optional training/extraction/evaluation flags false. Missing generated results are identified rather than fabricated. Data EDA requires the existing curated manifests. No full-video inference or training is required for this reorganisation.

The visible model layers come from `courtvision/video_classifier.py`, which is also imported by the app skeleton. Training loops and experiment settings remain visible in notebook 02; reusable helpers and the historical Colab route remain available. Read the short evidence notes, run the notebooks, and write your own interpretation for Q&A. Assistant-prepared observations are not a claim that every teammate has independently run an experiment.

## Current evidence

| Experiment | Accuracy | Balanced accuracy | Scope |
|---|---:|---:|---|
| Original public-trained MLP | 69.68% | 69.64% | 2,025 reserved public clips |
| Original public-trained temporal CNN | 73.04% | 73.13% | Same public test, different model |
| Practice-adapted MLP | 78.26% | 72.32% | 23 same-visit development-validation attempts |
| Frozen practice MLP | 71.43% | 53.68% | 21 new same-visit test attempts; made recall 25% |

These classify known attempt windows, not automatic full-video shot detection. The frozen practice test is weaker than its raw accuracy suggests: always predicting missed scores 80.95% accuracy. The four-bin and fresh CNN experiments did not establish an improvement and remain visible in notebook 02. No learned model replaces the geometric pipeline automatically. Fusion, Grad-CAM, calibration, cross-camera testing, pose and a working app are not completed.

Current practice cache: 109 training + 23 development-validation attempts from one practice visit. The completed 21-shot test stays separate. The 31 reviewed public practice attempts (17 made / 14 missed) and their cache remain **unassigned candidates**; training reuse terms are unverified. The public indoor court overlaps with prior geometric development footage. Do not count it as a new-court test.

## Folder ownership

| Folder | Purpose / owner |
|---|---|
| `notebooks/shot_*.ipynb` | Shooting work |
| `notebooks/pose_*.ipynb` | Pose teammate; skeletons only |
| `courtvision/video_classifier.py` | Shared shooting model definitions; preserve checkpoint compatibility |
| `courtvision/` | Existing detection/tracking, evaluation and historical baseline modules; keep for reproducibility |
| `courtvision/pose/` | Reserved future namespace for pose implementation |
| `app/` | Dashboard/live-demo/deployment Python code; currently a placeholder |
| `data/`, `configs/` | Labels, manifests, source provenance and experiment settings |
| `videos/`, `outputs/`, `.cache/` | Local media, model runs and reusable features; excluded from Git |
| `scripts/`, `tests/` | Reusable preparation/training helpers and software checks |
| `archive/` | Original notebooks and earlier documentation, retained without deletion |
| `misc/` | Assignment brief and project reference material |

Use separate Git branches for shooting and pose. Pose changes should stay in its notebooks/namespaces; coordinate `app/main.py`, requirements and shared modules before edits. Disjoint ownership reduces conflicts but cannot guarantee conflict-free merges; pull/rebase and test the combined branch before integration.

## Historical workflow and reproducibility

The old mixed [Colab/local notebook](archive/notebooks/training/CourtVision_Video_Classifier_Colab.ipynb) is archived byte-for-byte, including comments and outputs. Earlier detection/scoring/trajectory notebooks are also preserved under [archive](archive/README.md). Their old internal path descriptions may refer to the previous layout; use the archive index to locate them. Do not Run All on historical notebooks.

Data files, model weights, configuration files and cached outputs were not moved. Hash-bound training inputs and the shared model source were not changed. Colab bundle creation remains `scripts/build_video_colab_bundle.py`; the original Colab workflow is available as history/reproduction, not a fourth active shooting notebook.

## Development and verification

Run from the project root with the video environment:

```powershell
& .\.venv-video\Scripts\python.exe -m unittest discover -s tests -p test_video_classifier.py -v
& .\.venv-video\Scripts\python.exe -m app.main
```

The app command currently identifies the shared model factory only; it is not inference or deployment. Review-mode notebook execution does not validate optional GPU training branches. Continue new experiments incrementally and save metrics, plots and the reason for accepting/rejecting each change.

Commit source, notebooks, reviewed annotation CSVs, manifests and small documentation. Exclude videos, weights, feature caches, virtual environments, generated output directories and ZIPs. Preserve historic weak results; do not invent improvements or claim synthetic results as real performance.

Next: finish the public-data use/split decision, then a justified learned-model training comparison. Follow the professor's priority: reliable detection and made/missed performance first. Pose/form is separately owned; do not expand shooting scope merely to fill planned sections. See the [assignment brief](misc/ProjectBriefing.pptx).
