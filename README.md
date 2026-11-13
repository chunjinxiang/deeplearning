# CourtVision

CourtVision is an AAI3001 Computer Vision and Deep Learning university project for basketball video analysis. The current backend notebook combines manual court calibration, YOLO person detection, guarded homography tracking, multi-player mapping and optional shot-event visualization.

It maps players into **unitless coordinates relative to the paint**. The drawn basketball court is an illustrative template, not a measurement of the venue. The project also preserves experiments in detector adaptation, geometric scoring, court segmentation, keypoint CNNs and learned shot-clip classification.

## Run the final notebook

1. Open this repository in local VS Code and select the project's `.venv/Scripts/python.exe` notebook kernel. The notebook uses the existing CV environment and local detector at `notebooks/analytics/yolo11n.pt`; media and weights are not included in Git.
2. Open [13 - CourtVision Backend Integration Walkthrough](notebooks/backend/13_CourtVision_Backend_Integration_Walkthrough.ipynb). **Restart Kernel and Run All** builds the controls without opening a video or starting processing.
3. Choose **Run verified baseline** for the fixed IMG_3110 example, or **User-Provided Video > Choose your video** for an authorized local MP4/MOV. A new inference video does not need research-dataset registration.
4. Load a clear reference frame, click the four visible paint corners in the guided A-B-C-D order, preview and explicitly confirm calibration. New videos start without corner coordinates.
5. Run the selected inclusive range, initially up to 151 frames. Inspect raw/stabilized player results, video and exports. Shot Event import and the standalone chart are optional.

The [walkthrough guide](docs/COURTVISION_BACKEND_NOTEBOOK_WALKTHROUGH.md) explains calibration, ranges, recovery and exports. Native file/corner pickers require a local desktop kernel. Missing media or weights must be supplied through the documented project setup; the notebook does not download a model or train one.

## Main technical pipeline

```text
Selected video + source checks
  -> reference frame + four-corner preview/confirmation
  -> YOLO person boxes + guarded court registration/homography
  -> player association + raw/stabilized local coordinates
  -> visualization, JSON/CSV and video export
  -> optional Shot Event import/baseline + standalone 2D chart
```

| Component | Implementation |
|---|---|
| Notebook controls, frame ranges and corner picker | `tools/backend_walkthrough.py`, `backend_range_controls.py`, `calibration_picker.py` |
| Sessions, processing, local YOLO and HTTP adapter | `courtvision/backend/service.py`, `processor.py`, `detection.py`, `http_api.py` |
| Court Registration and Homography | [Package guide](courtvision/court_registration_v2/README.md): `core.py`, `video_tracking.py`, `workflow_policy.py` |
| Player association and temporal stabilization | `courtvision/player_identity.py`, `courtvision/backend/temporal.py` |
| Shot events, chart and export | `courtvision/backend/shot_events.py`, `shot_chart_rendering.py`, `rendering.py`, `playback.py` |

The internal `court_registration_v2` name remains for import and research-bundle compatibility. It does not denote another final model. The final backend uses manual calibration; the experimental court CNNs and segmentation model are not deployed as its initializer.

## Research and results

Start with the [01-13 notebook guide](notebooks/README.md), then read the [research storyline](docs/COURTVISION_RESEARCH_STORYLINE.md) and [experiments and evaluation](docs/COURTVISION_EXPERIMENTS_AND_EVALUATION.md). Numbering is a reading order; several experiments were parallel alternatives.

- Detector adaptation improved some development comparisons and worsened others. Detector metrics and shot-outcome accuracy are reported separately.
- The first court-keypoint CNN achieved 10% validation PCK@5%; conservative augmentation did not consistently improve generalization. Transfer learning improved mean validation error in its matched experiment but still produced unreliable corner identities.
- A recorded 151-frame backend demonstration preserved four simultaneous player identities. Its 615 accepted mappings out of 617 observations describe pipeline behavior, not ground-truth localization accuracy.
- The optional real-shot baseline recorded one UNKNOWN with no supported shooter/location. Reliable real Made/Missed accuracy and a fully validated teammate outcome model have not been established.

Exact splits, configurations, metrics, experiment distinctions and saved evidence are in the evaluation document. No result above is an arbitrary-new-video accuracy guarantee.

## Limits and data boundaries

All four corners must be visible and correctly identified; camera geometry, video quality and tracking must remain suitable. Failures stay unmapped and require explicit reinitialization. Extrapolation, uncertain floor contact, occlusion and ambiguous identities remain visible limitations. Player IDs are run-local continuity labels, not verified identities. H.264 export depends on an available local encoder; external playback remains available.

Protected, quarantined and excluded research assets remain restricted by source identity, including renamed copies/uploads. Inference sessions do not grant training or evaluation eligibility. Opening a video records source provenance without fabricating an explicit rights attestation.

## Documentation and teammate integration

| Need | Start here |
|---|---|
| Run the current tool | [Backend walkthrough](docs/COURTVISION_BACKEND_NOTEBOOK_WALKTHROUGH.md) |
| Read the research | [Notebook guide](notebooks/README.md), [storyline](docs/COURTVISION_RESEARCH_STORYLINE.md), [evaluation](docs/COURTVISION_EXPERIMENTS_AND_EVALUATION.md) |
| Connect a frontend | [Frontend/backend API](docs/COURTVISION_FRONTEND_API.md) |
| Integrate a shooting model | [Shot Event contract and chart integration](docs/COURTVISION_SHOT_EVENT_INTEGRATION.md) |
| Prepare research annotations | [Annotation guide](docs/court_landmark_annotation.md), [registration schema](docs/court_registration_v2/ANNOTATION_SCHEMA.md) |

Teammates can provide a `ShotOutcomeProvider` adapter or import data-only Shot Event JSON. The same source/run checks and conservative release-location rules apply. The separate [Colab classifier notebook](notebooks/training/CourtVision_Video_Classifier_Colab.ipynb) remains a training/research track; coordinate with its owner before changing it or running reserved evaluation.

`courtvision/` and `tools/` contain implementation; `notebooks/` contains the canonical reading sequence. `data/`, `models/` and `outputs/` retain source-bound datasets, checkpoints and run evidence. Historical experiment/development records are separated under `archives/documentation/`. The [documentation index](docs/README.md) lists the specialist guides without treating historical reports as current instructions.

For a lightweight navigation check from the project root:

```powershell
.venv\Scripts\python.exe -B -m unittest tests.test_notebook_story -v
```

Software checks establish behavior, not model accuracy. Keep videos, weights, environments and generated results out of Git; retain their local provenance and experiment associations.
