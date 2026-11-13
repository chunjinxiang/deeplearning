# CourtVision Final Naming and Repository Structure Review

Review date: 2026-11-14. Base commit: `91c8cab711fa3ad2f91a47d7f9a243c1e373e553` (`refactor: organize notebooks`). The working tree was clean at the start; the previous twelve notebook renames and previously edited backend notebook were already committed. This refinement preserves that work. No commits or pushes are part of this task.

## A. Naming problems found

- `notebooks/court_registration_v2/` exposed an internal development identifier as a research topic. The notebook validates reviewed annotations and conditional homography fitting; it does not introduce a second final model.
- `12_Reviewed_Half_Court_Calibration` could be read as a completed review result even though draft annotations and unverified dimensions deliberately block metric calibration. A validation-workflow title is more accurate.
- `Backend_MVP` understated the current integrated session, mapping, visualization and Shot Event workflow, while an unnumbered filename obscured its position as reading step 13. "Integration Walkthrough" describes the implementation without claiming model accuracy or a production deployment.
- `Early_Diagnostics` implied chronology without specifying the methods. The notebook consolidates feature inspection, synthetic classifier diagnostics, frame extraction and detector data preparation. Its new title states those functions without claiming a dedicated EDA or final model evaluation notebook.
- `archive/` and phase names needed context, not blanket relocation. The former contains canonical historical research, while phase identifiers link real experiments, manifests and snapshots. Root navigation previously grouped current `docs/` with historical `archives/` and did not clearly identify the runtime modules.

The review used the notebook index, research storyline, rename manifest, cleanup audit and inventory, canonical notebook source/saved evidence, active source references, builder/checker targets and Git state. The earlier cleanup reports remain unchanged historical records; their original paths resolve through the migration manifest.

## B. Changes implemented

| Previous canonical path | Final canonical path | Reason |
|---|---|---|
| `notebooks/archive/01_Early_Diagnostics_and_Data_Preparation.ipynb` | [notebooks/archive/01_Data_Preparation_and_Model_Diagnostics.ipynb](../../../notebooks/archive/01_Data_Preparation_and_Model_Diagnostics.ipynb) | Purpose-based title; notebook bytes unchanged |
| `notebooks/court_registration_v2/12_Reviewed_Half_Court_Calibration.ipynb` | [notebooks/court_registration/12_Court_Calibration_and_Homography_Validation.ipynb](../../../notebooks/court_registration/12_Court_Calibration_and_Homography_Validation.ipynb) | Describes annotation/calibration checks; notebook folder no longer exposes an internal version suffix |
| `notebooks/backend/CourtVision_Backend_MVP_Walkthrough.ipynb` | [notebooks/backend/13_CourtVision_Backend_Integration_Walkthrough.ipynb](../../../notebooks/backend/13_CourtVision_Backend_Integration_Walkthrough.ipynb) | Single numbered final backend entrypoint |

Step 12's opening title is now `12 - Court Calibration and Homography Validation`; step 13's is `13 - CourtVision Backend Integration Walkthrough`. Two Markdown cross-references in step 04 follow the step-01 rename. No executable notebook cell is edited. All other internal historical titles, outputs, figures, cell IDs, metadata and execution counts are retained.

The [CSV manifest](../../../docs/COURTVISION_NOTEBOOK_RENAME_MANIFEST.csv) keeps the original pre-numbering paths and maps them to current canonical files. Added `prior_*` fields record the intermediate canonical path, title, status, hash and notes; `refinement_*` fields record this task's base commit, before/after hashes, changed source-cell indices and rationale. Existing original hashes still identify the pre-numbering notebooks. Earlier audit inventories and experimental manifests are not rewritten.

Native PowerShell `Move-Item -LiteralPath` performed the moves after checking source hashes, destination absence and resolved workspace containment. The Git index is read-only in this environment; the previous task already established that `git mv` cannot create `.git/index.lock`. No staging or Git-index workaround was used. Git reports old paths as deleted and new paths as untracked until staging; each file remains present at its mapped destination. There is no duplicate final notebook.

## C. Final notebook reading order

Numbers indicate presentation order, not experiment timestamps or a Run All sequence. The detailed chronology, evidence and limitations remain in the [research storyline](../../../docs/COURTVISION_RESEARCH_STORYLINE.md).

| Step | Canonical notebook | Title decision and research role |
|---|---|---|
| 01 | [Data Preparation and Model Diagnostics](../../../notebooks/archive/01_Data_Preparation_and_Model_Diagnostics.ipynb) | Improved: names input preparation and synthetic/model diagnostics without implying all content happened first |
| 02 | [Detection Data and Threshold Experiments](../../../notebooks/archive/detection/02_Detection_Data_and_Threshold_Experiments.ipynb) | Retained: detection audits, threshold and preprocessing comparisons |
| 03 | [YOLO Training and Adaptation](../../../notebooks/archive/detection/03_YOLO_Training_and_Adaptation.ipynb) | Retained: actual Colab training/adaptation sections, a parallel model branch |
| 04 | [Shot Tracking and Scoring Experiments](../../../notebooks/archive/scoring/04_Shot_Tracking_and_Scoring_Experiments.ipynb) | Retained: scoring/tracking history plus separate trajectory-classifier comparisons |
| 05 | [Geometric Scoring Evaluation](../../../notebooks/archive/scoring/05_Geometric_Scoring_Evaluation.ipynb) | Retained: cached development replay and a distinct frozen same-session evaluation |
| 06 | [Shooting Analytics and Court Calibration](../../../notebooks/analytics/06_Shooting_Analytics_and_Court_Calibration.ipynb) | Retained: descriptive shot statistics, drawing, mask preparation and manual calibration; analytics is supported by its contents |
| 07 | [Player-to-Court Mapping](../../../notebooks/analytics/07_Player_to_Court_Mapping.ipynb) | Retained: source-specific calibration reuse and player projection |
| 08 | [Court Segmentation CNN Experiments](../../../notebooks/analytics/08_Court_Segmentation_CNN_Experiments.ipynb) | Retained: parallel automatic-calibration alternative; not the deployed calibration method |
| 09 | [Court Keypoint CNN Experiments](../../../notebooks/analytics/09_Court_Keypoint_CNN_Experiments.ipynb) | Retained: parallel heatmap/keypoint alternative, including transfer failures |
| 10 | [Integration Diagnostics](../../../notebooks/integration/10_Integration_Diagnostics.ipynb) | Retained: diagnostic companion to step 11, not necessarily its historical predecessor |
| 11 | [Video-to-2D Shot Chart Prototype](../../../notebooks/integration/11_Video_to_2D_Shot_Chart_Prototype.ipynb) | Retained: earlier integrated metric-court workflow; "Prototype" separates it from the current unitless backend |
| 12 | [Court Calibration and Homography Validation](../../../notebooks/court_registration/12_Court_Calibration_and_Homography_Validation.ipynb) | Improved: later annotation/geometry checks; validation is conditional, not a claim of verified pilot dimensions |
| 13 | [CourtVision Backend Integration Walkthrough](../../../notebooks/backend/13_CourtVision_Backend_Integration_Walkthrough.ipynb) | Improved: final reading step and current integrated tool |

[CourtVision Video Classifier Colab](../../../notebooks/training/CourtVision_Video_Classifier_Colab.ipynb) remains an unnumbered parallel track. Its ownership has not been confirmed, so its path and content are untouched. Its learned outcomes are not claimed to be deployed or accuracy-validated in the final backend.

## D. Final repository navigation

```text
README.md                                      start here; runtime module map
notebooks/
  README.md                                    complete 01-13 research guide
  archive/                                     canonical historical evidence
    01_Data_Preparation_and_Model_Diagnostics.ipynb
    detection/
      02_Detection_Data_and_Threshold_Experiments.ipynb
      03_YOLO_Training_and_Adaptation.ipynb
    scoring/
      04_Shot_Tracking_and_Scoring_Experiments.ipynb
      05_Geometric_Scoring_Evaluation.ipynb
  analytics/
    06_Shooting_Analytics_and_Court_Calibration.ipynb
    07_Player_to_Court_Mapping.ipynb
    08_Court_Segmentation_CNN_Experiments.ipynb   parallel alternative
    09_Court_Keypoint_CNN_Experiments.ipynb      parallel alternative
  integration/
    10_Integration_Diagnostics.ipynb
    11_Video_to_2D_Shot_Chart_Prototype.ipynb
  court_registration/
    12_Court_Calibration_and_Homography_Validation.ipynb
  backend/
    13_CourtVision_Backend_Integration_Walkthrough.ipynb
  training/
    CourtVision_Video_Classifier_Colab.ipynb     separate teammate track
courtvision/
  backend/                                     current session/API/mapping/shot layer
  court_registration_v2/                       stable internal import namespace
    README.md                                  Court Registration and Homography
    core.py, video_tracking.py, workflow_policy.py
tools/
  backend_walkthrough.py, backend_range_controls.py, calibration_picker.py
  court_registration_v2/                       retained builders/research tools
tests/
  test_notebook_story.py, test_backend*.py
  court_registration_v2/                       retained regression modules
docs/
  README.md                                    current guides versus historical records
  COURTVISION_RESEARCH_STORYLINE.md
  COURTVISION_NOTEBOOK_RENAME_MANIFEST.csv
  COURTVISION_FINAL_NAMING_REVIEW.md
```

Keeping the other notebook folders preserves local execution context, including analytics cells using `YOLO("yolo11n.pt")` beside their existing checkpoint. `archive/` truthfully denotes consolidated historical research; it is not disposable storage. `backend/` already describes the final integration layer. Moving these into `research/` or `final/` would add path churn without improving the numbered index. Step 12 discovers the project root from parent directories and keeps all import/data/output identifiers, so its one folder move is independent of those other namespaces.

## E. Court Registration naming decision

**User-facing term: Court Registration and Homography. Internal package migration: deliberately deferred.**

`courtvision/court_registration_v2/` contains both active geometry/tracking and research learners. `phase4.py:CODE_PATHS` records source filenames for bundle locks; `prepare()` digests them into `lock.json`, and bundle verification later checks them. Active backend contracts, service, processor, detection and admission modules import this package; historical source snapshots and research runners do too. `core.py` binds the genuine `data/court_registration_v2` schema/provenance tree. A complete package migration would need legacy-import and bundle-replay design, not a directory rename or a broad text replacement.

The package remains byte-for-byte unchanged for all Python files. A new [package README](../../../courtvision/court_registration_v2/README.md) provides functional navigation. No alias package, duplicate tracker, API change or schema migration was introduced. "v2" remains an implementation/provenance identifier; it is not a separate final deployed model.

The final backend still uses `LocalYoloDetector`, manual four-corner confirmation, `RegistrationTracker`, conservative player identity and temporal stabilization. It integrates Shot Event import, standalone charts and exports. The optional shot baseline and imported events do not certify a teammate Made/Missed model's accuracy. Unitless coordinates, extrapolation warnings, null failure mappings and explicit reinitialization retain their original semantics.

## F. Protected historical names

| Retained namespace or identifier | Why it stays |
|---|---|
| `courtvision/court_registration_v2/`, `tools/court_registration_v2/`, `tests/court_registration_v2/` | Import compatibility, source locks, research runners and regression entrypoints; only current notebook targets in five tools change |
| `data/court_registration_v2/` | Dataset/annotation/provenance identities, review state, exclusions, worklists and learning eligibility |
| `outputs/court_registration_v2/` | Historical executed notebooks, source snapshots, prepared bundles, validation records and checkpoint provenance |
| `docs/court_registration_v2/ANNOTATION_SCHEMA.md` | Actual schema reference and existing inbound links; only the current notebook launch path changes |
| `phase1`, `phase2_pilot_img3110`, `phase3a`, `phase3b_*`, `phase4*` | Distinct annotation, preparation, readiness and learning experiments; removing these labels would hide development history |
| `outputs/backend_mvp_20261110/` and other dated backend output folders | Existing runtime dependencies and historical baseline evidence; not current notebook titles |
| `rule_datum_edges_v1`, `paint_perimeter_v1`, Shot Event 1.0/1.1, notebook cell IDs containing `v2` | Real convention, schema, API or notebook compatibility identifiers |
| `archives/`, cleanup audits/inventories and historical documentation | Original paths, filenames, timestamps and experimental evidence |
| `notebooks/training/`, model weights and all dataset/checkpoint contents | Teammate ownership and research/data access boundaries |

Quarantined, excluded and protected held-out assets were not opened, renamed or reclassified. Source-provenance and renamed-upload checks remain enforced by unchanged code. Ordinary inference still grants no training/evaluation eligibility.

## G. References migrated

Existing files edited, in addition to the three notebook moves:

- `notebooks/archive/scoring/04_Shot_Tracking_and_Scoring_Experiments.ipynb`: two Markdown links to step 01.
- `README.md`: current entrypoint, reading paths, documentation index, folder roles and runtime module map.
- `notebooks/README.md`: final reading order, folder navigation and resolved backend/deferred package decisions.
- `notebooks/integration/README.md`: current backend link; prototype role unchanged.
- `docs/COURTVISION_RESEARCH_STORYLINE.md`: current paths and naming rationale; previous task's test/Git evidence explicitly labeled historical.
- `docs/COURTVISION_NOTEBOOK_RENAME_MANIFEST.csv`: original/intermediate/current path chain and preservation evidence.
- `docs/COURTVISION_BACKEND_NOTEBOOK_WALKTHROUGH.md`: current title and opening link; dated changed-file list retains its old filename.
- `docs/court_registration_v2/ANNOTATION_SCHEMA.md`: current step-12 launch path.
- `tools/court_registration_v2/build_notebook.py`: target path, opening display title and builder description; overwrite guard retained.
- `tools/court_registration_v2/check_half_court.py`, `check_phase1.py`: current notebook targets and the half-court checker's notebook-path allowance; historical execution assumptions unchanged.
- `tools/court_registration_v2/prepare_half_court_pilot.py`, `report_phase1.py`: notebook references in newly generated reports; existing reports untouched.
- `tests/test_notebook_story.py`: renamed/moved canonical paths, expanded navigation checks and actual backend control initialization from both working directories.

New files: this report, `docs/README.md` and `courtvision/court_registration_v2/README.md`.

No Python import changed. The existing module filenames already describe their functions; phase-specific names remain research identities. Current CLI helpers retain their command names. The Frontend API and Shot Event integration documents already reference stable services/contracts, so their interfaces and contents require no edit. Frozen launchers under `outputs/` retain original names and need the migration map for a deliberate replay; they are not current CLI entrypoints.

## H. Validation

**201 unique tests passed; no failures and no unresolved skips.** The actual runs were:

| Run | Result | Scope |
|---|---|---|
| `tests.test_notebook_story` | 6 passed in 4.268 s | Canonical numbering/uniqueness, active paths, navigation, builder target/overwrite guard, imports, actual backend control-cell execution from both working directories |
| Focused backend/geometry/workflow suite (15 modules below) | 195 discovered: 189 passed, 6 HTTP tests skipped in 14.802 s | Synthetic media processing, calibration, range controls, failure/null behavior, source restrictions, identity/stabilization, shots/charts, H.264, geometry/research guards and earlier prototype path checks |
| The six skipped HTTP methods, rerun with existing local validation dependencies | 6 passed in 2.432 s | Upload/session/calibration, shot provider/import/chart endpoints, OpenAPI, upload limits and protected reupload rejection |

The default notebook environment lacks optional FastAPI dependencies. The HTTP rerun used the already installed `outputs/backend_inference_validation_deps` through `PYTHONPATH`; no packages were installed. These were reruns of the six skipped methods, not six additional unique tests. The local H.264 encoding and full synthetic-video decoding test passed. Expected corrupt-container decoder warnings and a dependency deprecation warning did not fail the suite.

The 15-module suite loaded all eight `tests.test_backend_*` modules plus `tests.court_registration_v2.test_foundation`, `test_half_court`, `test_phase4`, `test_workflow_policy`, `test_research_registration`, `tests.test_video_paths` and `tests.test_video_workflow`, using `unittest.TestLoader` and `TextTestRunner`. This equivalent command reproduces all 201 tests with the optional dependencies available from the outset:

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:MPLBACKEND = 'Agg'
$env:PYTHONPATH = (Resolve-Path 'outputs/backend_inference_validation_deps').Path
$testModules = @(
  'tests.test_notebook_story',
  'tests.test_backend_calibration_ux', 'tests.test_backend_experience',
  'tests.test_backend_multi_shots', 'tests.test_backend_mvp',
  'tests.test_backend_range_controls', 'tests.test_backend_shot_integration',
  'tests.test_backend_video_inputs', 'tests.test_backend_walkthrough',
  'tests.court_registration_v2.test_foundation', 'tests.court_registration_v2.test_half_court',
  'tests.court_registration_v2.test_phase4', 'tests.court_registration_v2.test_workflow_policy',
  'tests.court_registration_v2.test_research_registration',
  'tests.test_video_paths', 'tests.test_video_workflow'
)
.venv\Scripts\python.exe -B -X utf8 -m unittest @testModules -v
```

Additional preservation and navigation checks:

- All **14 canonical notebooks** validate as notebook JSON/schema: **419 cells**, **286 executable cells**, **212 cells with saved outputs**. Eleven notebooks are byte-identical to the task-start copies, including step 01 and the teammate Colab notebook. The remaining three differ only in four Markdown source cells: step 04 cells 4 and 31, step 12 cell 0, step 13 cell 0 (zero-based indices).
- Deep JSON comparisons against base commit `91c8cab` confirm every executable cell, saved output/MIME payload, figure, execution count, cell ID and metadata value is unchanged. Byte hashes use the actual task-start working files; Git's normalized LF blobs can differ from CRLF working-file hashes without a content change.
- All **160 other existing Python files** under `courtvision/`, `tools/`, `scripts/` and `tests/` retain their byte hashes. Only five notebook-building/report/checker tools and the navigation test file change. All runtime detection, tracking, calibration, stabilization, rendering, Shot Event, API and protection modules remain byte-identical.
- The renamed step-13 notebook executes all control cells from the project root and `notebooks/backend/`. Startup is tested with display suppressed and fail-fast guards on media/model/session creation. Switching to Mode B opens no session until selection. This is real control-code execution, not a static source-string assertion; it is not a human VS Code interaction test.
- Step 12's actual setup prefix resolves the same project root from both the project root and its new folder, before output-directory creation. The builder is run only under a temporary root, produces matching canonical source cells, and refuses to overwrite an edited test fixture. Checkers' current path literals resolve. Historical real-image checker runs are intentionally excluded for the reasons in section I.
- The link sweep checked **184 local links** across eight current guides: **183 resolve**, and the sole missing target is the pre-existing Colab upload ZIP linked in the root README's separate training handoff. No new broken link was introduced; all canonical notebook links resolve.
- All **12,893 existing files** under `data/`, `outputs/`, `models/`, `archives/` and `.cache/` retain their paths, sizes and modification timestamps. The metadata-inventory SHA256 is `229d95bbc27e6cc2453419e01628775bf220603cc58a0969526981b04738c757`. This metadata check does not open protected media or model payloads. Both prior cleanup reports retain their byte hashes.
- Mode A's baseline path/hash/fixture logic and Mode B's selection/admission logic are unchanged. Synthetic tests cover empty new-video corners, preview/confirmation, source identity and mutation, renamed/reuploaded protected-source rejection, long-range acknowledgment, null failure outputs and explicit reinitialization. Research readiness tests assert that blocked preparation does not call training. Shot Event API/chart tests use generated fixtures and preserve raw player results.
- `git diff --check` passes, active imports resolve, and final Git status is reviewed. No training, protected/held-out decoding, real-video baseline rerun, package installation, commit or push occurred. Results establish naming integrity and software regression behavior, not new model-accuracy evidence.

### Final Git status and diff summary

The task changes **three notebook paths**, edits **14 other tracked files**, and adds **three documentation files**. All changes are unstaged. `git status --short --untracked-files=all` shows 14 `M` entries, three old-path `D` entries and six `??` entries (three moved notebooks plus three new guides/report). The fourteen modified tracked files have **152 inserted and 75 removed lines** in `git diff --numstat --diff-filter=M`.

Ordinary unstaged `git diff --stat` excludes untracked destinations and therefore also shows the old notebook bodies as removals. They have not been discarded: all three destinations exist and match the preservation checks above. Pairing those moves through the manifest shows no notebook content loss: step 01 is byte-identical, and steps 12-13 each change only one opening title line. The old notebook-only directory was removed only after it was verified empty. Historical data/output directories and Git's index remain untouched.

## I. Unresolved naming issues and limits

- **Deferred internal package migration:** `court_registration_v2` remains to preserve direct historical imports and source-lock/bundle compatibility. Tools/tests retain the matching namespace for those APIs and experiments. A separate compatibility project would be needed before changing it safely.
- **Blocked teammate rename:** `notebooks/training/CourtVision_Video_Classifier_Colab.ipynb` remains untouched pending confirmed ownership. No other work waits on that decision.
- **Historical replay paths:** old output scripts, inventory rows and saved widget/source strings retain original notebook names. Resolve them through the CSV manifest when intentionally replaying a historical run; no filesystem aliases or duplicate notebooks were created.
- **Legacy checkers:** `check_phase1.py` has an existing `NON-METRIC diagnostic only` output assertion not emitted by the later half-court notebook; `check_half_court.py` assumes a phase-specific Git diff and protected-file snapshot. Their target paths are migrated, but their real-image/GUI execution and old report-writing behavior are not part of this task. The builder is validated in a temporary directory instead.
- **Prior missing assets/portability:** historical recovery bundles and the earlier Colab upload ZIP already absent in the previous audit were not recreated. Old workstation paths and historical weight paths remain as evidence. The refinement does not claim that every research notebook can Run All on this machine.
- **Accuracy and interaction:** automated software checks do not establish real-world player/shot accuracy or new human mouse testing in VS Code. New-video mapping still requires visible corners, suitable geometry/video quality and passing tracking checks.

The previous backend rename blocker is resolved; its code and saved state are preserved in the single numbered entrypoint. No dataset, annotation, model/checkpoint, access policy or historical output was modified or renamed.
