# CourtVision documentation cleanup report

Working audit, 14 November 2026. This is a maintenance record, not required student reading. Start with the [project overview](../README.md), [notebook guide](../notebooks/README.md), [research storyline](COURTVISION_RESEARCH_STORYLINE.md) and [experiments and evaluation](COURTVISION_EXPERIMENTS_AND_EVALUATION.md).

The working tree was clean at task start, commit `053d288895796fdead861447fc42123babbbb6ef`. Decisions used current Markdown contents, source/notebook references, saved results, configuration files and Git history; older cleanup classifications were supporting evidence, not automatic deletion permission. No training, inference, protected-media decoding, commits or pushes were performed.

The [cleanup manifest](COURTVISION_DOCUMENTATION_CLEANUP_MANIFEST.csv) classifies **all 48 original project-owned Markdown files** individually. Its 52 rows also include four new documents; moved audits remain on their original rows. Fields cover purpose, unique information, research value, dependencies/incoming links, outdated statements, overlap, reproduction role, Git recovery, ownership/protection, confidence, hashes and exact preservation/link rewrites. It is an explicit cleanup manifest, not a new application dependency.

## A. Counts and scope

| Scope | Before | After |
|---|---:|---:|
| All Markdown files present locally, including ignored dependencies | 118 | 115 |
| Project-owned Markdown across the repository | 48 | 45 |
| Markdown under `docs/`, recursively | 21 | 13 |
| Environment/vendor/publisher Markdown, excluded and untouched | 70 | 70 |

Seven standalone notes were consolidated into **two** full-text research collections. Three audits were relocated, not discarded. A new evaluation summary and this requested report account for the other two additions: `48 - 7 + 2 + 2 = 45`. The substantial reduction is in the visible `docs/` directory and duplicated introductory text, not in deletion of research evidence.

The 70 exclusions are 55 environment/package Markdown files, 11 under `outputs/backend_inference_validation_deps/`, three publisher/source files under `outputs/yolo11_court_feasibility_20261108/sources/`, and the official KaliCalib README under `outputs/court_registration_v2/research_registration_baseline_20261109/official/`. These are not project-authored cleanup candidates.

Final classifications of the original 48: seven ESSENTIAL_PROJECT_DOCUMENTATION, four ESSENTIAL_INTEGRATION_CONTRACT, 20 VALUABLE_RESEARCH_EVIDENCE, six HISTORICAL_ARCHIVE, seven SAFE_TO_DELETE after consolidation, and four NEEDS_REVIEW retained unchanged. The seven removed notes also record their initial MERGE_INTO_ANOTHER_DOCUMENT classification.

## B. Essential documents retained

| Document | Distinct purpose and decision |
|---|---|
| `README.md` | Short overview, technical pipeline, local quick start, honest results/limits and teammate integration |
| `notebooks/README.md` | Complete 01-13 reading order, folder roles and separate teammate track |
| `docs/README.md` | Small current/specialist/history index with direct notebook 13 access |
| `docs/COURTVISION_RESEARCH_STORYLINE.md` | Verified chronology, parallel alternatives and adoption decisions |
| `docs/COURTVISION_EXPERIMENTS_AND_EVALUATION.md` | New precise synthesis with split/configuration/result distinctions and original evidence links |
| `docs/COURTVISION_BACKEND_NOTEBOOK_WALKTHROUGH.md` | Current user steps for selection, calibration, range, processing, shots and export |
| `notebooks/integration/README.md` | Earlier prototype Q1-Q15 instructions and stage gates; distinct metric-court workflow |
| `courtvision/court_registration_v2/README.md` | Stable package/import roles; only its archived naming-report link changed |
| `docs/COURTVISION_FRONTEND_API.md` | Active session/upload/calibration/HTTP contract, byte unchanged |
| `docs/COURTVISION_SHOT_EVENT_INTEGRATION.md` | Active teammate/event/chart contract, byte unchanged |
| `docs/court_registration_v2/ANNOTATION_SCHEMA.md` | Research schema and review/geometry protocol used by builders, byte unchanged |
| `docs/court_landmark_training_preparation.md` | Release/preprocessing consumer contract; builder emits this path, byte unchanged |

Five additional research guides retain distinct purposes: `court_landmark_annotation.md` preserves labeling/sampling semantics; `court_landmark_transfer_learning.md` is the independent expanded-release protocol linked by its report builder; `court_landmark_cnn_diagnosis.md` is the complete diagnosis linked from its original report wrapper; `hoop_recovery.md` is referenced by notebook 02 and retains retry/cache reproduction details; the new evaluation summary brings these strands together without replacing their source evidence. The first four existing guides are byte unchanged.

The annotation and registration schemas describe different workflows. They were not merged or silently reconciled. No API contract, readiness gate or source-permission rule was edited.

## C. Consolidations and destinations

| Original path | Preserved destination |
|---|---|
| `docs/court_landmark_cnn_experiment.md` | [CNN records: first run](../archives/documentation/research/Court_Landmark_CNN_Records.md#first-cnn) |
| `docs/court_landmark_cnn_v2.md` | [CNN records: augmentation comparison](../archives/documentation/research/Court_Landmark_CNN_Records.md#augmentation-comparison) |
| `docs/q11_frame_range_validation.md` | [Integration records: full-range scoring](../archives/documentation/research/Integration_Validation_Records.md#full-range-scoring) |
| `docs/shooter_identity_validation.md` | [Integration records: shooter identity](../archives/documentation/research/Integration_Validation_Records.md#shooter-identity) |
| `docs/new_video_workflow_validation.md` | [Integration records: new-video validation](../archives/documentation/research/Integration_Validation_Records.md#new-video-workflow) |
| `docs/video_file_management.md` | [Integration records: file management](../archives/documentation/research/Integration_Validation_Records.md#video-file-management) |
| `docs/stage_prerequisites_validation.md` | [Integration records: stage prerequisites](../archives/documentation/research/Integration_Validation_Records.md#stage-prerequisites) |

The complete previous `notebooks/integration/README.md` was additionally preserved as [the prototype guide before cleanup](../archives/documentation/research/Integration_Validation_Records.md#prototype-guide-before-cleanup), before shortening its current instructions. The current file remains in place.

Each archival section retains the full source body, including commands, numeric tables, limitations and historical test counts. Only relative Markdown link destinations were rebased or redirected to another preserved section. Historical results were not rephrased inside these records. The current evaluation summary clearly identifies them as earlier experiments.

The root README, notebook guide, storyline and walkthrough were shortened rather than copied into another new archive: their historical versions remain in Git, their precise scientific evidence remains in the original notebooks/reports, and their current operating instructions remain in the retained guides.

## D. Safely removed standalone files and recovery

**Exactly the seven original paths in section C were removed as redundant standalone notes.** Each is project-owned and tracked at the task-start commit. All seven removal conditions passed:

1. None is teammate-owned, a protected dataset artifact or an external contract.
2. Active Python, notebooks, builders and current documentation no longer require the old path.
3. The complete body and unique findings are retained in an identified archive section.
4. Git recovery and the archival body were verified before removal.
5. Incoming links were reviewed; current links and archival relative links were repaired.
6. Only Markdown paths changed; no gate, manifest defining data eligibility, annotation, checkpoint or scientific artifact changed.
7. The manifest records HIGH confidence and the evidence for each decision.

All ten old paths removed from `docs/` were checked individually for containment, `.md` extension, task-start SHA-256, archive SHA-256 and a recoverable Git blob. There was no wildcard, recursive or directory-wide deletion. Three of these ten are relocations in section E.

Recovery commit: `053d288895796fdead861447fc42123babbbb6ef`. The manifest records each exact `recovery_git_path` and the original checkout SHA-256. For example, read the original without changing the working tree:

```powershell
git show 053d288895796fdead861447fc42123babbbb6ef:docs/court_landmark_cnn_v2.md
```

To deliberately restore that old tracked path later, `git restore --source=053d288895796fdead861447fc42123babbbb6ef --worktree -- docs/court_landmark_cnn_v2.md` restores it without staging. This command was **not** run during cleanup. Use the corresponding exact path for any other source. Archived readable copies are available now; Git also retains the original link spelling and line-ending-normalized content.

## E. Development archives

| Old path | New path and reason |
|---|---|
| `docs/COURTVISION_COMPLETE_PROJECT_AUDIT.md` | [Development archive](../archives/documentation/development/COURTVISION_COMPLETE_PROJECT_AUDIT.md): unique dated architecture/research findings; some statements predate the final backend |
| `docs/COURTVISION_REPOSITORY_CLEANUP_AUDIT.md` | [Development archive](../archives/documentation/development/COURTVISION_REPOSITORY_CLEANUP_AUDIT.md): detailed inventory/disposition evidence; not a student quick start |
| `docs/COURTVISION_FINAL_NAMING_REVIEW.md` | [Development archive](../archives/documentation/development/COURTVISION_FINAL_NAMING_REVIEW.md): notebook rename/namespace decisions and their prior validation ledger |

The first audit is byte-identical at its new path. The other two differ only in relative link destinations. Their dated statements and old-path tables remain historical facts rather than being globally rewritten.

Existing `archives/documentation/Phase5_README.md` and `README_before_workflow_cleanup_2026-10-29.md` remain unchanged. All original `data/` and `outputs/` Markdown remains in its source bundle, including reports, visual reviews and the transfer experiment's frozen source copy. The latter is an intentional provenance duplicate, not a second current guide.

The older JSON/CSV dependency inventory, repository cleanup inventory and notebook rename manifest remain unchanged in `docs/` as historical snapshots. Their old-path strings are not live imports; the new cleanup manifest maps this task's relocations.

## F. Manual-review blockers and retained limitations

Four untracked before-change snapshots remain NEEDS_REVIEW:

- `outputs/integration/ball_debug/source_before/notebooks/integration/README.md`
- `outputs/integration/full_segment_validation/before/notebooks/integration/README.md`
- `outputs/integration/notebook_rebuild_validation/before/notebooks/integration/README.md`
- `outputs/integration/viewer_validation/source_before/notebooks/integration/README.md`

They contain different historical settings, belong to saved validation bundles, and have neither verified independent recovery nor an established bundle-retention decision. Current documentation supersedes their operating instructions, but that is insufficient evidence for deletion. An owner can decide retention after checking the associated before/after artifacts and arranging recovery.

Local data/output reports are often ignored by Git. They were retained rather than treating Git absence or repeated summary numbers as deletion permission. Their links resolve in this existing workspace; a fresh clone requires the authorized local artifacts.

Fourteen pre-existing broken links remain inside three frozen historical files, listed in section H. They do not affect current navigation. Remote URLs were not fetched, and no new interactive VS Code session or CV accuracy evaluation was run for this documentation-only task.

## G. Unique experimental information preserved

The new evaluation document includes precise evidence and sources for:

| Family | Preserved distinctions |
|---|---|
| Data preparation | 145/40 versus adapted 205/40 detector data; initial 54/5/4 versus expanded 66/5/4 landmark releases; same-court grouping; external split leakage; named-ID correction; visibility masks and negative scarcity |
| Detection/scoring | Confidence/retry settings, improvements and regressions on different development sets, cached replay versus frozen same-session evaluation, wrong/unknown/undetected accounting |
| Segmentation/early CNN | Original notebook IoU and outdoor error/coverage failures; separate from later isolated landmark experiments |
| First isolated CNN | Architecture, seed, optimizer, heatmap/letterbox settings, epoch selection, per-split metrics and failed visibility/generalization |
| Diagnosis and V2 | Transform checks, memorization probe versus generalization, three paired seeds, crop masking, worse matched NME and selected-checkpoint test regression |
| Transfer/spatial diagnosis | Expanded release, parameter counts, fixed/fine-tuned layer rules, NME/PCK tradeoff, all-five-image A/C collapse and inference-only probes; no test inference |
| Prototype calibration | Eight event windows, 3/8 versus 6/8 shooter mappings, 180-frame source-derived clip versus 3,378-frame no-reference video, independent-mark geometry checks versus accuracy |
| Final backend | 151-frame regression, 617 observations/615 mappings on the four-player segment, raw/stabilized smoothness versus accuracy, null/UNKNOWN baseline and synthetic chart validation |
| Separate classifier track | 6,110/2,144/2,025 split, frozen encoder and validation means; no claimed reserved-test outcome or deployed teammate accuracy |

Full source commands, per-run details and unsuccessful findings remain in the original notebooks, run reports or consolidated full-text sections. Different protocols are not combined into one accuracy trend. Manual calibration remains the final backend initializer; the experimental segmentation/CNN alternatives are not described as deployed.

## H. References repaired and historical exceptions

Current documentation now links directly to the numbered notebooks, retained specialist guides, evaluation summary and consolidated evidence. The package README points to the archived naming review. The existing navigation test's document list substitutes the new evaluation guide for the moved audit; its assertions and test logic are unchanged. The docs index retains a direct notebook 13 link required by that navigation check.

Relative archive links were rebased while preserving their destinations, and cross-links among merged notes now target named archive sections. The source-to-destination mappings and exact link substitutions are recorded per file in the manifest.

The root README's link to absent `outputs/colab_video_classifier_setup/courtvision_video_colab_setup.zip` was removed. The separate teammate notebook remains linked; no replacement download was invented.

| Frozen file | Pre-existing missing links retained | How to navigate now |
|---|---|---|
| `archives/documentation/README_before_workflow_cleanup_2026-10-29.md` | Seven: old Current Candidate, Detection Data Experiments, Scoring Tracking Experiments, YOLO Adaptation Colab, YOLO Baseline Colab, Early Diagnostics and `misc/ProjectBriefing.pptx`, all relative to its original location | Use the current notebook guide/rename manifest; some pre-reorganization names need Git history. No current target is invented for the old briefing or retired names. |
| `outputs/backend_multi_shots_20261113/IMPLEMENTATION_REPORT.md` | One: `../../notebooks/backend/CourtVision_Backend_MVP_Walkthrough.ipynb` | Current notebook: `notebooks/backend/13_CourtVision_Backend_Integration_Walkthrough.ipynb` |
| `outputs/court_landmark_cnn/resnet18_transfer_20261108/source/court_landmark_transfer_learning.md` | Six copied-relative links: run report, comparison PNG, selected/frozen checkpoints, configuration and release freeze | Use the byte-identical [current-location transfer guide](court_landmark_transfer_learning.md), where all six targets resolve |

These 14 failures existed before this cleanup. They were deliberately not repaired inside frozen historical result/source snapshots. There are no newly broken local links and no missing targets in current documentation or the newly created/moved archives. Literal old paths in audit tables, preserved commands and historical inventories remain historical identifiers, not current navigation instructions.

## I. Validation results

- **Six focused tests passed**: `.venv\Scripts\python.exe -B -X utf8 -m unittest tests.test_notebook_story -v`, 3.359 seconds. They cover canonical notebook inventory, current notebook links, active Python notebook-path literals, temporary notebook builder output/overwrite protection, backend imports and actual notebook-control initialization from both the root and backend working directories.
- During startup tests, `VideoCapture`, detector construction and session creation were blocked and asserted unused. Switching the controls to Mode B did not open media. The first test run found the missing direct notebook link in the shortened docs index; that link was restored before the successful rerun.
- **All 45 remaining project-owned Markdown documents scanned**: 605 links, comprising 584 local targets and 21 external URLs. Of the local targets, 570 resolve and the 14 failures are the unchanged historical exceptions in section H; none is newly introduced. All 26 Markdown fragment/anchor links resolve. External URLs were identified but not HTTP-checked. The scan handles inline/image links, reference definitions and HTML destinations while excluding fenced code.
- **180 Python/notebook files checked against task-start SHA-256 values**: 179 unchanged; the sole change is the one-string documentation-reference update in `tests/test_notebook_story.py`. All **14 notebooks are byte-identical**, including numbered 01-13, saved outputs/metadata and the teammate notebook.
- **31 retained original Markdown files are byte-identical**, including all API/schema contracts and every original data/output report. The remaining originals are the documented rewrites, link-only package edit, seven consolidations and three relocations.
- **11 archival sources verified**: three complete audits, seven merged notes and the previous prototype README. Git original text plus the recorded relative-link-only transformations equals every complete archived body. Originals were hash-checked immediately before removal.
- Source/reference scanning found no remaining active consumer of the seven removed paths. The package README's mention of the naming review resolves at its new archive path. Historical records and this explicit audit retain old path identifiers intentionally.
- `git diff --check` passed. Final status contains only the documentation changes, the explicit CSV manifest and the single test-reference edit. The file count under `data/`, `outputs/`, `models/`, `archives/` and `.cache/` remains 12,893 when the five new documentation archives are excluded. Existing artifact preservation was checked through report/source hashes, file inventory and Git scope; no claim is made that every ignored binary was independently rehashed.
- No production CV/training code, checkpoints, datasets, ground truth, test fixtures, protected or teammate assets changed. No training, expensive full-video run, protected-media decoding or new model evaluation was needed.

## J. Final docs directory

```text
docs/
  README.md
  COURTVISION_BACKEND_NOTEBOOK_WALKTHROUGH.md
  COURTVISION_RESEARCH_STORYLINE.md
  COURTVISION_EXPERIMENTS_AND_EVALUATION.md
  COURTVISION_FRONTEND_API.md
  COURTVISION_SHOT_EVENT_INTEGRATION.md
  court_landmark_annotation.md
  court_landmark_training_preparation.md
  court_landmark_transfer_learning.md
  court_landmark_cnn_diagnosis.md
  hoop_recovery.md
  court_registration_v2/
    ANNOTATION_SCHEMA.md

  COURTVISION_DOCUMENTATION_CLEANUP_REPORT.md       # working audit
  COURTVISION_DOCUMENTATION_CLEANUP_MANIFEST.csv    # this cleanup
  COURTVISION_NOTEBOOK_RENAME_MANIFEST.csv          # retained history
  COURTVISION_REPOSITORY_CLEANUP_INVENTORY.csv       # retained history
  COURTVISION_FILE_DEPENDENCY_MANIFEST.json         # retained history
```

Research collections live under `archives/documentation/research/`. Development audits live under `archives/documentation/development/`. Original scientific run bundles remain where they were.

## K. Git diff and exact change summary

All changes remain unstaged. No commit or push was made. The tracked diff reports 18 paths, 208 insertions and 7,022 deletions; it excludes the eight new untracked files, including the preserved audit/experiment bodies, so it is not a measure of evidence discarded.

**Eight modified tracked files:**

- `README.md`
- `notebooks/README.md`
- `notebooks/integration/README.md`
- `docs/README.md`
- `docs/COURTVISION_RESEARCH_STORYLINE.md`
- `docs/COURTVISION_BACKEND_NOTEBOOK_WALKTHROUGH.md`
- `courtvision/court_registration_v2/README.md` — one link update
- `tests/test_notebook_story.py` — one document-path substitution

**Ten old tracked paths removed:** the seven consolidated sources in section C and the three audit sources in section E. Git may display relocations as deletions plus untracked destinations until they are staged; this does not mean their contents were discarded.

**Eight new paths:**

- `docs/COURTVISION_EXPERIMENTS_AND_EVALUATION.md`
- `docs/COURTVISION_DOCUMENTATION_CLEANUP_REPORT.md`
- `docs/COURTVISION_DOCUMENTATION_CLEANUP_MANIFEST.csv`
- `archives/documentation/research/Court_Landmark_CNN_Records.md`
- `archives/documentation/research/Integration_Validation_Records.md`
- `archives/documentation/development/COURTVISION_COMPLETE_PROJECT_AUDIT.md`
- `archives/documentation/development/COURTVISION_REPOSITORY_CLEANUP_AUDIT.md`
- `archives/documentation/development/COURTVISION_FINAL_NAMING_REVIEW.md`

The only non-Markdown changes are the explicit cleanup CSV and the necessary test-reference substitution. Algorithm and notebook diffs are empty. The cleanup reduces introductory repetition and moves historical maintenance records out of the student-facing path while retaining reproducible experiments and active integration instructions.
