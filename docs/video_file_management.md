# Video file management

Notebook navigation was updated on 2026-11-14. Historical changed-file lists and validation paths below retain their original names; use the [rename manifest](COURTVISION_NOTEBOOK_RENAME_MANIFEST.csv) and [numbered index](../notebooks/README.md) for current canonical paths.

## Add and select a video

1. Copy your basketball video into **`data/videos/`** inside this checkout. Keep a distinct filename for each recording.
2. Open `notebooks/integration/11_Video_to_2D_Shot_Chart_Prototype.ipynb` and run Q1.
3. In Q2, set **only the filename**:

   ```python
   VIDEO_NAME = "video_test_5.mp4"
   ```

4. Leave `MAX_TEST_FRAMES=None` for the entire file. A positive value explicitly selects a development prefix. Rerun from Q2 when changing the selection; restart the kernel after changing Python modules.
5. Q3 reports matching court/hoop readiness. Continue through Q4-Q6: player detection, identity and pixel foot positions do not require references. Create/review references in Q7-Q8 before Q9-Q10 court mapping and Q11 Basic shot analysis. File selection does not initialize physical court geometry automatically. See [stage prerequisite validation](stage_prerequisites_validation.md) for the corrected dependency boundaries.

The remaining cells consume the same `VideoInfo` and selected frame count. You do not edit paths in player detection, identity tracking, alignment, association, scoring or rendering modules. Ground Truth CSV files are not needed for this workflow. The standalone diagnostic/annotation/legacy analytics tools have independent selections; they are not prerequisites for running the main notebook.

## Shared resolver and compatibility

`courtvision/video_paths.py` supplies:

- `get_project_root()`: this checkout's root, derived from the module location rather than the working directory.
- `video_directory()`: `<project root>/data/videos`.
- `available_videos()`: supported files immediately inside that folder, sorted by name.
- `resolve_video_path(value)`: a validated absolute path, with helpful missing-file errors listing available filenames.

Bare filenames always resolve in `data/videos/`. An explicit project-relative path such as `data/court_mapping/IMG_3110.MOV` still addresses that exact legacy dataset file. Absolute paths remain supported for existing callers. Relative paths cannot escape the checkout; use an explicit absolute path for an external file. There is no fallback to Downloads, `videos/`, the current working directory or another file with the same basename. Videos are never discovered by guessing a recording from its name.

`shot_chart.inspect_video()` uses this resolver before the existing metadata/first-frame/SHA256 checks. Existing lower-level pipeline APIs continue accepting resolved paths; their tracking/scoring implementations and cache validation rules are unchanged. Historical dataset and training loaders still use their explicit manifests rather than redirecting dataset entries into the test-video folder.

Accepted suffixes are case-insensitive: `.mp4`, `.mov`, `.avi`, `.mkv`, `.m4v`, `.webm`, `.wmv`, `.mpg`, `.mpeg`, `.mpe`, `.m1v`, `.m2v`, `.ts`, `.mts`, `.m2ts`. Actual support depends on OpenCV's decoder and valid metadata, not the filename extension alone. MPEG program/transport streams receive a sequential frame-count check before selection; this adds a full read pass with progress messages and bounded image memory. If their container count differs from the decodable count, selection stops with instructions to remux/convert to indexed MP4/MOV. This avoids accepting an estimated shorter count as a complete video without changing the teammate pipeline.

Calibration, hoop references and automatic predictions remain bound to video content SHA256, resolution, FPS and frame scope. Copying the same bytes to the central folder preserves that identity. Replacing a file with another recording under the same name does not make its old references valid. Some caches also include the path and will conservatively recompute after relocation. Raw detection-cache replay retains its original stricter path checks; it is not automatically rewritten or migrated.

## Files changed

| File | Change |
|---|---|
| `courtvision/video_paths.py` | New dependency-free shared root, discovery, suffix and resolution utilities |
| `courtvision/shot_chart.py` | Route video inspection through the resolver; reject inconsistent MPEG frame counts before selecting a range; retain the `VIDEO_SUFFIXES` import for existing callers |
| `notebooks/integration/CourtVision_Video_to_2D_Shot_Chart.ipynb` | Q2 `VIDEO_NAME`, available-file list and shared resolution; preserve metadata/full-video defaults and Q1-Q15 |
| `notebooks/integration/CourtVision_Integration_Diagnostics.ipynb` | Replace the Downloads path with filename selection through the same utility |
| `notebooks/analytics/CourtVision_Player_Court_Tracking.ipynb` | Use shared resolution for explicit legacy input and general video selection; replace the file-picker selection with a filename; reuse `inspect_video()` metadata; save/check content identity for new manual calibrations |
| `shotannotation.py` | Resolve its independently selected annotation filenames through the shared utility; retain annotation behavior and label destination |
| `.gitignore` | Ignore central-folder contents except `.gitkeep`, additional video formats and generated run/cache folders; preserve existing output rules |
| `data/videos/.gitkeep` | Keep the central folder in Git without committing media |
| `tests/test_video_paths.py` | 17 resolution, decode, identity, scope and notebook-contract tests |
| `README.md` | Short copy/select instructions and workflow link |
| `notebooks/integration/README.md` | Updated Q2 instructions, supported path behavior and format limitations |
| `docs/video_file_management.md` | These instructions, repository audit and exact validation results |

An ignored, byte-identical **4,715,821,656-byte** copy of `IMG_3111.MOV` was added to `data/videos/`; the original recording remains untouched. Its SHA256 is `e6536106024e41e950b25d54ad737ac264a6bf1080473926fe9177c72c43647b`. Existing video files were neither deleted nor overwritten. Current notebook copies were backed up before edits under `outputs/integration/video_paths_validation/`. The integration notebooks' stale outputs were cleared; executed validation copies are stored separately. Unrelated legacy teaching-cell outputs were retained.

## Repository audit boundaries

The audit covered Python modules, scripts, notebook code cells, configurations and current usage documentation. Both active integration Downloads paths were removed. General video selection in the player-tracking notebook and the standalone annotation entry point now use the same resolver.

The following were deliberately preserved:

- `notebooks/archive/**`: historical experiments, their old paths and saved outputs are evidence, not the new-video entry point.
- `06_Shooting_Analytics_and_Court_Calibration.ipynb` and the original IMG_3110 teaching section of `07_Player_to_Court_Mapping.ipynb`: specific calibration-image/annotation examples tied to `data/court_mapping`, not interchangeable new-video runs. The latter's general MVP3 section now rejects old calibration metadata lacking content identity and directs the user to recalibrate.
- Basketball51/Colab training manifests, dataset preparation/validation scripts and `video_classifier.py`: explicit curated dataset paths remain unchanged. No dataset was moved into `data/videos/`.
- `scripts/verify_hoop_recovery.py`: replays fingerprinted historical runs from their saved metadata; it must not substitute a similarly named new recording.
- Existing saved references, review labels, prediction caches and historical validation reports: no paths or fingerprints were rewritten.
- Teammate `pipeline.py`, `core.py`, `scoring.py`, `retry.py`, `hoop_recovery.py`, the Basic adapter, camera alignment, player identity/shooter association code and scoring configuration: unchanged.

Git ignores all contents of `data/videos/` except `.gitkeep`. The `.ts` suffix is also used for TypeScript, so extra transport-stream ignore rules are scoped to media/data folders rather than excluding unrelated source code globally. Existing large `outputs/` and cache exclusions remain in place. No files were staged, committed or pushed.

## Validation on 2026-11-02

The validation below records the earlier path-centralization change. Its Q4 preflight stop was subsequently corrected: missing references now block only mapping/Basic scoring, as detailed in the [stage prerequisite report](stage_prerequisites_validation.md). The earlier missing-file result for `video_test_5.mp4` is historical; that file was added locally for the later validation.

**150 automated tests passed**, including the existing 133 tests and 17 new tests. The new cases cover root/notebook working directories, actual module-derived root, valid/missing/unsupported files, supported and uppercase suffixes, sorted discovery, nonexistent folders, explicit legacy/absolute paths, no same-name fallback, actual AVI metadata/full scope, decoder failure, inaccurate MPEG counts, video-copy identity, foreign-reference rejection and the notebook's single selection/15-stage contract.

Fresh-kernel notebook results:

| Run | Exact result |
|---|---|
| Main notebook Q1-Q3 plus Q4 preflight, project-root working directory | Resolves `data/videos/IMG_3111.MOV`; default selects all **44,311 frames**, 3840x2160, 30.0017942442 FPS. Short caches rejected. Stops before inference for missing court coverage **1851-44310** and hoop coverage **1800-44310** |
| Main notebook Q1-Q15, `notebooks/integration` working directory, explicit 1800-frame test | **1800 analyzed frames**, **8 automatic events**, **1 Made / 2 Missed / 5 Unknown**, **6/8 mappings**, **1800 valid alignments**. Reuses the verified automatic predictions. Shooter IDs remain `[P1,P1,P1,P2,P1,null,null,P2]`; coordinates match the prior validated output within **1e-6 metres** |
| Same 1800-frame run, rendering | **1950 encoded frames**: 1800 source plus 150 static summary. Container count/FPS/resolution and final-frame decoding verified |
| Main notebook selection of `video_test_5.mp4` | Not found in the project or searched Downloads tree. Q2 produced the canonical folder instructions and `Available videos: IMG_3111.MOV`; it did not substitute that recording. No analysis of `video_test_5.mp4` is claimed |
| Standalone integration diagnostics | All four code cells passed in a fresh kernel from `notebooks/integration`, using the centralized recording and matching verified predictions |
| Legacy analytics general selection/loading | Native metadata resolved from the central copy; old calibration metadata without a content fingerprint was rejected with setup instructions |

Real encoded format fixtures (software I/O checks, not basketball accuracy evidence): AVI, MP4 and MOV each decoded with **25 frames, 25 FPS, 160x120**. MPEG-1 `.mpeg` reported 23 frames while 25 decoded; MPEG-2 `.mpg` reported 21 while 25 decoded. Both now fail explicitly before a shortened range can be selected. Extension resolution is tested for every accepted suffix; successful real-file decoding of every codec/container combination is not claimed.

All three edited notebooks validate as notebook JSON and their code cells compile. The main notebook remains **32 cells with 15 numbered stages**. **65 protected source/reference/cache files** match their pre-edit hashes; five saved hoop-reference files also match the prior validation's recorded hashes. Git ignore checks cover 18 media/output/cache paths and verify that `.gitkeep` remains trackable.

The full 44,311-frame recording was not reanalyzed: it still needs reviewed reference coverage. New-video automatic court initialization remains unavailable; Basic hoop localization still requires a reviewed initial rim/template. Path centralization does not relax these requirements or improve uncertain shot detection/association outcomes. The annotation tool and legacy interactive calibration cells were not run interactively; no human labels or calibration datasets were changed.

Evidence is under [`outputs/integration/video_paths_validation/`](../outputs/integration/video_paths_validation/): `tests.log`, `migration.json`, `protected_hashes.json`, `integrity.json`, `actual_format_decoding.json`, and `*_executed.ipynb` / `*_result.json`. The regression result identifies its exact MP4/export directory and run manifest.
