# Court landmark annotation and dataset preparation

This is a standalone local Tkinter development tool. It does not train a CNN, estimate points, change calibration files, or run/modify Q1–Q15. It uses the existing OpenCV/NumPy environment and Python's Tkinter; no new package is needed.

## Launch from VS Code

Open this project folder in VS Code, then **Terminal → New Terminal** (PowerShell). From the project root run:

```powershell
.\.venv\Scripts\python.exe tools\annotate_court_landmarks.py
```

A normal desktop popup opens the prepared images. On the first launch it opens the copy of `candidate_000.jpg`; later launches resume the last image. The first photo already has four **draft proposals imported from an existing annotation**. They are not newly verified ground truth.

To start on an additional image, import a separate copy:

```powershell
.\.venv\Scripts\python.exe tools\annotate_court_landmarks.py --image "path/to/court_photo.jpg" --court-group "court_or_site_name"
```

Relative image/dataset paths are resolved against the project root, including when the shell is in `notebooks/integration`. In that directory, the launch command is:

```powershell
..\..\.venv\Scripts\python.exe ..\..\tools\annotate_court_landmarks.py
```

Use one annotation window per dataset. Save before editing JSON outside the tool, then reopen the window. The save operation detects a changed saved label and refuses to overwrite it from a stale editor.

## Annotate the first image

1. Review the A/B/C/D template diagram and select **A** in the right-hand table, or press **A**. If starting over, choose **Reset points**; Ctrl+Z reverses that reset.
2. Set **Click places** to `visible`, then left-click the observed court-line intersection. Repeat for B, C and D. Names and **native pixel** coordinates appear on the image and in the table. Use the physical intersection of the line centre-lines consistently, rather than switching between the inner and outer edges of thick paint.
3. For a corner outside the image or fully occluded, select its ID and press **H** / **Not visible**. Its coordinates become `null`. If identification or position is doubtful, press **U** / **Uncertain**. An uncertain point may retain an approximate observed position or have `null`; it will not supervise coordinate/visibility training losses.
4. Leave geometry compatibility **unverified** unless you have checked the court markings and relevant dimensions. Record nonstandard/trapezoidal paint as **different**, with a note. Label one basket/end per image; record which end in the notes if needed.
5. Press **Ctrl+S** / **Save** at any time to save a draft. Check **I reviewed every point / visibility state** only after reviewing all IDs, then save again. Fewer than four visible points are allowed: use hidden or uncertain states for the others. Unlabeled points may remain in a draft, but not a reviewed label.
6. Use **Next/Previous** or the right/left arrows. Point edits are autosaved as recoverable drafts; Save creates the editable JSON and preview. Notes/review fields are saved on Save, navigation or normal window close, so save those changes before interrupting the process.

| Control | Action |
|---|---|
| Mouse wheel / Zoom + / Zoom − | Zoom around the pointer / view centre |
| Right-drag or middle-drag | Pan |
| F / Fit | Fit the native image into the canvas |
| Ctrl+Z / Undo | Undo a point, visibility or reset action |
| Reset points | Clear this image's points; does not modify its pixels |
| A/B/C/D or table selection | Select an existing landmark ID |
| H / U / V | Not visible / uncertain / visible; V needs an observed location |
| Ctrl+S | Save JSON and separate plotted PNG |
| Right sidebar scrollbar | Reach every control/definition on a smaller screen |

The image canvas always converts clicks through the inverse zoom/pan transform. It never saves display-resolution coordinates. Photos are decoded in their encoded orientation without silently applying EXIF rotation; annotate the displayed pixel grid.

## Files saved

All new dataset files are under `data/court_landmarks/`:

```text
images/img_<id>.png                 Separate native-pixel image copy
labels/img_<id>.json                Editable saved label + full provenance/definitions
previews/img_<id>.png               Native-resolution plotted preview, not a training image
labels/.drafts/img_<id>.json         Recoverable in-progress point edits
labels/.history/<id>_<revision>.json Previous saved revisions
manifest.json                      Image hashes, source, court group and exclusions
landmark_schema.json               Stable named landmarks and court-template coordinates
session.json                       Last opened image
asset_audit.json                    Source inventory and label-quality findings
sampling_<video>_<hash>.json        Candidate/selected frames and exclusions
split_proposal.json                 Proposed group assignments, requiring review
training_index.json                Explicitly reviewed, saved labels only
```

Video samples record source filename/path, SHA-256, zero-based frame index, timestamp, FPS, total source frames and original resolution. Photos record their original file/hash, upstream source and declared license where known; a video/frame is not applicable to those photos. All labels embed the image entry and landmark definitions. IDs are stable strings, not detection-order numbers. Duplicate/unknown IDs, reordered labels, modified image provenance and out-of-bounds coordinates are rejected.

Source images and original annotations are never drawn on or overwritten. New previews, drafts and images are ignored by Git; editable saved JSON/provenance remain available for deliberate version control. Previous saved versions are retained locally. A newer draft takes precedence on reopen; an unchanged navigation/close does not create a false unsaved revision. Do not move or edit image pixels behind existing labels: hashes deliberately reject that reuse.

## Existing CourtVision geometry

The schema is obtained directly from `courtvision.camera_alignment.canonical_paint()` and `courtvision.court_utils.get_court_settings()`:

| ID | Definition in the canonical court, not screen left/right | Template `(x, y)` metres |
|---|---|---|
| A | Left baseline paint corner | `(5.05, 0)` |
| B | Left free-throw paint corner | `(5.05, 5.8)` |
| C | Right free-throw paint corner | `(9.95, 5.8)` |
| D | Right baseline paint corner | `(9.95, 0)` |

The repository template is a nominal 15 m × 14 m half court, with a 4.9 m paint width. This does **not** establish the physical dimensions of any photographed court. Do not mix rectangular and trapezoidal paint, scaled residential courts, or different court standards into a single metric-homography target without checking their geometry. Candidate 141 already has a trapezoidal-paint warning and is marked `geometry_review="different"`. Other imported photos remain unverified. The contact sheet confirms substantial differences in markings/appearance, but is not a measurement of court dimensions.

The schema supports further named IDs with their own definition and `court_xy`. For an extended schema, create a new dataset with `Dataset(new_directory, schema=extended_schema)` from `courtvision.landmark_annotations`; existing datasets reject an incompatible schema. An explicit reviewed migration is needed to change definitions for existing labels. Do not silently rename A/B/C/D or reassign their meaning.

## Asset audit — 2 November 2026

The reproducible detailed inventory is [`asset_audit.json`](../data/court_landmarks/asset_audit.json). Original sources were inspected without changing their labels.

| Source | Present locally | Labels and action needed |
|---|---|---|
| `data/videos/IMG_3110.MOV` | 17,916 frames, 3840×2160, 30.001842 FPS | Four currently accepted geometry-checked saved anchors at 0, 60, 150, 299. New sampled views need annotation; anchors are not transferred to other frames. A legacy duplicate video also exists in `data/court_mapping`. |
| `data/videos/IMG_3111.MOV` | 44,311 frames, 3840×2160, 30.001794 FPS | Fifteen currently accepted anchors at 0, 10, 20, 32, 44, 150, 299, 450, 650, 850, 1050, 1250, 1450, 1650, 1800. This does not label or calibrate the complete video. |
| `data/videos/video_test_5.mp4` | 3,378 frames, 960×540, 29.970030 FPS | No saved geometry-checked anchors; manual landmark annotation required. |
| APIDIS | No matching dataset files/directories found in this checkout | Not downloaded by this task. |
| Curated outdoor photos | 20 existing 640×640 JPEGs | 17 four-point JSON files: 16 marked visually reviewed in their source JSON and candidate 141 flagged geometry review required. Candidate 146/148/149 have no reviewed point JSON. All 17 were imported as drafts, preserving original status/notes. |
| External keypoint ZIP | 1,155 images and 1,155 annotations: train 1,011 / valid 71 / test 73 | Actual 33-landmark COCO labels, separate from A/B/C/D. Eighteen points with visibility >0 fall outside our `[0,width) × [0,height)` pixel convention: 12 train, 2 valid, 4 test. Review boundary conventions/coordinates before conversion. |
| CVAT court-line exports | Four ZIP exports/repackages and their extracted masks/images in `data/court_mapping` | Classes include three-point line, free-throw line, paint line and baseline. These are segmentation labels, **not keypoints**. |
| Legacy four-point calibrations | `H_court_IMG3110.json/.npy`, `H_court_IMG_3111.json/.npy`, associated calibration PNGs | Existing observations may be useful after checking exact image/frame, A/B/C/D order and geometry. No automatic label propagation/import was performed. |
| External segmentation ZIPs | 631 images / 1,957 polygon annotations and 1,294 images / 3,918 polygon annotations | Court/paint/line polygons; require separate keypoint annotation. Existing processed directory contains 1,320 **mask PNGs**, not 660 image/mask pairs. |
| Custom YOLO data | 370 JPEGs and 186 TXT files | Ball/hoop/player detection dataset; not court landmark labels. May reuse related frames, so do not count it as independent courts. |
| Basketball-51 | Saved manifest has 10,279 rows; none of those referenced media paths currently exists in this checkout | Historical metadata reports an earlier download. The current local inventory does not contain those clips. Outcome labels are not court keypoints. |

The 20 outdoor JPEGs all matched decoded pixels in `Basketball_Court_Segmentation.v2i.coco-segmentation.zip`. Their archive/member, original filename, upstream group, README and uploader-declared CC BY 4.0 license are retained. The underlying external datasets were already resized/stretched to 640×640 and may contain augmentations; the original camera-resolution photos cannot be recovered from these files. The tool preserves their **available** 640×640 pixels exactly.

The external keypoint archive's README describes FIBA-targeted labels. Its 33 IDs have a separate schema; earlier notebooks propose left-paint `04/12/14/05` and right-paint `37/28/30/38` mappings. Those proposals are not sufficient to automatically certify every image's basket identity, visibility or court standard. COCO `v=0` positions may be sentinels; they must never be imported as observed locations. The basename-origin audit found no cross-split overlaps for that archive, but filenames alone cannot establish independent courts, games or scenes.

Relevant prior work remains in `notebooks/analytics/09_Court_Keypoint_CNN_Experiments.ipynb`, `08_Court_Segmentation_CNN_Experiments.ipynb`, `07_Player_to_Court_Mapping.ipynb`, and `06_Shooting_Analytics_and_Court_Calibration.ipynb`. Earlier CSV quality flags sometimes differ from later per-image JSON review statuses; history was retained rather than reconciled into invented approval. No experiment/training cells were executed.

## Prepared starter dataset and sampling

The active starter manifest contains **27 images**: 20 existing photos plus seven exact native-resolution video frames. There are **17 imported draft labels**, **10 unlabeled images**, and **zero newly reviewed training records**. The 68 imported point positions are proposals until reviewed in this tool.

| Video | Selected zero-based frames | Exported resolution |
|---|---|---|
| IMG_3110.MOV | 0, 1885, 5280, 5657, 17160 | 3840×2160 |
| IMG_3111.MOV | 0 | 3840×2160 |
| video_test_5.mp4 | 0 | 960×540 |

Preparation examined 96 uniformly spaced candidates across each **complete** video, then selected coarse Lab-appearance differences with at least 10 seconds between samples, a 0.045 diversity threshold and a maximum of 12 images/video. The current method returned fewer images because most candidate views were similar. It does not establish that a camera is fixed, detect all scene cuts or find every informative occlusion; brief scenes between candidates can be missed. Visual inspection caught a black ending frame in `video_test_5.mp4`; the sampler now excludes nearly uniform frames. Its previously exported copy is preserved under `images/` and recorded in `manifest.excluded_images`, outside the active annotation/training list.

To sample another video copied into `data/videos/`:

```powershell
.\.venv\Scripts\python.exe tools\prepare_court_landmarks.py extract --video "new_game.mp4" --court-group "same_court_or_site"
```

Use the **same court group for all recordings of the same court**, including derived clips. Optional `--candidates`, `--max-frames`, `--min-gap-seconds`, and `--diversity-threshold` control sampling explicitly. Increase candidate coverage for frequent cuts; reduce the threshold if useful occlusions/view changes were suppressed. Candidate count is bounded at 5,000 and only thumbnails are retained during selection. Supply `--license`, `--source-url` and `--court-standard` when known; unknown rights/geometry remain explicitly unknown. Rerunning the same import does not overwrite existing images or labels.

To reproduce the other preparation steps:

```powershell
.\.venv\Scripts\python.exe tools\prepare_court_landmarks.py import-outdoor
.\.venv\Scripts\python.exe tools\audit_court_assets.py
.\.venv\Scripts\python.exe tools\prepare_court_landmarks.py validate
.\.venv\Scripts\python.exe tools\prepare_court_landmarks.py split
.\.venv\Scripts\python.exe tools\prepare_court_landmarks.py export
```

Use `--dataset path/to/dataset` **before** the subcommand for a separate dataset. `export` requires saved reviewed labels and skips newer unsaved drafts. Initially it correctly exports zero records. No Ground Truth CSV is required.

## Future training contract and split

`training_targets()` emits ordered IDs, normalized native-image coordinates, a coordinate-loss mask, a visibility target/mask and a separate geometry-compatibility flag. Reviewed visible points supervise coordinates and visibility; reviewed `not_visible` points supervise visibility only. Uncertain/unlabeled points supervise neither. Missing coordinate placeholders are zero only where the coordinate mask is false; JSON locations remain `null`. Draft labels cannot become supervised targets. Pixel localization labels may still be useful when metric geometry is unverified; they must not become nominal-template homography targets. A partial label with fewer than four known non-collinear points cannot on its own support a four-point homography.

Use a roughly **70/15/15 split by independent court/source groups**, not by randomly selected frames. Join all recordings of the same site, frames from the same video, upstream augmentation families and exact duplicate pixels before assigning groups. This follows the grouped-data separation principle in [scikit-learn's official cross-validation guidance](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data). Apply augmentations only after splitting. Review the proposed assignments before any training.

The current proposal has seven conservative groups (five train, one validation, one test). IMG_3110/IMG_3111 stay together; the contact sheet supports a shared location. Unresolved external photos remain grouped together rather than assumed independent. Group provenance can still hide related courts or re-encoded duplicates; review these manually. Many existing images were used in prior experiments, so the proposed test group is **not an untouched final test set**. Collect additional previously unused courts/videos for final evaluation. With so few independent sites, report group sizes and consider held-out-court evaluation rather than interpreting a percentage split as a strong benchmark.

## Validation and changed files

Validation artifacts are under `outputs/integration/landmark_tool_validation/`. **184 automated tests passed: 159 existing tests plus 25 new annotation/preparation tests.** Portable tests cover schema/ID integrity, native coordinate bounds, zoom/pan transforms, partial/hidden/uncertain round trips, original-image hashes, revision/conflict handling, draft recovery, training masks, duplicate/source-group splits and actual video-codec extraction. The desktop smoke test passed six interaction checks: it opened the actual Tk GUI, exercised synthetic mouse actions on two existing photos and a 3840×2160 video frame, saved/reloaded labels and previews, and reopened the session. These synthetic test clicks are isolated fixtures, not training annotations. CLI launch/help and dataset validation also passed from the notebook directory.

All seven active exported video images were compared pixel-for-pixel with their original decoded source frames. A baseline hash check confirmed **235 protected existing files unchanged**, including the integration notebook, existing Python pipeline modules, original annotations and saved references. The notebook was already modified in the working tree before this task; that existing change was preserved. No full shot-analysis rerun was needed for this independent tool; the existing pipeline tests were run instead.

New code: `courtvision/landmark_annotations.py`; `tools/annotate_court_landmarks.py`, `prepare_court_landmarks.py`, `audit_court_assets.py`; `tests/test_landmark_annotations.py`, `gui_smoke_court_landmarks.py`, `validate_local_landmark_assets.py`. Supporting changes: this guide, README link, dataset files/folder markers, and `.gitignore` entries for generated media/drafts. No existing inference/scoring module, notebook, calibration, hoop reference or original annotation was edited. No dependencies were installed, no CNN was trained, and no commit or push was made.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe tests\validate_local_landmark_assets.py
.\.venv\Scripts\python.exe tests\gui_smoke_court_landmarks.py
```

The last command deliberately opens/closes desktop test windows; it is not part of normal headless test discovery. The GUI capture helper uses the already-available Pillow package only for its test screenshot; the annotation application itself does not require Pillow.
