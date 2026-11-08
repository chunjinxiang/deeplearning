# CourtVision registration v2 — Phase 1 annotation contract

This is a new, isolated workflow. It does not change the legacy A/B/C/D dataset,
integration notebook, models or scoring. Phase 1 provides human annotations and
checked projective geometry, not automatic court inference.

## 1. Stable venue coordinates and orientation

Use a full-court frame attached to the **physical venue**:

- `end_0`: one permanently identified basket end; `end_1`: the other end.
- `side_0` and `side_1`: permanently identified sidelines.
- Origin: inner boundary intersection of `end_0` and `side_0`.
- `x`: across the width from side_0 to side_1. `y`: along the length from end_0 to end_1.
- Court coordinates use metres only after venue dimensions are verified.

These IDs do not change when the camera moves or teams switch ends. Record
physical anchors such as “basket next to Block X” and “road-side sideline”. The
annotator's manual end selection does not automatically assign point IDs. If the
image cannot establish orientation, leave it unconfirmed and calibration stops.
The registry must keep the same anchors for all recordings of that court.

Never equate screen-left with side_0, or an external numeric ID with our semantic
ID. Old A/B/C/D coordinates are offered as unverified **v2 identity suggestions**.
Do not infer that both basket-local “A” labels identify the same full-court side.

## 2. Features

`end` below is `end_0` or `end_1`; `side` is `side_0` or `side_1`.

| Semantic ID | Type | Geometric meaning | Homography correspondence? |
|---|---|---|---|
| `end.paint_baseline.side` | point | Lane outer boundary × baseline inner boundary | Yes, when reviewed and visible |
| `end.paint_freethrow.side` | point | Lane outer boundary × far edge of extended free-throw line | Yes, when physically observable and reviewed |
| `end.boundary_corner.side` | point | Baseline inner edge × sideline inner edge | Yes |
| `end.threepoint_junction.side` | point | Straight/arc join on the three-point outer edge | Yes, only when applicable and identifiable |
| `centerline.side` | point | Center-line axis × sideline inner edge | Yes |
| `end.baseline` | segment | Visible portion of endline inner boundary | Separate geometric check |
| `end.freethrow` | segment | Far edge of visible free-throw stripe | Separate geometric check |
| `end.lane.side` | segment | Outer lane boundary | Separate geometric check |
| `end.threepoint_straight.side` | segment | Outer edge of corner three-point stripe | Separate geometric check |
| `end.threepoint_arc` | polyline | Observed samples of the three-point outer arc | Separate curve check |
| `sideline.side` | segment | Visible sideline inner boundary | Separate geometric check |
| `centerline` | segment | Center-line axis | Separate geometric check |
| `center_circle` | polyline | Outer edge of center circle | Separate curve check |
| `end.hoop_center` | point | Visible rim center, above the floor | **Never**; non-planar context |
| `end.backboard_outline` | polyline | Visible board boundary, above the floor | **Never**; non-planar context |

There are 18 planar named point IDs. No user must annotate all of them. Curves
and segment endpoints are not interchangeable with point correspondences:
polyline samples do not have uniquely corresponding template vertices. This
implementation fits homography from named points, then reports separate
point-to-projected-line/curve residuals. It does not yet optimize a combined
point/line/curve objective or resolve orientation automatically.

### Marking convention

`rule_datum_edges_v1` follows the rule-book dimension datums, **not stripe
centerlines everywhere**. Baseline/sideline use inner playing boundaries; lane
and three-point markings use their outer edges; the free-throw datum is its
edge farther from the baseline; center line uses its axis. This explicit
convention avoids centimetre-scale edge/center mismatches. A line crossing only
implied by extrapolation must not be labeled visible. Mark it uncertain or
leave it unannotated. Old labels have no guaranteed edge convention.

## 3. Image and feature representation

Coordinates are floating-point pixels on the original stored image:
origin at top-left, x right, y down; `0 <= x < width`, `0 <= y < height`.
EXIF is not applied silently. Any upright rotation must already be recorded in
image provenance. Zoom/pan affect display only. Source images are never edited.

Each feature has `state`, `pixels`, `confirmed`, and `origin`. A point has one
coordinate pair; a visible segment has two; a visible polyline has at least two.

| State | Coordinates | Coordinate fitting |
|---|---|---|
| `unannotated` | Empty | Excluded; not a negative label |
| `visible` | Required, correct number of vertices | Eligible only for confirmed planar points |
| `occluded` | Empty | Excluded; specific absence reason |
| `out_of_frame` | Empty | Excluded; never invent off-image positions |
| `not_visible` | Empty | Reason unknown; not equivalent to confirmed occlusion |
| `uncertain` | Optional approximate coordinates | Excluded, even if coordinates exist |

Do not collapse these states into (0,0). Future training exporters must preserve
unknown/missing-label masks separately from genuine visibility supervision.

```json
{
  "schema_version": 2,
  "image": {
    "image_id": "stable_image_id",
    "path": "existing/project/relative/image.png",
    "sha256": "full image-file hash",
    "width": 1920,
    "height": 1080,
    "court_id": "stable_physical_court_or_conservative_family",
    "recording_id": "original_recording_id",
    "frame_index": 1234,
    "timestamp_seconds": 41.133,
    "source": {"license": "retain original evidence"}
  },
  "review_status": "draft",
  "reviewer": "",
  "marking_convention": "unknown",
  "court": {
    "standard": "unknown",
    "dimensions_status": "unverified",
    "dimensions_m": null,
    "evidence": ""
  },
  "orientation": {
    "visible_end": "unknown",
    "end_0_anchor": "",
    "side_0_anchor": "",
    "confirmed": false
  },
  "features": {
    "end_0.paint_baseline.side_0": {
      "state": "visible", "pixels": [[125.2, 603.8]],
      "confirmed": false, "origin": "manual"
    }
  }
}
```

This abbreviated illustration omits other feature entries. Actual documents
contain every schema ID once, with unused features left `unannotated`.
Duplicate JSON keys, missing/unknown IDs, invalid coordinates and mismatched
image hashes/resolutions are rejected. Physical coordinates are resolved from
the selected template and semantic ID; they are not independently editable per
annotation. A verified venue's explicit `dimensions_m` must match that template.

## 4. Review and suggestions

- `draft`: editable, not ready for calibration.
- `reviewed`: named human reviewer confirmed every annotated feature; unused
  features may stay unannotated. Geometry and orientation can still be unknown.
- `verified`: additionally confirms the physical orientation. This is label
  verification, not a claim of surveyed dimensions.
- `court.dimensions_status = verified` is a separate decision requiring
  venue-specific evidence, declared dimensions and matching template.

Any feature edit revokes that feature's confirmation and resets the document
to draft. Applying a suggestion does the same. The reviewer must inspect the
pixels, assign the correct physical ID, confirm the feature, and explicitly
choose a review status. A fit with four points is minimal: its near-zero
reprojection error is not evidence of independent accuracy.

## 5. Court templates and physical evidence

Templates are version pinned, not claims about the latest rule edition or a
particular video. Official FIBA and NBA definitions have different dimensions.
The normative definition and the venue's conformity are separate checks.

| Definition | FIBA 2024 | NBA 2025–26 |
|---|---:|---:|
| Court length × width | 28 × 15 m | 94 × 50 ft |
| Lane outer width | 4.9 m | 16 ft |
| Free-throw far-edge distance | 5.8 m | 19 ft |
| Basket floor projection from endline | 1.575 m | 5 ft 3 in |
| Three-point outer radius | 6.75 m | 23 ft 9 in |
| Straight three-point offset from sideline | 0.9 m | 3 ft |

Evidence: [FIBA 2024 Article 2, pages 6–10](https://assets.fiba.basketball/image/upload/documents-corporate-fiba-official-rules-2024-v10a.pdf)
and [NBA 2025–26 court diagram, page 8](https://cdn.nba.com/manage/2026/01/Official-2025-26-NBA-Playing-Rules.pdf).
The NBA implementation converts feet with exactly 0.3048 m/ft. Derived arc
junctions are circle/straight-line intersections; no external numeric IDs are
assumed. Unknown court type provides no metric coordinates and blocks fitting.

For a custom rectangular court, call `template('custom', dimensions=..., evidence=...)`
using all explicitly measured parameters listed in a standard template. Do not
fill unmeasured entries from FIBA defaults. Save that new JSON under
`data/court_registration_v2/templates/` and load it in the GUI and notebook.
Phase 1 custom geometry supports the same rectangular marking topology; an
irregular or incompletely measured court remains unknown instead of receiving
invented geometry.

## 6. Launch and annotate from VS Code

Use the project's Python environment in a terminal at the project root:

```powershell
.venv\Scripts\python.exe -B tools\court_registration_v2\prepare_phase1.py
.venv\Scripts\python.exe -B tools\annotate_court_geometry.py
```

The preparation command is repeatable when generated content matches; it
refuses conflicting v2 files. It references eight original images without
copying them. To open from any working directory, use the absolute launcher
path and the project Python interpreter.

For the first image:

1. Identify stable end_0/side_0 venue anchors and choose which end is visible.
   If unsure, keep orientation unconfirmed.
2. Select a named feature in the right-hand table. A click places a point.
   Two clicks finish a segment; Enter finishes a polyline. Escape cancels its
   unfinished vertices. Do not trace across an occlusion as if it were visible.
3. Wheel zooms about the cursor; right-drag pans; Fit resets the viewport.
4. Use the visibility dropdown and Apply state for absent/uncertain features.
   “Delete feature” returns it to unannotated. Undo restores the previous edit.
5. Optionally apply a legacy or edge suggestion to a manually selected matching
   feature type. It remains a draft. Inspect its position and identity, then
   click Confirm selected feature. Complete this for each annotated feature.
6. Enter the reviewer, choose reviewed/verified only when appropriate, then Save
   or Ctrl+S. Leave the court dimensions unverified unless you have actual evidence.

Editable labels: `data/court_registration_v2/annotations/<image_id>.json`.
Native-resolution previews: `data/court_registration_v2/previews/<image_id>.png`.
Recoverable drafts, previous saved versions and session position stay inside
the v2 folder. Save checks for concurrent changes. No original image is drawn on.

Open `notebooks/court_registration_v2/01_ground_truth_calibration.ipynb` with
the project Python kernel. Run cells in order. The default real-image example
uses existing reviewed pixel labels in a **dimensionless diagnostic**; it does
not promote those labels to v2 ground truth or claim metric court registration.
The metric path becomes available after real v2 label/orientation/dimension
review. The notebook prints the reason when that path needs setup.

## 7. Dataset and split policy

`manifests/phase1_worklist.json` preserves exact image paths, hashes, original
labels, recording IDs, frame indices, court families, prior use and licensing.
It is an annotation queue, not a training dataset. `split_proposal.json` proposes
four training candidates, one validation candidate and three diagnostic/
quarantine images, with **zero test images**. All were previously inspected.

Merge court aliases before freezing any split. All angles, recordings,
augmentations and adjacent frames of a physical court remain in one partition.
Unknown external venues cannot be declared independent because filenames differ.
Acquire and reserve an entirely unseen physical court as a test group before
using it for model development. No old V1/V2 split is changed.

## 8. Semi-automatic assistance and limits

- Reviewed old points provide useful pixel proposals, but their old identities,
  edge convention and physical dimensions do not automatically transfer.
- Canny/Hough edges provide unnamed line proposals; roof beams and other sports
  markings create false positives. The GUI never auto-confirms them.
- Filled-paint mask contours can propose unassigned vertices. Explicit-line
  masks are a different input type; border/clipping vertices are not paint corners.
- Forward/backward Lucas–Kanade flow is implemented for the same recording/grid.
  It returns uncertain proposals only. It can track a player or wrong marking;
  passing the motion check does not establish identity or visibility.
- Available previous pretrained-model results remain historical evidence.
  Phase 1 downloads, loads and trains no learned model, and calls no hosted inference.

Lens distortion, curved floors, ambiguous paint edges, annotation uncertainty
and far-field extrapolation can invalidate a planar fit. RANSAC does not resolve
semantic identity, survey physical dimensions or provide independent accuracy.
