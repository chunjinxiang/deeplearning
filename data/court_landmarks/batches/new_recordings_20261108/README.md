# Next court landmark annotation batch

14 unlabeled, upright 1920x1080 PNGs from all 10 new recordings. Four are deliberately harder partial-visibility candidates; these categories are selection notes, not visibility labels.

All recordings belong to ONE physical court according to the user. Do not split by clip or camera angle. The relationship to courts in the earlier dataset remains unverified. No training split was assigned.

Source videos IMG_3110.MOV, IMG_3111.MOV and video_test_5.mp4 are excluded. Existing annotations, validated training releases and the integration notebook are unchanged.

## Open in the existing annotation GUI

From the project root in the VS Code PowerShell terminal:

```powershell
.\.venv\Scripts\python.exe -B tools\annotate_court_landmarks.py --dataset data/court_landmarks/batches/new_recordings_20261108
```

The first image is `images/01_all_angle2_2_f0037588.png`. All A/B/C/D states start unlabeled. Use the existing canonical paint definitions, not screen-left/right order. Several sports share this floor: verify the basketball paint intersections instead of confusing them with the large white rectangles or other colored lines. Use Not visible for a genuinely hidden/out-of-frame point and Uncertain when its identity/location is doubtful. Do not invent corners. Mark reviewed only after checking all four states; physical geometry stays unverified unless separately established.

The GUI saves editable labels to this batch's `labels/` and plotted previews to `previews/`. No label JSON has been created by preparation. The 56 landmark states and coordinate/visibility training masks are all unset/zero.

## Orientation and provenance

Seven ZIP-derived images have been rotated 180 degrees by an exact pixel permutation. All 14 annotation images are upright, 1920x1080, with zero remaining rotation. No resize/crop/interpolation was applied. Original preview PNGs and videos remain unchanged. For those seven images, source-to-annotation coordinates are x'=1919-x and y'=1079-y; the inverse is the same. Future labels must refer to these stored upright images, never directly to upside-down source coordinates.

`manifest.json` and `landmark_schema.json` are compatible with the existing GUI. `annotation_manifest.csv` / `.json` provide filenames, video/member paths, zero-based frame indices, decoder timestamps, rotation, selection reasons and court group. The original schema was copied unchanged. Video hashes, preview hashes and exact pixel transforms are in `manifest.json`. No ZIP contents were extracted for this run: verified cached native frames were reused.

## Selection and limitations

Selection used the 50 preview frames already sampled across the complete new recordings, visual review at enlarged resolution, and a same-clip coarse Lab distance check (<0.025 flags possible duplicates). One frame per clip is the default; four clips have a second image for changed camera framing or meaningful foreground occlusion. Exact duplicates are absent. The heuristic is not a proof of independent scenes: repeated backgrounds across clips remain, and all images share one court. At least two paint corners appear potentially inspectable per selected image, but this is triage only. The annotator determines actual identities and visibility. No claim of genuine visibility-negative labels is made before review. Brief views absent from the 50-frame pool may be missed. Court dimensions and metric-homography compatibility are unverified.

[Contact sheet](contact_sheet.png) | [CSV](annotation_manifest.csv) | [JSON](annotation_manifest.json) | [Verification](verification.json)

| Image under images/ | Source video | Frame | Timestamp | Selection |
|---|---|---:|---|---|
| 01_all_angle2_2_f0037588.png | all(angle2) (2).MOV | 37588 | 20:52.967 | view_coverage |
| 02_all_angle2_f0024026.png | all(angle2).MOV | 24026 | 13:21.470 | view_coverage |
| 03_justinjx_angle1_f0012415.png | justinjx(angle1).MOV | 12415 | 06:54.168 | view_coverage |
| 04_justinjx_angle1_f0028968.png | justinjx(angle1).MOV | 28968 | 16:06.380 | changed_view |
| 05_random_angle2_f0001989.png | random(angle2).MOV | 1989 | 01:06.353 | view_coverage |
| 06_random_f0000666.png | random.MOV | 666 | 00:22.218 | partial_visibility_candidate |
| 07_random_f0003628.png | random.MOV | 3628 | 02:01.032 | view_coverage |
| 08_3ppl_f0000676.png | season2.zip :: 3ppl.MOV | 676 | 00:22.552 | view_coverage |
| 09_3ppl_f0000960.png | season2.zip :: 3ppl.MOV | 960 | 00:32.027 | partial_visibility_candidate |
| 10_4ppl_part1_f0050772.png | season2.zip :: 4ppl_part1.MOV | 50772 | 28:13.797 | view_coverage |
| 11_4ppl_part2_f0014229.png | season2.zip :: 4ppl_part2.MOV | 14229 | 07:54.692 | partial_visibility_candidate |
| 12_individual_justin_jx_f0013344.png | season2.zip :: individual_justin_jx.MOV | 13344 | 07:25.167 | partial_visibility_candidate |
| 13_individual_justin_jx_f0026107.png | season2.zip :: individual_justin_jx.MOV | 26107 | 14:30.952 | view_coverage |
| 14_individual_xc_jy_f0019191.png | season2.zip :: individual_xc_jy.MOV | 19191 | 10:40.228 | view_coverage |
