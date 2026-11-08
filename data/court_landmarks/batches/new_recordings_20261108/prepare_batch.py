"""Build this small, explicitly selected annotation batch from verified previews.

Run from any directory with the project Python environment. No video extraction,
landmark prediction, label creation, training, or existing dataset edits occur.
Refuses to overwrite an existing batch manifest.
"""
from pathlib import Path
import csv
import hashlib
import json
import re
import sys
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[3]
sys.path.insert(0, str(ROOT))
from courtvision.landmark_annotations import (
    Dataset, digest_file, read_image, read_json, training_targets, write_json,
)

PREVIEW = ROOT / 'outputs/new_basketball_dataset_preview'


def protected_hashes():
    files = []
    for directory in ('data/court_landmarks', 'data/court_landmark_training'):
        files.extend(p for p in (ROOT / directory).rglob('*')
                     if p.is_file() and not p.is_relative_to(BATCH))
    files.append(ROOT / 'notebooks/integration/CourtVision_Video_to_2D_Shot_Chart.ipynb')
    return {p.relative_to(ROOT).as_posix(): digest_file(p) for p in sorted(files)}


def orient(image, degrees):
    if degrees == 0:
        return image.copy()
    if degrees == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    raise ValueError(f'Unexpected rotation {degrees}; review before import.')


def feature(image):
    small = cv2.resize(image, (128, 72), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (5, 5), 0)
    return cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32) / 255


def timestamp(seconds):
    minutes, seconds = divmod(seconds, 60)
    return f'{int(minutes):02d}:{seconds:06.3f}'


def contact_sheets(rows):
    title_font = ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf', 24)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 17)

    def render(subset, path):
        sheet = Image.new('RGB', (1600, 100 + ((len(subset)+1)//2)*515), (24, 30, 38))
        draw = ImageDraw.Draw(sheet)
        draw.text((18, 14), 'Next annotation batch: 14 unlabeled images / 10 clips / ONE physical court',
                  font=title_font, fill='white')
        draw.text((18, 52), 'Upright native-resolution images. All A/B/C/D positions and visibility states need manual annotation.',
                  font=font, fill=(205, 220, 235))
        for i, row in enumerate(subset):
            x, y = (i % 2)*800+12, 100+(i//2)*515
            draw.text((x, y), row['image_file'], font=font, fill='white')
            image = Image.open(BATCH / row['image_file']).convert('RGB')
            image.thumbnail((776, 437), Image.Resampling.LANCZOS)
            sheet.paste(image, (x, y+28))
            label = f"{row['timestamp']} | {row['category']} | source rotation {row['source_rotation_degrees']} deg (applied)"
            draw.text((x, y+471), label, font=font, fill=(205, 220, 235))
        sheet.save(path)

    render(rows, BATCH/'contact_sheet.png')
    for start in range(0, len(rows), 6):
        render(rows[start:start+6], BATCH/f'contact_sheet_page_{start//6+1:02d}.png')


def main():
    if (BATCH/'manifest.json').exists():
        raise RuntimeError('Batch already exists; refusing to overwrite images, provenance or labels.')
    plan = read_json(BATCH/'selection_plan.json')
    metadata = read_json(PREVIEW/'video_metadata.json')
    samples = read_json(PREVIEW/'frame_samples.json')
    prior_stats = read_json(PREVIEW/'source_file_stats_before.json')
    excluded = {v.casefold() for v in plan['excluded_videos']}
    new = {e['video_name']: e for e in metadata if e['classification']=='new'}
    assert set(new) == {s['video'] for s in plan['selections']}
    assert len(new) == 10 and len(plan['selections']) == 14
    assert not ({v.casefold() for v in new} & excluded)
    # This cache is accepted only while the underlying video/archive stats match.
    for path, stats in prior_stats.items():
        current = (ROOT/path).stat()
        assert {'size': current.st_size, 'mtime_ns': current.st_mtime_ns} == stats, path
    for sample in samples:
        assert digest_file(PREVIEW/sample['image_path']) == sample['image_sha256']
    with zipfile.ZipFile(ROOT/'data/videos/season2.zip') as archive:
        for entry in new.values():
            if entry['source_kind']=='zip_member':
                info = archive.getinfo(entry['zip_member'])
                assert info.file_size == entry['size_bytes']
                assert f'{info.CRC:08x}' == entry['zip_crc32']
                assert entry.get('temporary_member_sha256')

    print('Verified all 50 preview hashes and source metadata; hashing protected files.', flush=True)
    before = protected_hashes()
    dataset = Dataset(BATCH, schema=read_json(ROOT/'data/court_landmarks/landmark_schema.json'))
    source_hashes = {}
    for name, entry in new.items():
        print(f'Checking video provenance: {name}', flush=True)
        source_hashes[name] = (entry['temporary_member_sha256'] if entry['source_kind']=='zip_member'
                               else digest_file(ROOT/entry['source_path']))
    rows, features, original_hashes = [], {}, {}
    for n, selection in enumerate(plan['selections'], 1):
        name, index = selection['video'], selection['frame_index']
        meta = new[name]
        sample = next(s for s in samples if s['video_name']==name and s['frame_index']==index)
        raw = read_image(PREVIEW/sample['image_path'])
        assert raw.shape == (1080, 1920, 3)
        rotation = int(meta['rotation_metadata_degrees'])
        upright = orient(raw, rotation)
        matrix = ([[-1, 0, raw.shape[1]-1], [0, -1, raw.shape[0]-1], [0, 0, 1]]
                  if rotation==180 else [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        source = dict(
            kind='video_frame', video=name, path=meta['source_path'],
            archive_member=meta['zip_member'] or None, video_sha256=source_hashes[name],
            video_hash_method=('prior full ZIP-member SHA256; current archive stats/member CRC checked'
                               if meta['source_kind']=='zip_member' else 'full source file SHA256 at batch preparation'),
            frame_index=index, timestamp_seconds=sample['timestamp_seconds'],
            timestamp_source=sample['timestamp_source'], fps=meta['fps'], total_frames=meta['frame_count'],
            original_resolution=[1920, 1080], source_rotation_degrees=rotation,
            rotation_applied_degrees=rotation, remaining_rotation_degrees=0,
            native_to_annotation_pixel_transform=matrix,
            orientation_note='Lossless pixel permutation into upright display orientation; no resize, crop or interpolation.',
            preview_path=(PREVIEW/sample['image_path']).relative_to(ROOT).as_posix(),
            preview_sha256=sample['image_sha256'], selection_category=selection['category'],
            selection_note=selection['note'], potential_visibility_note=plan['visibility_assessment'],
            physical_court_note='All new recordings share one physical court per user; camera angles may differ.',
            license='User-provided recording; redistribution license unspecified', prior_experiment_use=False,
        )
        entry = dataset.add_image(upright, source, plan['court_group'],
                                  standard='unverified physical dimensions and court standard')
        slug = re.sub(r'[^a-zA-Z0-9]+', '_', Path(name).stem).strip('_')
        filename = f'images/{n:02d}_{slug}_f{index:07d}.png'
        destination = BATCH/filename
        assert not destination.exists()
        dataset.image_path(entry).rename(destination)
        entry['file'] = filename
        write_json(dataset.manifest_path, dataset.manifest)
        assert np.array_equal(dataset.load_image(entry), upright)
        assert np.array_equal(orient(dataset.load_image(entry), rotation), raw)
        features[entry['image_id']] = feature(upright)
        original_hashes[entry['image_id']] = sample['image_sha256']
        rows.append(dict(
            image_id=entry['image_id'], image_file=filename, source_video=name,
            source_path=meta['source_path'], zip_member=meta['zip_member'], frame_index=index,
            timestamp_seconds=sample['timestamp_seconds'], timestamp=timestamp(sample['timestamp_seconds']),
            timestamp_source=sample['timestamp_source'], source_rotation_degrees=rotation,
            rotation_applied_degrees=rotation, remaining_rotation_degrees=0,
            width=1920, height=1080, court_group=plan['court_group'],
            category=selection['category'], selection_note=selection['note'],
            potential_visibility_note=plan['visibility_assessment'],
            annotation_status='unlabeled', geometry_status='unverified',
        ))
        print(f"Prepared {filename}", flush=True)

    same_clip_pairs = []
    for i, a in enumerate(rows):
        for b in rows[i+1:]:
            if a['source_video'] != b['source_video']:
                continue
            distance = float(np.sqrt(np.mean((features[a['image_id']]-features[b['image_id']])**2)))
            same_clip_pairs.append(dict(source_video=a['source_video'],
                image_a=a['image_file'], image_b=b['image_file'],
                separation_seconds=abs(a['timestamp_seconds']-b['timestamp_seconds']),
                coarse_lab_rms=distance, near_duplicate_heuristic=distance < .025,
                reason_for_retaining='Visually checked complementary framing or foreground obstruction; see per-image notes.'))
    assert all(not p['near_duplicate_heuristic'] for p in same_clip_pairs), same_clip_pairs
    assert len({e['pixel_sha256'] for e in dataset.entries}) == 14

    selected = {(r['source_video'], r['frame_index']) for r in rows}
    write_json(BATCH/'selection_audit.json', dict(
        candidate_pool='50 verified native-resolution previews: five frames per new video, originally chosen across five temporal bins.',
        sample_coverage_limit='No exhaustive full-video scene search in this batch; short-lived views between preview candidates may be absent.',
        same_clip_pairs=same_clip_pairs,
        candidates=[dict(video=s['video_name'], frame_index=s['frame_index'],
                         selected=(s['video_name'], s['frame_index']) in selected,
                         reason=('See annotation_manifest for the selection rationale.' if (s['video_name'], s['frame_index']) in selected
                                 else 'Omitted to keep the batch small and limit repeated clip views; not a label-quality rejection.'))
                    for s in samples],
    ))
    write_json(BATCH/'annotation_manifest.json', dict(
        batch_id=plan['batch_id'], court_group=plan['court_group'], image_count=14,
        excluded_videos=plan['excluded_videos'], no_split_assigned=True,
        grouping_note='Keep all ten recordings together in any future split; different angles are not independent courts. Relationship to earlier courts is unverified.',
        images=rows,
    ))
    with (BATCH/'annotation_manifest.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    contact_sheets(rows)

    reopened = Dataset(BATCH)
    for entry in reopened.entries:
        reopened.load_image(entry)
        document, token = reopened.load(entry)
        assert token is None and document['review_status']=='draft'
        assert document['geometry_review']=='unverified'
        assert all(p['state']=='unlabeled' and p['xy'] is None for p in document['landmarks'])
        targets = training_targets(document)
        assert not any(targets['coordinate_mask']) and not any(targets['visibility_mask'])
    assert before == protected_hashes(), 'A protected pre-existing file changed.'
    labels = list((BATCH/'labels').rglob('*.json'))
    assert not labels
    for path, stats in prior_stats.items():
        current = (ROOT/path).stat()
        assert {'size': current.st_size, 'mtime_ns': current.st_mtime_ns} == stats
    checks = dict(
        prepared_images=14, source_videos=10, physical_court_groups=1,
        partial_visibility_candidates=sum(r['category']=='partial_visibility_candidate' for r in rows),
        native_resolution=[1920, 1080], upright_rotation_applied_images=sum(r['rotation_applied_degrees']==180 for r in rows),
        saved_annotation_files=0, unlabeled_landmarks=56, nonzero_training_masks=0,
        gui_dataset_reload_passed=True, lossless_inverse_rotation_check_passed=True,
        exact_duplicate_images=0, same_clip_near_duplicate_flags=0,
        protected_existing_files_unchanged=len(before), source_sizes_mtimes_unchanged=True,
        zip_members_extracted_this_run=0, training_or_splits_created=False,
    )
    write_json(BATCH/'verification.json', checks)
    write_json(BATCH/'protected_files_sha256.json', before)
    lines = [
        '# Next court landmark annotation batch', '',
        '14 unlabeled, upright 1920x1080 PNGs from all 10 new recordings. Four are deliberately harder '
        'partial-visibility candidates; these categories are selection notes, not visibility labels.', '',
        'All recordings belong to ONE physical court according to the user. Do not split by clip or camera angle. '
        'The relationship to courts in the earlier dataset remains unverified. No training split was assigned.', '',
        'Source videos IMG_3110.MOV, IMG_3111.MOV and video_test_5.mp4 are excluded. '
        'Existing annotations, validated training releases and the integration notebook are unchanged.', '',
        '## Open in the existing annotation GUI', '',
        'From the project root in the VS Code PowerShell terminal:', '',
        '```powershell',
        r'.\.venv\Scripts\python.exe -B tools\annotate_court_landmarks.py --dataset data/court_landmarks/batches/new_recordings_20261108',
        '```', '',
        'The first image is `images/01_all_angle2_2_f0037588.png`. All A/B/C/D states start unlabeled. '
        'Use the existing canonical paint definitions, not screen-left/right order. Several sports share this floor: '
        'verify the basketball paint intersections instead of confusing them with the large white rectangles or other colored lines. '
        'Use Not visible for a genuinely hidden/out-of-frame point and Uncertain when its identity/location is doubtful. '
        'Do not invent corners. Mark reviewed only after checking all four states; physical geometry stays unverified unless separately established.', '',
        'The GUI saves editable labels to this batch\'s `labels/` and plotted previews to `previews/`. '
        'No label JSON has been created by preparation. The 56 landmark states and coordinate/visibility training masks are all unset/zero.', '',
        '## Orientation and provenance', '',
        'Seven ZIP-derived images have been rotated 180 degrees by an exact pixel permutation. All 14 annotation images are upright, '
        '1920x1080, with zero remaining rotation. No resize/crop/interpolation was applied. Original preview PNGs and videos remain unchanged. '
        'For those seven images, source-to-annotation coordinates are x\'=1919-x and y\'=1079-y; the inverse is the same. '
        'Future labels must refer to these stored upright images, never directly to upside-down source coordinates.', '',
        '`manifest.json` and `landmark_schema.json` are compatible with the existing GUI. '
        '`annotation_manifest.csv` / `.json` provide filenames, video/member paths, zero-based frame indices, decoder timestamps, '
        'rotation, selection reasons and court group. The original schema was copied unchanged. Video hashes, preview hashes '
        'and exact pixel transforms are in `manifest.json`. No ZIP contents were extracted for this run: verified cached native frames were reused.', '',
        '## Selection and limitations', '',
        'Selection used the 50 preview frames already sampled across the complete new recordings, visual review at enlarged resolution, '
        'and a same-clip coarse Lab distance check (<0.025 flags possible duplicates). One frame per clip is the default; four clips '
        'have a second image for changed camera framing or meaningful foreground occlusion. Exact duplicates are absent. '
        'The heuristic is not a proof of independent scenes: repeated backgrounds across clips remain, and all images share one court. '
        'At least two paint corners appear potentially inspectable per selected image, but this is triage only. '
        'The annotator determines actual identities and visibility. No claim of genuine visibility-negative labels is made before review. '
        'Brief views absent from the 50-frame pool may be missed. Court dimensions and metric-homography compatibility are unverified.', '',
        '[Contact sheet](contact_sheet.png) | [CSV](annotation_manifest.csv) | [JSON](annotation_manifest.json) | [Verification](verification.json)', '',
        '| Image under images/ | Source video | Frame | Timestamp | Selection |',
        '|---|---|---:|---|---|',
    ]
    for row in rows:
        source = ('season2.zip :: ' if row['zip_member'] else '')+row['source_video']
        lines.append(f"| {Path(row['image_file']).name} | {source} | {row['frame_index']} | {row['timestamp']} | {row['category']} |")
    (BATCH/'README.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(json.dumps(checks, indent=2), flush=True)


if __name__ == '__main__':
    main()
