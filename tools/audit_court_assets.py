"""Read-only source audit; writes only the requested audit JSON, never source labels."""
from pathlib import Path
from collections import Counter
import argparse
import csv
import json
import os
import re
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from courtvision.landmark_annotations import read_json, write_json, project_path, utc_now
from courtvision.video_paths import get_project_root, resolve_video_path
from courtvision.shot_chart import inspect_video
from courtvision.camera_alignment import geometry_checked_calibrations


def audit_archive(path, root):
    record = dict(path=path.relative_to(root).as_posix(), bytes=path.stat().st_size, splits={})
    original_groups = {}
    with zipfile.ZipFile(path) as bundle:
        names = bundle.namelist()
        record['images'] = sum(n.lower().endswith(('.jpg','.jpeg','.png')) for n in names)
        record['readmes'] = {n:bundle.read(n).decode('utf-8', errors='replace') for n in names
                             if Path(n).name.lower().startswith('readme')}
        record['mask_members'] = [n for n in names if n.lower().endswith('.png')
            and any(k in n.lower() for k in ('mask','segmentationclass','segmentationobject'))]
        for name in names:
            if not name.endswith('_annotations.coco.json'):
                continue
            data = json.loads(bundle.read(name))
            split = str(Path(name).parent).replace('\\','/')
            count = Counter()
            bounds_errors = 0
            images = {r['id']:r for r in data['images']}
            for row in images.values():
                # Only the augmentation suffix is stripped. Court identity is not known.
                group = re.split(r'\.rf\.', row['file_name'])[0]
                original_groups.setdefault(group,set()).add(split)
            for row in data['annotations']:
                points = row.get('keypoints', [])
                image = images[row['image_id']]
                for offset in range(0, len(points), 3):
                    x,y,v = points[offset:offset+3]
                    count[str(v)] += 1
                    if v > 0 and not (0 <= x < image['width'] and 0 <= y < image['height']):
                        bounds_errors += 1
            record['splits'][split] = dict(images=len(images), annotations=len(data['annotations']),
                keypoint_visibility_counts=dict(count), annotated_keypoints_outside_image=bounds_errors,
                resolutions=dict(Counter(f"{r['width']}x{r['height']}" for r in images.values())), categories=data['categories'])
        record['upstream_basename_groups_crossing_splits'] = {k:sorted(v) for k,v in original_groups.items() if len(v)>1}
        record['overlap_check_limit'] = 'Filename-origin heuristic only; zero overlap does not establish distinct courts or scenes.'
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='data/court_landmarks/asset_audit.json')
    args = parser.parse_args()
    root = get_project_root()
    report = dict(created_at=utc_now(), videos=[], archives=[], legacy_calibrations=[],
        reviewed_outdoor_labels=[], notebooks=[], apidis_matches=[], directory_counts={})
    for name in ('IMG_3110.MOV','IMG_3111.MOV','video_test_5.mp4'):
        print(f'Auditing video + existing calibration identity: {name}', flush=True)
        try:
            path = resolve_video_path(name)
            video = inspect_video(path)
            accepted,excluded = geometry_checked_calibrations(root,video)
            report['videos'].append(dict(**{k:v for k,v in video.record().items() if k != 'path'},
                path=path.relative_to(root).as_posix(), bytes=path.stat().st_size,
                accepted_geometry_checked_anchors=len(accepted), accepted_reference_frames=[c.reference_frame for c in accepted],
                excluded_anchors=[dict(path=Path(r['path']).relative_to(root).as_posix(), reason=r['reason']) for r in excluded]))
        except (FileNotFoundError,ValueError) as exc:
            report['videos'].append(dict(name=name, error=str(exc)))
    for folder in ('data/court_mapping','data/court_keypoints_external','data/court_segmentation_external'):
        for path in sorted((root/folder).glob('*.zip')):
            report['archives'].append(audit_archive(path, root))
    for path in sorted((root/'data/court_mapping').glob('H_*.json')):
        data = read_json(path)
        report['legacy_calibrations'].append(dict(path=path.relative_to(root).as_posix(),
            source_video=data.get('source_video'), calibration_image=data.get('calibration_image'),
            resolution=data.get('image_resolution'), point_order=data.get('point_order'),
            note='Existing four-point observations; exact frame, ordering and geometry need review before dataset import.'))
    for path in sorted((root/'data/court_keypoints_outdoor/candidates/reviewed_keypoints').glob('*.json')):
        data = read_json(path)
        report['reviewed_outdoor_labels'].append(dict(path=path.relative_to(root).as_posix(),
            candidate_id=data.get('candidate_id'), status=data.get('status'), note=data.get('note')))
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in ('.git','.venv','.venv-video','__pycache__','.cache','node_modules')]
        for name in dirs+files:
            if 'apidis' in name.lower():
                report['apidis_matches'].append((Path(base)/name).relative_to(root).as_posix())
        for name in files:
            path = Path(base)/name
            if path.suffix == '.ipynb' and any(s in name.lower() for s in ('court','keypoint','segmentation')):
                report['notebooks'].append(path.relative_to(root).as_posix())
    for folder in ('data/court_mapping','data/court_keypoints_outdoor','data/court_segmentation_processed'):
        count = Counter()
        for path in (root/folder).rglob('*'):
            if path.is_file():
                count[f'{path.parent.relative_to(root/folder).as_posix()} | {path.suffix.lower()}'] += 1
        report['directory_counts'][folder] = dict(count)
    report['other_assets'] = dict(
        custom_yolo_images=len(list((root/'data/custom_yolo').rglob('*.jpg'))),
        custom_yolo_text_labels=len(list((root/'data/custom_yolo').rglob('*.txt'))),
        custom_yolo_note='Ball/hoop/player box dataset, not court keypoint labels. May contain related/duplicate frames.',
        basketball51_note='Saved shot-outcome manifests are not court keypoint annotations; check actual media availability.')
    manifest = root/'data/basketball51/manifest.csv'
    if manifest.exists():
        with manifest.open(encoding='utf-8-sig',newline='') as handle:
            rows = list(csv.DictReader(handle))
        report['other_assets'].update(basketball51_manifest_rows=len(rows),
            basketball51_manifest_media_present=sum((root/row['path']).is_file() for row in rows))
    report['notes'] = [
        'Segmentation masks/polygons are not keypoint labels; no automatic conversion performed.',
        'External keypoints have their own 33-ID schema and stretched 640px images; mapping to A/B/C/D remains a review task.',
        'No APIDIS download is inferred from documentation mentions.',
        'Geometry checks validate annotation/model consistency, not surveyed physical dimensions.',
        'Licenses are upstream declarations preserved for attribution review, not newly granted rights.']
    write_json(project_path(args.output), report)
    print(f"Wrote {args.output}: {len(report['archives'])} archives, {len(report['reviewed_outdoor_labels'])} existing outdoor labels.")
    for row in report['videos']:
        print(json.dumps(row, indent=2))


if __name__ == '__main__':
    main()
