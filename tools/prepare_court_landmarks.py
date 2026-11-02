"""Prepare native-pixel review images; never train a model or infer keypoints.

Relative dataset/image paths are anchored to the checkout, not the shell cwd.
"""
from pathlib import Path
import argparse
import csv
import json
import sys
import zipfile

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from courtvision.landmark_annotations import (Dataset, digest_file, project_path, read_image,
    read_json, write_json, split_proposal, training_targets, geometry_warnings)
from courtvision.video_paths import resolve_video_path, get_project_root
from courtvision.shot_chart import inspect_video


def relative(path):
    path = Path(path).resolve()
    root = get_project_root()
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)


def feature(image):
    # Coarse appearance suppresses small player motions; not a court/scene detector.
    small = cv2.resize(image, (48, 27), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (5, 5), 0)
    return cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32).ravel()/255


def unusable_frame_reason(image):
    gray = cv2.cvtColor(cv2.resize(image,(96,54),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
    return 'nearly_uniform_frame_without_useful_court_detail' if float(gray.std()) < 2. else None


def archive_unlabeled_uniform_frames(dataset):
    """Exclude generated blank frames from the active manifest; keep files/provenance.

    Saved labels/drafts are never removed or changed by this cleanup.
    """
    excluded, active = [], []
    for entry in dataset.entries:
        final,draft,_ = dataset.paths(entry)
        reason = (unusable_frame_reason(dataset.load_image(entry))
                  if entry['source']['kind']=='video_frame' and not final.exists() and not draft.exists() else None)
        if reason:
            excluded.append(dict(image=entry,reason=reason))
        else:
            active.append(entry)
    if excluded:
        dataset.manifest.setdefault('excluded_images',[]).extend(excluded)
        dataset.manifest['images'] = active
        dataset.entries = active
        write_json(dataset.manifest_path,dataset.manifest)
    return excluded


def select_diverse(indices, features, *, maximum, min_gap_frames, threshold):
    """Greedy farthest appearance, with a temporal gap and a maximum budget."""
    if not indices:
        return []
    vectors = np.asarray(features)
    chosen = [0]
    distance = np.full(len(indices), np.inf)
    while len(chosen) < maximum:
        delta = np.sqrt(np.mean((vectors-vectors[chosen[-1]])**2, axis=1))
        distance = np.minimum(distance, delta)
        allowed = np.array([all(abs(i-indices[c]) >= min_gap_frames for c in chosen)
                            for i in indices])
        allowed[chosen] = False
        scores = np.where(allowed, distance, -1.)
        best = int(np.argmax(scores))
        if scores[best] < threshold:
            break
        chosen.append(best)
    return sorted(indices[i] for i in chosen)


def read_at(cap, index):
    if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
        raise ValueError(f'Video decoder could not seek to frame {index}.')
    ok, image = cap.read()
    if not ok or image is None:
        raise ValueError(f'Cannot decode requested frame {index}.')
    position = cap.get(cv2.CAP_PROP_POS_FRAMES)
    if abs(position-(index+1)) > .5:
        raise ValueError(f'Decoder reports frame position {position}, expected {index+1}.')
    return image


def extract(dataset, video_name, *, court_group, maximum=12, candidates=96,
            min_gap_seconds=10., threshold=.045, license_text='unknown; confirm recording rights',
            source_url=None, standard='unknown'):
    if maximum < 1 or candidates < maximum or candidates > 5000 or min_gap_seconds < 0 or threshold <= 0:
        raise ValueError('Use 1 <= max-frames <= candidates <= 5000, a nonnegative gap and positive diversity threshold.')
    path = resolve_video_path(video_name)
    print(f'Inspecting {path.name}; hashing source video for provenance...', flush=True)
    video = inspect_video(path)
    sha = video.sha256
    indices = np.unique(np.linspace(0, video.frames-1, min(candidates, video.frames), dtype=int)).tolist()
    cap = cv2.VideoCapture(str(path))
    vectors, good, failures = [], [], []
    try:
        for n, index in enumerate(indices):
            try:
                image = read_at(cap, index)
                if image.shape[:2] != (video.height, video.width):
                    raise ValueError('Frame dimensions differ from source metadata.')
                reason = unusable_frame_reason(image)
                if reason:
                    raise ValueError(reason)
                vectors.append(feature(image))
                good.append(index)
            except ValueError as exc:
                failures.append(dict(frame_index=index, reason=str(exc)))
            if (n+1) % 12 == 0 or n+1 == len(indices):
                print(f'{path.name}: inspected {n+1}/{len(indices)} candidates across {video.frames} frames', flush=True)
        selected = select_diverse(good, vectors, maximum=maximum,
            min_gap_frames=max(1, round(min_gap_seconds*video.fps)), threshold=threshold)
        entries = []
        for index in selected:
            image = read_at(cap, index)
            source = dict(kind='video_frame', video=path.name, path=relative(path), video_sha256=sha,
                frame_index=index, timestamp_seconds=index/video.fps, fps=video.fps,
                total_frames=video.frames, original_resolution=[video.width, video.height],
                sampling_method='uniform_candidates_then_coarse_Lab_diversity_v1',
                license=license_text, source_url=source_url)
            entry = dataset.add_image(image, source, court_group, standard=standard)
            entries.append(entry['image_id'])
            print(f'Saved native {video.width}x{video.height} review image: frame {index}', flush=True)
    finally:
        cap.release()
    if not selected:
        raise ValueError(f'No decodable candidate frames: {failures[:3]}')
    report = dict(video=path.name, video_sha256=sha, total_frames=video.frames, fps=video.fps,
        resolution=[video.width, video.height], candidate_frames=indices, selected_frames=selected,
        image_ids=entries, failures=failures, maximum=maximum, minimum_gap_seconds=min_gap_seconds,
        diversity_threshold=threshold, note='Heuristic coverage, not verified scene or court detection. '
        'A static camera may produce fewer images. Brief cuts between candidates may be missed. Review every image.')
    write_json(dataset.root/f'sampling_{path.stem}_{sha[:12]}.json', report)
    archive_unlabeled_uniform_frames(dataset)
    return report


def import_outdoor(dataset):
    folder = project_path('data/court_keypoints_outdoor/candidates')
    with (folder/'candidate_manifest.csv').open(encoding='utf-8-sig', newline='') as handle:
        candidates = list(csv.DictReader(handle))
    with (folder/'outdoor_group_split.csv').open(encoding='utf-8-sig', newline='') as handle:
        groups = {r['candidate_id']: r for r in csv.DictReader(handle)}
    archives = list(project_path('data/court_segmentation_external').glob('*.zip'))
    provenance = {}
    # Exact decoded-pixel equality, not filename alone, establishes archive origin.
    for archive in archives:
        with zipfile.ZipFile(archive) as bundle:
            members = {Path(name).name: name for name in bundle.namelist() if name.lower().endswith(('.jpg','.png','.jpeg'))}
            readme = '\n'.join(bundle.read(n).decode('utf-8', errors='replace') for n in bundle.namelist()
                               if Path(n).name.lower().startswith('readme'))
            for row in candidates:
                member = members.get(row['original_filename'])
                if not member:
                    continue
                image = cv2.imdecode(np.frombuffer(bundle.read(member), dtype=np.uint8),
                                    cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
                if np.array_equal(image, read_image(folder/row['filename'])):
                    provenance[row['candidate_id']] = dict(archive=relative(archive), archive_member=member,
                        license='CC BY 4.0 (upstream uploader declaration; verify attribution/rights)' if 'CC BY 4.0' in readme else 'unknown',
                        source_url='https://universe.roboflow.com/segmentation-datasets/basketball_court_segmentation'
                            if 'segmentation-datasets' in readme else None,
                        archive_origin_verified_by='decoded native pixel equality', upstream_readme=readme)
    imported = []
    for row in candidates:
        path = folder/row['filename']
        label = folder/'reviewed_keypoints'/f"{path.stem}.json"
        source = dict(kind='curated_photo', path=relative(path), sha256=digest_file(path),
            upstream_group=row['source_id'], upstream_filename=row['original_filename'], candidate_id=int(row['candidate_id']),
            license='unknown; archive match not established', source_url=None,
            prior_experiment_use=True, original_resolution=list(read_image(path).shape[1::-1]))
        source.update(provenance.get(row['candidate_id'], {}))
        points, standard = None, 'unknown outdoor court; verify markings and dimensions'
        if label.exists():
            old = read_json(label)
            if old.get('point_order') != list('ABCD'):
                raise ValueError(f'Unexpected existing point order; import needs explicit review: {label}')
            points = old['source_points']
            source['label_candidate'] = dict(path=relative(label), sha256=digest_file(label),
                original_status=old.get('status'), original_note=old.get('note'), import_status='draft_requires_recheck')
            if int(row['candidate_id']) == 141:
                standard = 'nonstandard/trapezoidal paint; incompatible with nominal rectangular paint'
        group = groups.get(row['candidate_id'], {}).get('court_group', 'external_unknown_court_collection')
        entry = dataset.add_image(read_image(path), source, group, standard=standard, label_candidate=points)
        # Preserve the old geometry warning without claiming a new annotation review.
        if int(row['candidate_id']) == 141:
            document, token = dataset.load(entry)
            if document['geometry_review'] == 'unverified':
                document.update(geometry_review='different', geometry_note='Existing annotation flags trapezoidal paint; do not use the nominal rectangle homography.')
                dataset.save(entry, document, token)
        imported.append(entry['image_id'])
    report = dict(images=len(imported), existing_label_candidates=sum('label_candidate' in e['source'] for e in dataset.entries
        if e['image_id'] in imported), archive_matches=len(provenance), image_ids=imported,
        note='Existing labels copied as drafts; segmentation masks never converted into keypoints.')
    write_json(dataset.root/'outdoor_import.json', report)
    print(json.dumps({k:v for k,v in report.items() if k != 'image_ids'}, indent=2), flush=True)
    return report


def validate_dataset(dataset):
    counts = dict(images=0, saved_labels=0, recovered_drafts=0, reviewed=0,
                  unlabeled=0, visible=0, not_visible=0, uncertain=0)
    issues, records = [], []
    for entry in dataset.entries:
        try:
            dataset.load_image(entry)
            document, _ = dataset.load(entry)
            counts['images'] += 1
            final, draft, _ = dataset.paths(entry)
            counts['saved_labels'] += final.exists()
            counts['recovered_drafts'] += draft.exists()
            counts['reviewed'] += document['review_status'] == 'reviewed'
            for row in document['landmarks']:
                counts[row['state']] += 1
            warnings = geometry_warnings(document)
            records.append(dict(image_id=entry['image_id'], review_status=document['review_status'], geometry_warnings=warnings))
        except (ValueError, OSError, KeyError) as exc:
            issues.append(dict(image_id=entry['image_id'], error=str(exc)))
    result = dict(counts=counts, errors=issues, annotations=records)
    write_json(dataset.root/'validation.json', result)
    print(json.dumps(dict(counts=counts, errors=issues), indent=2))
    if issues:
        raise ValueError('Dataset validation failed; see validation.json.')
    return result


def export_reviewed(dataset):
    records, skipped = [], []
    for entry in dataset.entries:
        dataset.load_image(entry)
        document, _ = dataset.load(entry)
        # Export committed Save results only, not an autosaved review checkbox.
        final, draft, _ = dataset.paths(entry)
        reason = ('no_saved_label' if not final.exists() else 'unsaved_draft' if draft.exists()
                  and draft.stat().st_mtime_ns > final.stat().st_mtime_ns else
                  'not_reviewed' if document['review_status'] != 'reviewed' else None)
        if reason:
            skipped.append(dict(image_id=entry['image_id'], reason=reason))
            continue
        records.append(dict(image_id=entry['image_id'], image=entry, targets=training_targets(document)))
    result = dict(schema=dataset.schema, records=records, skipped=skipped,
        note='Pixel keypoint targets only. Geometry-compatible=false samples must not supervise nominal-template homography. '
             'Apply both masks; zero placeholders are not observed locations. Review split_proposal.json separately.')
    write_json(dataset.root/'training_index.json', result)
    print(f'Exported {len(records)} reviewed records; skipped {len(skipped)} drafts/unlabeled images.')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='data/court_landmarks')
    commands = parser.add_subparsers(dest='command', required=True)
    video = commands.add_parser('extract', help='Sample a complete video; export native pixels only.')
    video.add_argument('--video', required=True)
    video.add_argument('--court-group', required=True, help='Reuse the SAME group for recordings of the same court/site.')
    video.add_argument('--max-frames', type=int, default=12)
    video.add_argument('--candidates', type=int, default=96)
    video.add_argument('--min-gap-seconds', type=float, default=10.)
    video.add_argument('--diversity-threshold', type=float, default=.045)
    video.add_argument('--license', default='unknown; confirm recording rights')
    video.add_argument('--source-url')
    video.add_argument('--court-standard', default='unknown; manual geometry review required')
    for name in ('import-outdoor', 'validate', 'split', 'export'):
        commands.add_parser(name)
    args = parser.parse_args()
    dataset = Dataset(args.dataset)
    if args.command == 'extract':
        extract(dataset, args.video, court_group=args.court_group, maximum=args.max_frames,
            candidates=args.candidates, min_gap_seconds=args.min_gap_seconds, threshold=args.diversity_threshold,
            license_text=args.license, source_url=args.source_url, standard=args.court_standard)
    elif args.command == 'import-outdoor':
        import_outdoor(dataset)
    elif args.command == 'validate':
        validate_dataset(dataset)
    elif args.command == 'export':
        export_reviewed(dataset)
    elif args.command == 'split':
        proposal = split_proposal(dataset.entries)
        write_json(dataset.root/'split_proposal.json', proposal)
        print(f"Proposed {len(proposal['groups'])} independent groups. Review court identities before using this split.")


if __name__ == '__main__':
    main()
