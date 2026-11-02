"""Build a separate, hash-verified landmark experiment dataset; never train a model.

Run validate_court_landmarks.py first, then supply independently reviewed findings.
Unreviewed external examples are never promoted by structural checks alone.
"""
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import zipfile

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from courtvision.landmark_annotations import (Dataset, digest_file, empty_annotation,
    project_path, read_json, training_targets, validate_annotation, write_json, write_png)
from tools.validate_court_landmarks import (CANONICAL_MAPPING, check_split_leakage,
    local_ready, signed_area, write_csv)

SOURCE_URL = 'https://universe.roboflow.com/basketball-tlvxk/court-detection-pfu4c/dataset/11'
EXTERNAL_GROUP = 'external_indoor_venues_not_verified_train_only'


def verify_hashes(hashes, root):
    changed = [name for name, value in hashes.items()
               if not (root/name).is_file() or digest_file(root/name) != value]
    if changed:
        raise ValueError('Inputs changed since audit: ' + ', '.join(changed))
    return dict(checked=len(hashes), changed=[])


def schema_evidence(category):
    """COCO skeleton positions are 1-based indexes, NOT numeric landmark IDs."""
    ids = category['keypoints']
    if len(ids) != 33 or len(set(ids)) != 33:
        raise ValueError('Expected the unique 33-ID external schema.')
    edges = []
    for a, b in category['skeleton']:
        if not (1 <= a <= len(ids) and 1 <= b <= len(ids)):
            raise ValueError('Invalid COCO skeleton index.')
        edges.append([ids[a-1], ids[b-1]])
    edge_set = {frozenset(pair) for pair in edges}
    required = [('04','05'), ('04','12'), ('05','14'), ('12','13'), ('13','14'),
                ('37','38'), ('38','30'), ('37','28'), ('28','29'), ('29','30')]
    if not all(frozenset(pair) in edge_set for pair in required):
        raise ValueError('External skeleton does not support the reviewed paint mapping.')
    return dict(original_category=category, named_skeleton_edges=edges,
        mapping=CANONICAL_MAPPING, required_paint_edges=required,
        definition_limit='Original export defines numeric IDs and adjacency, not a named metric '
                         'coordinate table. Physical roles are inferred from this skeleton and visual review.',
        right_orientation='38/30/28/37 preserves the CourtVision above-court winding; '
                          '37/28/30/38 mirrors it. This is a basket-local frame, not a full-court transform.')


def eligible_baskets(row):
    """Conservative whole-image single-basket policy; no crops or inferred points."""
    if row.get('errors') or not row.get('all_ids'):
        return []
    result = []
    for side, ids in CANONICAL_MAPPING.items():
        points = [row['all_ids'][name] for name in ids]
        other = CANONICAL_MAPPING['right' if side == 'left' else 'left']
        # Even partly labeled second baskets are held for a future ROI/multi-instance policy.
        if any(row['all_ids'][name]['visibility'] > 0 for name in other):
            continue
        xy = np.asarray([p['xy'] for p in points], dtype=np.float32)
        inside = ((xy[:,0] >= 0) & (xy[:,0] < row['width']) &
                  (xy[:,1] >= 0) & (xy[:,1] < row['height'])).all()
        if (all(p['visibility'] == 2 and p['in_bounds'] for p in points)
                and np.isfinite(xy).all() and inside and cv2.isContourConvex(xy)
                and signed_area(xy) > 1000):
            result.append(side)
    return result


def select_representatives(rows):
    """One median origin per recording/side, choosing a deterministic archive member.

    This is a review worklist, never automatic approval. Other photometric variants
    are withheld so the default experiment does not inflate independent sample counts.
    """
    groups = defaultdict(dict)
    for row in rows:
        sides = eligible_baskets(row)
        if len(sides) == 1:
            groups[row['recording_group'], sides[0]].setdefault(row['origin'], row)
    selected = []
    for (_, side), origins in sorted(groups.items()):
        ordered = sorted(origins.values(), key=lambda r: r['origin'])
        selected.append(dict(ordered[len(ordered)//2], target_basket=side))
    return selected


def approved_external(rows, findings):
    lookup = {r['key']: r for r in rows}
    seen, origins, result = set(), set(), []
    for review in findings:
        key = review['key']
        if key in seen or key not in lookup:
            raise ValueError('Duplicate or unknown external review key: ' + key)
        seen.add(key)
        row = lookup[key]
        if review['pixel_sha256'] != row['pixel_sha256']:
            raise ValueError('Stale external visual review: ' + key)
        if review['decision'] != 'pixel_ready':
            continue
        if review['target_basket'] not in eligible_baskets(row):
            raise ValueError('Approved external example fails single-basket eligibility: ' + key)
        if row['origin'] in origins:
            raise ValueError('Only one member per augmentation origin is allowed.')
        origins.add(row['origin'])
        result.append((row, review))
    return result


def external_document(entry, schema, row, side, review):
    document = empty_annotation(entry, schema)
    document['review_status'] = 'reviewed'
    document['geometry_note'] = ('FIBA-targeted source; rectangular paint roles visually checked. '
        'Physical dimensions and line-edge convention are not surveyed. Pixel training only.')
    document['notes'] = 'Derived copy of original COCO points; no inferred, clamped or corrected coordinates.'
    document['review_provenance'] = dict(kind='assistant_visual_audit', finding=review)
    for point, source_id in zip(document['landmarks'], CANONICAL_MAPPING[side]):
        raw = row['all_ids'][source_id]
        if raw['visibility'] != 2 or not raw['in_bounds']:
            raise ValueError('External release requires four observed in-bounds points.')
        point.update(state='visible', xy=list(raw['xy']), external_id=source_id)
    validate_annotation(document, entry, schema)
    return document


def free_throw_collinearity(row, side):
    """Independent source point 13/29 supports line consistency, not metric scale.

    The original skeleton places this point between B and C. Never turn its
    COCO occlusion or missing state into an observed validation measurement.
    """
    middle_id = '13' if side == 'left' else '29'
    middle = row['all_ids'].get(middle_id)
    result = dict(key=row['key'],side=side,midpoint_id=middle_id,
        midpoint_visibility=middle['visibility'] if middle else None,
        observed_residual_px=None)
    if middle and middle['visibility'] == 2 and middle['in_bounds']:
        names = CANONICAL_MAPPING[side]
        b, c = (np.asarray(row['all_ids'][n]['xy'],float) for n in names[1:3])
        vector, offset = c-b, np.asarray(middle['xy'],float)-b
        length = np.linalg.norm(vector)
        if length > 0:
            result['observed_residual_px'] = float(abs(vector[0]*offset[1]-vector[1]*offset[0])/length)
    return result


def record(entry, doc, image_path, label_path, split, *, source_kind):
    root = project_path('.')
    source = entry['source']
    return dict(image_id=entry['image_id'], image_path=image_path.relative_to(root).as_posix(),
        label_path=label_path.relative_to(root).as_posix(), image_sha256=digest_file(image_path),
        label_sha256=digest_file(label_path), width=entry['width'], height=entry['height'],
        source_kind=source_kind, split=split, court_group=entry['court_group'],
        video_sha256=source.get('video_sha256'), upstream_group=source.get('upstream_group'),
        recording_group=source.get('recording_group'), target_basket=source.get('target_basket'),
        pixel_sha256=entry['pixel_sha256'], parent_image=source.get('origin',entry['image_id']),
        targets=training_targets(doc), metric_homography_ready=False)


def verify_release(path):
    """Decode every release image and reload every label/target before declaring ready."""
    dataset = Dataset(path)
    records = read_json(path/'training_index.json')['records']
    lookup = {r['image_id']: r for r in records}
    if len(lookup) != len(records) or set(lookup) != {e['image_id'] for e in dataset.entries}:
        raise ValueError('Release index/manifest image mismatch.')
    for entry in dataset.entries:
        dataset.load_image(entry)
        label, _, _ = dataset.paths(entry)
        doc = read_json(label)
        validate_annotation(doc, entry, dataset.schema)
        row = lookup[entry['image_id']]
        if digest_file(label) != row['label_sha256'] or training_targets(doc) != row['targets']:
            raise ValueError('Release label or target hash mismatch.')
        if row['image_sha256'] != entry['sha256']:
            raise ValueError('Release image hash mismatch.')
    split_records = []
    for split in ('train','validation','test'):
        subset = read_json(path/'splits'/f'{split}.json')['records']
        if subset != [r for r in records if r['split'] == split]:
            raise ValueError('Split manifest does not match the release index.')
        split_records.extend(subset)
    check_split_leakage(split_records)
    return dict(images_decoded=len(records), labels_reloaded=len(records), leakage_check='passed')


def write_report(output, audit, counts, findings, local, external_summary, verification):
    def link(path):
        return Path(os.path.relpath(path,output)).as_posix()
    root = project_path('.')
    decisions = {r['image_id']:r for r in findings['local']}
    local_by_id = {e['image_id']:e for e in read_json(project_path(findings['local_dataset'])/'manifest.json')['images']}
    centers = read_json(output/'free_throw_collinearity.json')
    residuals = [r['observed_residual_px'] for r in centers if r['observed_residual_px'] is not None]
    text = ['# CourtVision: reviewed first CNN experiment dataset', '',
        '**Ready for a small pixel-keypoint/visibility experiment. Not a validated automatic homography system.** '
        'No model was trained. Source annotations and inference code were not changed.', '',
        '## Exact release counts', '',
        '| Partition | Images | With coordinate targets | Visibility-only | Local | External |',
        '|---|---:|---:|---:|---:|---:|']
    for name, info in counts['splits'].items():
        text.append(f"| {name} | {info['images']} | {info['coordinate_images']} | "
                    f"{info['images']-info['coordinate_images']} | {info['local']} | {info['external']} |")
    text += ['', f"**{counts['total']} total images; {counts['local_accepted']} accepted local images and "
        f"{counts['external_accepted']} accepted external images.** The external subset has "
        f"{counts['external_unique_origins']} distinct pre-augmentation origins from "
        f"{counts['external_recording_groups']} inferred recording groups, with basket sides "
        f"{counts['external_baskets']}. No photometric siblings inflate this release.", '',
        '[Training index](training_index.json), [train](splits/train.json), '
        '[validation](splits/validation.json), [test](splits/test.json), [machine-readable counts](summary.json). '
        'Consume the explicit manifests and masks; do not glob all original source folders.', '',
        '## Local revalidation', '',
        f"All {len(local)} saved files were revalidated. Review states: "
        f"{dict(Counter(r.get('review_status') for r in local))}; "
        f"draft files: {sum(r['draft_file'] for r in local)}; "
        f"structural errors: {sum(bool(r['errors']) for r in local)}; "
        f"warnings: {sum(bool(r['warnings']) for r in local)}.", '',
        f"States across all local landmarks: {dict(Counter(s for r in local for s in r.get('states',{}).values()))}. "
        f"Geometry flags: {dict(Counter(r.get('geometry_review') for r in local))}. "
        'A/B/C/D order, uniqueness, native dimensions, pixel bounds and image hashes were checked. '
        'Every fully visible quad is convex and has the expected image winding. Hidden coordinates stay null.', '',
        f"Accepted: **{counts['local_accepted']}** ({counts['local_coordinate_images']} coordinate-supervised, "
        f"{counts['local_visibility_only']} visibility-only). Needs manual review: **{counts['local_needs_review']}**. "
        f"Excluded without supervision: **{counts['local_excluded']}**.", '',
        'The five corrections were not automatically passed: 030/031/032 were visually inspected against the '
        'visible narrower lane, and 146/148 were inspected with their new all-not-visible states. '
        'The latter two are not four-point coordinate examples. Candidate 141 retains four uncertain '
        'landmarks and remains excluded; no points need to be fabricated. Unchanged earlier visual findings '
        'were carried forward only after exact label-hash comparison.', '',
        '| GUI image | Source | A/B/C/D states | Disposition | Split |',
        '|---|---|---|---|---|']
    for row in local:
        finding = decisions[row['image_id']]
        accepted = local_ready(row,finding)
        kind = ('coordinate + visibility' if row['visible_points'] else 'visibility only') if accepted else finding['decision']
        split = findings['court_group_assignments'][local_by_id[row['image_id']]['court_group']] if accepted else 'excluded'
        overlay = link(root/finding['evidence'])
        text.append(f"| {row['index']+1} | [{row['source']}]({overlay}) | "
            f"{' / '.join(row['states'][k] for k in 'ABCD')} | {kind} | {split} |")
    text += ['', f"[Complete validator diagnostics]({link(audit/'local_annotations.json')}) and "
        '[release decisions](local_dispositions.json) include exact coordinates and reasons.', '',
        '## External schema and mapping verification', '',
        f"Decoded and structurally audited all **{external_summary['images']}** archive images. "
        f"The original splits contain {external_summary['split_counts']}; there are "
        f"{external_summary['distinct_origins']} pre-augmentation origins and "
        f"{external_summary['distinct_recording_groups']} inferred recording groups. All splits use the same "
        '33 named IDs and COCO skeleton. The source declares FIBA-targeted data and CC BY 4.0. '
        f'[Original dataset/version]({SOURCE_URL}).', '',
        '| CourtVision | Nominal template metres | Left basket ID | Right basket ID |',
        '|---|---|---|---|']
    schema = read_json(output/'landmark_schema.json')
    for i,point in enumerate(schema['landmarks']):
        text.append(f"| {point['id']} | {point['court_xy']} | {CANONICAL_MAPPING['left'][i]} | {CANONICAL_MAPPING['right'][i]} |")
    text += ['', 'The original skeleton connects left baseline 04–05, lane sides 04–12 and 05–14, '
        'and free-throw chain 12–13–14. Its right counterparts are 37–38, 38–30, 37–28 and 28–29–30. '
        'These edges are obtained by resolving the skeleton\'s 1-based array indexes through the exact ID list. '
        'The right order 38/30/28/37 agrees with the observed corners and CourtVision handedness; the historical '
        '37/28/30/38 order reverses it. No integration or historical notebook was edited.', '',
        '**Definition limit:** the original export supplies numeric IDs and topology, not an author-provided '
        'named metric coordinate table. The physical interpretation is supported by the original adjacency '
        'and representative images, rather than claimed as a published named legend. The other 25 IDs remain '
        'unmapped in training. See [original category and resolved skeleton](mapping_evidence.json).', '',
        f"Inspected {counts['external_reviewed']} full-image overlays and enlarged raw corner crops, spanning "
        'both ends and the eligible recording groups. Approval applies only to the exact reviewed pixel hash. '
        f"For {len(residuals)} accepted examples with an observed auxiliary 13/29 center, the maximum "
        f"distance from its free-throw B–C line is {max(residuals,default=0):.3f} native pixels. "
        'Occluded centers are excluded from this diagnostic. This supports label geometry consistency, '
        'not metric scale or accurate homography away from the paint. '
        '[Independent line check](free_throw_collinearity.json).', '',
        '## Visibility, selection and withheld external records', '',
        f"All external COCO states: {external_summary['visibility']}. "
        f"There are {len(external_summary['out_of_bounds_labeled_points'])} labeled points outside "
        'the native pixel grid across all 33 IDs; none belongs to the eight paint IDs. '
        'No coordinates were clamped. COCO v=0 means unannotated, not known invisible; v=1 is occluded, '
        'not an observed coordinate. The converted subset uses only v=2, in-bounds, visibly supported paint points.', '',
        'Whole-image policy: exactly one complete paint quad, no labeled opposite paint, convex positive '
        'winding and projected area greater than 1,000 pixels at 640×640, plus visual acceptance. '
        'No ground-truth-dependent crops or duplicate conflicting basket targets were introduced. '
        'One median origin per eligible recording/side was selected for the detailed review. '
        'The remainder is an expansion queue, not silently approved training data.', '',
        '| External disposition | Images |', '|---|---:|']
    text.extend(f'| {status} | {n} |' for status,n in counts['external_dispositions'].items())
    text += ['', '[Every external record](external_dispositions.csv) has an explicit disposition. '
        '[Hash-bound visual decisions](review_findings.json) name all reviewed examples and hold reasons. '
        'Some source v=2 points overlap players/feet; those images and their siblings are withheld, '
        'with no edits to the original annotations. Unreviewed candidates are not necessarily incorrect.', '',
        'The original images were already stretched to 640×640; true camera resolution is unavailable. '
        'Derived PNGs retain these native pixels. `sources/` preserves raw COCO annotations, all 33 IDs, '
        'archive/member hashes, original split, origin, recording group, target basket and license attribution. '
        '[Published preprocessing and augmentation settings]('+SOURCE_URL+').', '',
        '## Leakage controls and limitations', '',
        f"**{len(external_summary['upstream_split_overlap']['recording_group'])} of "
        f"{external_summary['distinct_recording_groups']} inferred recordings cross the original partitions.** "
        'Those partitions are discarded. Exact origin/pixel disjointness alone misses adjacent-frame leakage.', '',
        'All accepted external material belongs to one conservative training group. Different game names '
        'may share an arena, and home/away filename order is not sufficient to identify the venue. '
        'This avoids guessing venue identities and provides no external-domain validation benchmark. '
        'Local splits keep known courts, IMG_3110/IMG_3111 recordings, upstream photo origins and exact '
        'pixels together. All unknown outdoor photo sources are grouped together. The inspected external '
        'broadcast arenas differ from the local outdoor/covered courts and the small video_test_5 gym.', '',
        'The release passed checks for shared court groups, video hashes, upstream origins, pixel hashes '
        'and parent images across partitions. [Verification](verification.json). These checks cover known '
        'provenance, not every possible unknown near-duplicate.', '',
        'Physical court standards remain a separate gate. CourtVision uses a nominal 4.9 m lane width and '
        '5.8 m free-throw depth. FIBA specifies lane/boundary edge conventions; an image alone does not '
        'certify those physical measurements. The corrected narrow-lane photos may use another standard '
        'and must not be treated as 4.9 m ground truth. '
        '[FIBA 2024 rules, Article 2.5.3](https://assets.fiba.basketball/image/upload/documents-corporate-fiba-official-rules-2024-v10a.pdf).', '',
        '**Zero metric-homography targets are certified.** Line thickness, unknown dimensions, lens '
        'distortion, pixel annotation noise and narrow/partial views can distort downstream homography. '
        'Four fitted points alone cannot independently verify a court. Keep the existing geometry checks '
        'and manual calibration fallback; do not install a learned transform into the pipeline on this evidence.', '',
        'This is a small development experiment, with only two coordinate-bearing test images and few '
        'negative visibility targets in training. The 37 selected external images are biased toward clear '
        'single-basket views. Broadcast arenas differ from handheld/local footage. Some local photos were '
        'used in earlier experiments: checkpoints trained on those photos cannot support independent '
        'holdout claims. Use a fresh experiment with documented checkpoint provenance and collect additional '
        'untouched courts/videos for a reliable final evaluation.', '',
        '## Verification, files and next action', '',
        f"Reloaded and decoded all {verification['images_decoded']} release images and "
        f"{verification['labels_reloaded']} labels. All {verification['protected_inputs']['checked']} protected "
        'original files retained their hashes, including source annotations/images, the external ZIP, '
        'CourtVision modules and the integration notebook. Original local JSON files are copied byte-for-byte; '
        'external coordinates are copied without numerical modification.', '']
    test_log = audit/'tests.txt'
    if test_log.exists():
        raw = test_log.read_bytes()
        log = raw.decode('utf-16' if raw.startswith((b'\xff\xfe',b'\xfe\xff')) else 'utf-8',errors='replace')
        match = re.search(r'Ran (\d+) tests in',log)
        if match and re.search(r'^OK\s*$',log,re.MULTILINE):
            text += [f"**{match.group(1)} focused tests passed.** [Test log]({link(test_log)}).", '']
    text += ['The tracked additions are the preparation script, its tests, the reviewed configuration and '
        'preparation guide; `.gitignore` now excludes reproducible release media. '
        'No integration notebook, teammate model or scoring logic was modified. No commit or push was made.', '',
        '**Next action:** this snapshot can be frozen for the first small CNN keypoint/visibility experiment. '
        'A future trainer must honor both masks, handle zero coordinate targets safely and evaluate only '
        'observable points. Expanding the unreviewed external queue and adding independent local holdouts '
        'should precede claims of useful homography accuracy. No further local reannotation is required '
        'to run this limited experiment.', '',
        f"[Reproduction and consumer instructions]({link(root/'docs/court_landmark_training_preparation.md')}).", '']
    (output/'REPORT.md').write_text('\n'.join(text),encoding='utf-8')


def prepare(audit, findings_path, output):
    root = project_path('.')
    findings = read_json(findings_path)
    verify_hashes(findings['audit_hashes'], root)
    protected = read_json(audit/'input_hashes.json')
    verify_hashes(protected, root)
    local = read_json(audit/'local_annotations.json')
    external = read_json(audit/'external_annotations.json')
    summary = read_json(audit/'external_summary.json')
    archive = project_path(findings['external_archive'])
    if digest_file(archive) != findings['external_archive_sha256'] or summary['sha256'] != findings['external_archive_sha256']:
        raise ValueError('External archive changed since review.')
    dataset = Dataset(project_path(findings['local_dataset']))
    if output.exists():
        raise ValueError('Refusing to overwrite an existing release. Choose a new --output directory.')
    # Restrict writes to a separate project export, even with an accidental CLI path.
    if not output.is_relative_to(root/'data/court_landmark_training'):
        raise ValueError('Release output must be under data/court_landmark_training/.')
    local_findings = {r['image_id']: r for r in findings['local']}
    if (len(local_findings) != len(findings['local']) or
            set(local_findings) != {r['image_id'] for r in local}):
        raise ValueError('Local findings must cover all audited images exactly once.')
    accepted, held = [], []
    for row in local:
        finding = local_findings[row['image_id']]
        if finding['label_sha256'] != row['label_sha256']:
            raise ValueError('Stale local visual findings: ' + row['source'])
        if local_ready(row, finding):
            accepted.append(row)
        else:
            held.append(dict(row, decision=finding['decision'], reason=finding['reason']))
    chosen = approved_external(external, findings['external'])
    # Read original definitions and raw annotations, not just a previously converted cache.
    with zipfile.ZipFile(archive) as bundle:
        raw_annotations, categories = {}, []
        for split in ('train','valid','test'):
            coco = json.loads(bundle.read(f'{split}/_annotations.coco.json'))
            category = next(c for c in coco['categories'] if c.get('keypoints'))
            schema_evidence(category)
            categories.append(category)
            names = {im['id']: im['file_name'] for im in coco['images']}
            for ann in coco['annotations']:
                raw_annotations[f"{split}/{names[ann['image_id']]}"] = ann
        if any(c != categories[0] for c in categories):
            raise ValueError('External schema differs across original splits.')
        output.mkdir(parents=True)
        for name in ('images','labels','sources','splits'):
            (output/name).mkdir()
        write_json(output/'landmark_schema.json', dataset.schema)
        write_json(output/'mapping_evidence.json', schema_evidence(categories[0]))
        write_json(output/'review_findings.json', findings)
        entries, records = [], []
        by_id = {e['image_id']: e for e in dataset.entries}
        for row in accepted:
            entry = deepcopy(by_id[row['image_id']])
            image_path = output/entry['file']
            label_path = output/'labels'/f"{entry['image_id']}.json"
            original_label = dataset.paths(entry)[0]
            shutil.copyfile(dataset.image_path(entry), image_path)
            shutil.copyfile(original_label, label_path)
            doc = read_json(label_path)
            entries.append(entry)
            records.append(record(entry, doc, image_path, label_path,
                findings['court_group_assignments'][entry['court_group']], source_kind='local'))
        for row, review in chosen:
            payload = bundle.read(row['key'])
            im = cv2.imdecode(np.frombuffer(payload,np.uint8),cv2.IMREAD_COLOR)
            pixels = hashlib.sha256(im.tobytes()+str(im.shape).encode()).hexdigest()
            if pixels != row['pixel_sha256']:
                raise ValueError('External decoded pixels changed.')
            identifier = 'ext_' + hashlib.sha256(row['key'].encode()).hexdigest()[:20]
            image_path = output/'images'/f'{identifier}.png'
            label_path = output/'labels'/f'{identifier}.json'
            write_png(image_path, im)
            source = dict(kind='external_coco', archive=findings['external_archive'],
                archive_sha256=findings['external_archive_sha256'], archive_member=row['key'],
                member_sha256=hashlib.sha256(payload).hexdigest(), original_split=row['original_split'],
                source_url=SOURCE_URL, license='CC BY 4.0', attribution='basketball, Roboflow Universe, court-detection v11',
                original_resolution=[row['width'],row['height']], camera_resolution='unknown; upstream stretched to 640x640',
                recording_group=row['recording_group'], upstream_group=row['origin'], origin=row['origin'],
                target_basket=review['target_basket'], frame_index=None,
                frame_index_note='Filename frame token retained in origin; actual camera frame/time not verified.')
            entry = dict(image_id=identifier, file=image_path.relative_to(output).as_posix(),
                sha256=digest_file(image_path), pixel_sha256=pixels, width=row['width'],height=row['height'],
                source=source, court_group=EXTERNAL_GROUP,
                court_standard='FIBA declared by original dataset; dimensions not independently verified')
            doc = external_document(entry,dataset.schema,row,review['target_basket'],review)
            write_json(label_path,doc)
            write_json(output/'sources'/f'{identifier}.json',dict(raw_coco=raw_annotations[row['key']],
                keypoint_ids=categories[0]['keypoints'], all_ids=row['all_ids'], source=source))
            entries.append(entry)
            records.append(record(entry,doc,image_path,label_path,'train',source_kind='external'))
    checks = check_split_leakage(records)
    ready_keys = {r['key'] for r,_ in chosen}
    ready_origins = {r['origin'] for r,_ in chosen}
    reviewed = {r['key']: r for r in findings['external']}
    held_origins = {r['origin'] for r in external if r['key'] in reviewed and reviewed[r['key']]['decision'] != 'pixel_ready'}
    queue = []
    for row in external:
        if row['key'] in ready_keys:
            status = 'released'
        elif row['origin'] in held_origins:
            status = 'visual_review_hold_including_siblings'
        elif not eligible_baskets(row):
            status = 'partial_ambiguous_or_geometry_policy_hold'
        elif row['origin'] in ready_origins:
            status = 'photometric_sibling_omitted'
        else:
            status = 'eligible_but_not_visually_reviewed'
        queue.append(dict(key=row['key'], origin=row['origin'], recording_group=row['recording_group'],
            status=status, original_split=row['original_split'], split='train' if status=='released' else 'quarantine'))
    write_csv(output/'external_dispositions.csv',queue)
    write_json(output/'external_dispositions.json',queue)
    write_json(output/'local_dispositions.json',dict(accepted=accepted,held=held))
    for split in ('train','validation','test'):
        subset = [r for r in records if r['split']==split]
        write_json(output/'splits'/f'{split}.json',dict(split=split,records=subset))
        write_csv(output/'splits'/f'{split}.csv',subset)
    write_json(output/'training_index.json',dict(schema=dataset.schema,records=records,
        target_policy='Whole image with one target basket; coordinate and visibility masks are mandatory. '
        'No metric homography supervision. Use only these records; do not glob source datasets.'))
    write_json(output/'manifest.json',dict(schema_version=1,schema_id=dataset.schema['schema_id'],images=entries))
    counts = dict(total=len(records),local_accepted=len(accepted),local_coordinate_images=sum(r['visible_points']>0 for r in accepted),
        local_visibility_only=sum(r['visible_points']==0 for r in accepted),local_held=len(held),
        local_needs_review=sum(r['decision']=='manual_review' for r in held),
        local_excluded=sum(r['decision']=='exclude_no_supervision' for r in held),
        external_accepted=len(chosen),external_unique_origins=len(ready_origins),
        external_reviewed=len(findings['external']),external_dispositions=dict(Counter(r['status'] for r in queue)),
        external_recording_groups=len({r['recording_group'] for r,_ in chosen}),
        external_baskets=dict(Counter(v['target_basket'] for _,v in chosen)),
        splits={s:dict(images=sum(r['split']==s for r in records),
            coordinate_images=sum(r['split']==s and any(r['targets']['coordinate_mask']) for r in records),
            visible_points=sum(sum(r['targets']['coordinate_mask']) for r in records if r['split']==s),
            local=sum(r['split']==s and r['source_kind']=='local' for r in records),
            external=sum(r['split']==s and r['source_kind']=='external' for r in records))
            for s in ('train','validation','test')}, metric_homography_ready=0)
    write_json(output/'summary.json',counts)
    write_json(output/'free_throw_collinearity.json',
        [free_throw_collinearity(row, review['target_basket']) for row,review in chosen])
    verification = verify_release(output)
    verification.update(protected_inputs=verify_hashes(protected,root),split_checks=checks)
    write_json(output/'verification.json',verification)
    write_report(output,audit,counts,findings,local,summary,verification)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',required=True)
    parser.add_argument('--findings',required=True)
    parser.add_argument('--output',required=True)
    args = parser.parse_args()
    counts = prepare(project_path(args.audit),project_path(args.findings),project_path(args.output))
    print(json.dumps(counts,indent=2))


if __name__ == '__main__':
    main()
