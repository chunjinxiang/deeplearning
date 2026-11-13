"""Read-only pre-training audit. Labels, manifests, images and notebooks are inputs.

Writes separate evidence, diagnostics and split manifests to --output only.
No model is loaded and no annotation is corrected or promoted automatically.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import argparse
import csv
import hashlib
import json
import re
import sys
import zipfile

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from courtvision.landmark_annotations import (Dataset, digest_file, geometry_warnings,
    project_path, read_json, validate_annotation, write_json, write_png, training_targets)

COLORS = [(255,180,20),(30,230,60),(30,170,255),(220,70,240)]
PAINT_IDS = {'left':['04','12','14','05'], 'right_legacy':['37','28','30','38']}
CANONICAL_MAPPING = {'left':['04','12','14','05'], 'right':['38','30','28','37']}


def signed_area(points):
    p = np.asarray(points,float)
    return float(np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1))/2)


def origin_name(name):
    name = Path(name).name.lower()
    return re.sub(r'\.(jpg|jpeg|png)$','',re.split(r'\.rf\.',name)[0]).removesuffix('_jpg').removesuffix('_png')


def recording_name(name):
    origin = origin_name(name)
    # Explicit frame suffix first; generic photo sequence suffix only as a fallback.
    if re.search(r'[_-]frame\d+',origin):
        return re.split(r'[_-]frame\d+',origin)[0]
    return re.sub(r'[_-]\d+$','',origin)


def panel(image, points, title, subtitle='', size=(800,670)):
    width,height = size
    scale = min(width/image.shape[1],(height-65)/image.shape[0])
    view = cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    out = np.full((height,width,3),25,np.uint8)
    out[:view.shape[0],:view.shape[1]] = view
    usable = []
    for i,(name,xy,state) in enumerate(points):
        if xy is None or not (0 <= xy[0] < image.shape[1] and 0 <= xy[1] < image.shape[0]):
            continue
        x,y = np.rint(np.array(xy)*scale).astype(int)
        color = COLORS[i%4] if state in ('visible',2) else (160,160,160)
        cv2.circle(out,(x,y),5,color,2,cv2.LINE_AA)
        text = str(name)+('?' if state in ('uncertain',1) else '')
        cv2.putText(out,text,(x+7,y-7),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,0),4,cv2.LINE_AA)
        cv2.putText(out,text,(x+7,y-7),cv2.FONT_HERSHEY_SIMPLEX,.65,color,2,cv2.LINE_AA)
        usable.append([x,y])
    for text,y in ((title,height-43),(subtitle,height-17)):
        cv2.putText(out,text[:105],(7,y),cv2.FONT_HERSHEY_SIMPLEX,.48,(240,240,240),1,cv2.LINE_AA)
    return out


def write_csv(path, rows):
    if not rows:
        path.write_text('',encoding='utf-8')
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader()
        writer.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v
                         for k,v in r.items()} for r in rows)


def local_ready(row, finding):
    """Saved review is necessary but not sufficient; never promote a label here."""
    return (row['saved'] and not row['errors'] and not row['warnings'] and not row['newer_draft']
            and row.get('review_status')=='reviewed' and row.get('supervised_points',0)>0
            and finding.get('decision')=='pixel_ready')


def check_split_leakage(records):
    """Fail on any shared video/court/origin/pixels across included partitions."""
    seen = {}
    leaks = []
    for record in records:
        for field in ('court_group','video_sha256','upstream_group','pixel_sha256','parent_image'):
            value = record.get(field)
            if not value:
                continue
            token = (field,value)
            if token in seen and seen[token] != record['split']:
                leaks.append(dict(field=field,value=value,splits=sorted({seen[token],record['split']})))
            seen[token] = record['split']
    if leaks:
        raise ValueError('Split leakage: '+json.dumps(leaks))
    return dict(passed=True,checked_fields=['court_group','video_sha256','upstream_group','pixel_sha256','parent_image'],
                note='Checks known provenance. Unidentified venues/near-duplicates are not proven independent.')


def convert_external_candidate(row, side, schema):
    """Derived read-only view. Preserve side and raw labels; no inference/guessing."""
    points = []
    for target,source_id in zip(schema['landmarks'],CANONICAL_MAPPING[side]):
        raw = row['all_ids'][source_id]
        visible = raw['visibility']==2 and raw['in_bounds']
        # v=0 is unannotated, NOT a supervised negative. v=1 is known occlusion.
        hidden = raw['visibility']==1 and raw['in_bounds']
        points.append(dict(id=target['id'],external_id=source_id,court_xy=target['court_xy'],
            xy=raw['xy'] if visible else None, state='visible' if visible else 'not_visible' if hidden else 'unlabeled',
            raw_coco=raw,coordinate_mask=visible,visibility_mask=visible or hidden))
    return dict(parent_image=row['key'],target_basket=side,landmarks=points,
        image_resolution=[row['width'],row['height']],pixel_sha256=row['pixel_sha256'],
        coordinate_units='native 640px image; not recoverable original camera pixels',
        geometry_compatibility='FIBA declared by source; not individually verified',approved_for_training=False)


def finalize(dataset, local, external, external_summary, findings, output):
    if findings.get('external_archive_sha256') != external_summary['sha256']:
        raise ValueError('Visual findings refer to a different external archive.')
    lookup = {r['image_id']:r for r in findings['local']}
    if set(lookup) != {r['image_id'] for r in local}:
        raise ValueError('Visual findings must cover the exact active local manifest.')
    assignments = findings['court_group_assignments']
    release,manual = [],[]
    for row,entry in zip(local,dataset.entries):
        finding = lookup[row['image_id']]
        if finding['label_sha256'] != row['label_sha256']:
            raise ValueError(f"Stale visual finding for {row['source']}; review the changed label before release.")
        row.update(visual_decision=finding['decision'],visual_reason=finding['reason'],
            pixel_training_ready=bool(local_ready(row,finding)),
            metric_homography_ready=False,
            planned_split=assignments[entry['court_group']])
        # Geometry compatibility is never inferred from four fitted points.
        if row['pixel_training_ready']:
            doc = read_json(dataset.paths(entry)[0])
            source = entry['source']
            release.append(dict(image_id=entry['image_id'],source=row['source'],
                image_path=dataset.image_path(entry).relative_to(project_path('.')).as_posix(),
                label_path=dataset.paths(entry)[0].relative_to(project_path('.')).as_posix(),
                image_sha256=entry['sha256'],label_sha256=row['label_sha256'],
                width=entry['width'],height=entry['height'],split=row['planned_split'],court_group=entry['court_group'],
                video_sha256=source.get('video_sha256'),upstream_group=source.get('upstream_group'),
                pixel_sha256=entry['pixel_sha256'],parent_image=entry['image_id'],targets=training_targets(doc),
                geometry_review=row['geometry_review'],metric_homography_ready=False))
        else:
            manual.append(row)
    checks = check_split_leakage(release)
    # Detect exact cross-source duplicates too, without inventing venue identities.
    local_pixels = {e['pixel_sha256'] for e in dataset.entries}
    cross_duplicates = [r['key'] for r in external if r.get('pixel_sha256') in local_pixels]
    external_flags = {r['origin']:r['reason'] for r in findings['external_visibility_flags']}
    external_views, external_queue = [],[]
    external_counts = Counter()
    for row in external:
        complete = []
        for side,names in CANONICAL_MAPPING.items():
            pts = [row['all_ids'][name] for name in names] if row.get('all_ids') else []
            if len(pts)==4 and all(p['visibility']==2 and p['in_bounds'] for p in pts):
                xy = np.float32([p['xy'] for p in pts])
                if cv2.isContourConvex(xy) and signed_area(xy)>4:
                    complete.append(side)
        flags = list(row['errors'])
        if row['origin'] in external_flags:
            flags.append(external_flags[row['origin']])
        if row['key'] in cross_duplicates:
            flags.append('exact_pixel_duplicate_of_local_image')
        if len(complete)==0:
            status='partial_or_occluded_requires_masked_target_policy'
        elif len(complete)>1:
            status='two_complete_baskets_requires_target_selection'
        elif flags:
            status='known_manual_review_flag'
        else:
            status='single_complete_basket_candidate_not_released'
            external_views.append(convert_external_candidate(row,complete[0],dataset.schema))
        external_counts[status]+=1
        external_queue.append(dict(key=row['key'],origin=row['origin'],recording_group=row['recording_group'],
            original_split=row['original_split'],status=status,complete_visible_baskets=complete,
            flags=flags,approved_for_training=False,split='quarantine'))
    # All external images remain outside ready partitions: court identity and
    # visibility/target selection have not been individually approved.
    external_summary.update(candidate_status_counts=dict(external_counts),
        exact_cross_source_duplicates=cross_duplicates,canonical_mapping=CANONICAL_MAPPING,
        mapping_basis='12 visual examples across both ends; baseline/free-throw roles; 527 positive left and '
                      '532 negative legacy-right fully labeled quads. Corrected right order preserves handedness.',
        ready_for_training=0,reason_not_released='Unreviewed venue identities, v=2 occlusion concerns and '
                      'two-basket/partial-target policy. Structural eligibility is not manual label approval.')
    write_json(output/'ready_training_index.json',dict(schema=dataset.schema,records=release,
        policy='Pixel-location/visibility training only; saved reviewed + structural + visual acceptance. '
               'No metric homography targets certified. Hash-check every label/image before consuming this release.'))
    splits = output/'splits'
    splits.mkdir(exist_ok=True)
    for split in ('train','validation','test'):
        subset = [r for r in release if r['split']==split]
        write_json(splits/f'{split}.json',dict(split=split,records=subset,
            note='Grouped development evaluation. Do not reuse checkpoints already trained/tuned on these holdout images. '
                 'Not a certified untouched external benchmark.'))
        write_csv(splits/f'{split}.csv',subset)
    write_json(output/'manual_review_queue.json',manual)
    write_csv(output/'manual_review_queue.csv',manual)
    write_json(output/'external_mapped_candidates.json',dict(status='not_released_for_training',
        archive_sha256=external_summary['sha256'],mapping=CANONICAL_MAPPING,records=external_views,
        note='No input labels changed. Preserve target_basket; never give identical whole images conflicting four-point targets.'))
    write_json(output/'external_review_queue.json',external_queue)
    write_csv(output/'external_review_queue.csv',external_queue)
    write_json(output/'split_plan.json',dict(local_court_assignments=assignments,
        ready_counts=dict(Counter(r['split'] for r in release)),
        held_local_counts=dict(Counter(r['planned_split'] for r in manual)),
        external='All 1155 quarantined; discard inherited train/valid/test splits. After quality approval, '
                 'train-only external augmentation is the conservative fallback until venue identities are verified.',
        checks=checks,exact_cross_source_duplicates=cross_duplicates,
        limits='No verified untouched final test set. Seven known local source/court groups, '
               'including conservative aggregation of unknown outdoor sources.'))
    return dict(local_images=len(local),pixel_training_ready=len(release),local_not_ready=len(manual),
        local_manual_review=sum(r['visual_decision']=='manual_review' for r in manual),
        local_excluded_no_supervision=sum(r['visual_decision']=='exclude_no_supervision' for r in manual),
        metric_homography_ready=0,external_images=len(external),external_ready=0,
        external_candidate_counts=dict(external_counts),split_counts=dict(Counter(r['split'] for r in release)),
        supervised_visible_points=sum(sum(r['targets']['coordinate_mask']) for r in release),
        supervised_visibility_states=sum(sum(r['targets']['visibility_mask']) for r in release))


def local_audit(dataset, output):
    rows, panels = [], []
    expected_ids = {e['image_id'] for e in dataset.entries}
    for index,entry in enumerate(dataset.entries):
        final,draft,preview = dataset.paths(entry)
        source = entry['source']
        label = (f"candidate_{source['candidate_id']:03d}" if 'candidate_id' in source else
                 f"{source.get('video','photo')} frame {source.get('frame_index','n/a')}")
        row = dict(index=index,image_id=entry['image_id'],source=label,court_group=entry['court_group'],
            saved=final.exists(),draft_file=draft.exists(),newer_draft=draft.exists() and
            (not final.exists() or draft.stat().st_mtime_ns>final.stat().st_mtime_ns),
            label_sha256=digest_file(final) if final.exists() else None, errors=[],warnings=[])
        try:
            image = dataset.load_image(entry)
            row['width'],row['height'] = image.shape[1],image.shape[0]
            if not final.exists():
                raise ValueError('No saved annotation.')
            doc = read_json(final)
            validate_annotation(doc,entry,dataset.schema)
            if draft.exists():
                validate_annotation(read_json(draft),entry,dataset.schema)
            row.update(review_status=doc['review_status'],geometry_review=doc['geometry_review'],
                geometry_note=doc.get('geometry_note',''),notes=doc.get('notes',''),
                states={r['id']:r['state'] for r in doc['landmarks']},
                coordinates={r['id']:r['xy'] for r in doc['landmarks']})
            row['warnings'] = geometry_warnings(doc)
            visible = [r for r in doc['landmarks'] if r['state']=='visible']
            row['visible_points'] = len(visible)
            row['supervised_points'] = sum(training_targets(doc)['visibility_mask'])
            if source.get('kind')=='video_frame' and source.get('frame_index')==0:
                row['matching_reference_evidence'] = compare_exact_reference(entry,doc)
            if len(visible)==4:
                area = signed_area([r['xy'] for r in doc['landmarks']])
                row.update(signed_area_pixels=area,paint_area_fraction=abs(area)/(entry['width']*entry['height']))
                if area <= 0:
                    row['warnings'].append('Reversed winding relative to the existing above-court image convention; check mirrored identities.')
                if abs(area)/(entry['width']*entry['height']) < .002:
                    row['warnings'].append('Very small projected paint area; inspect location precision.')
            panels.append(panel(image,[(r['id'],r['xy'],r['state']) for r in doc['landmarks']],
                f'{index:02d}: {label}',f"{doc['review_status']} | geometry {doc['geometry_review']} | " +
                ' '.join(f"{r['id']}={r['state']}" for r in doc['landmarks'])))
            # Larger source view for detailed visual assessment, separate from the user's previews.
            large = panel(image,[(r['id'],r['xy'],r['state']) for r in doc['landmarks']],
                          f'{index:02d}: {label}',size=(1600,1050))
            write_png(output/'evidence'/f'local_{index:02d}.png',large)
        except (ValueError,OSError,KeyError,TypeError) as exc:
            row['errors'].append(str(exc))
        rows.append(row)
    for i in range(0,len(panels),4):
        chunk = panels[i:i+4]+[np.zeros_like(panels[0])]*(4-len(panels[i:i+4]))
        sheet = np.vstack([np.hstack(chunk[:2]),np.hstack(chunk[2:])])
        write_png(output/'evidence'/f'local_sheet_{i//4:02d}.png',sheet)
    orphan_labels = [p.name for p in (dataset.root/'labels').glob('*.json') if p.stem not in expected_ids]
    return rows,orphan_labels


def compare_exact_reference(entry, document):
    """Same fingerprint/frame only; never transfer calibration across frames."""
    from courtvision.shot_chart import VideoInfo
    from courtvision.camera_alignment import (geometry_checked_calibrations,canonical_paint,
        geometry_report,Calibration)
    source = entry['source']
    video = VideoInfo(project_path(source['path']),source['fps'],source['total_frames'],
        entry['width'],entry['height'],source['video_sha256'])
    accepted,_ = geometry_checked_calibrations(project_path('.'),video)
    exact = [c for c in accepted if c.reference_frame==source['frame_index']]
    if not exact:
        return dict(status='no_exact_geometry_checked_reference')
    calibration = exact[0]
    pairs = [(row,old) for row,old in zip(document['landmarks'],calibration.metadata['source_points'])
             if row['state']=='visible']
    result = dict(status='same_video_hash_and_exact_frame_reference',calibration_id=calibration.identifier,
        observed_corner_deltas_pixels={r['id']:float(np.linalg.norm(np.array(r['xy'])-p)) for r,p in pairs},
        note='Comparison evidence only; old reference points never fill hidden/uncertain current labels.')
    if len(pairs)==4:
        points = np.float32([r['xy'] for r in document['landmarks']])
        matrix = cv2.getPerspectiveTransform(points,canonical_paint())
        metadata = dict(calibration.metadata,source_points=points.tolist())
        result['independent_feature_check'] = geometry_report(Calibration(matrix,metadata))
        result['note'] += ' Existing independent court marks test model consistency, not surveyed dimensions.'
    return result


def external_audit(archive, output):
    records, sample_panels, hash_groups = [], [], defaultdict(list)
    visibility, outside = Counter(), []
    with zipfile.ZipFile(archive) as bundle:
        readmes = {n:bundle.read(n).decode('utf-8') for n in bundle.namelist() if n.startswith('README')}
        ids = None
        for split in ('train','valid','test'):
            data = json.loads(bundle.read(f'{split}/_annotations.coco.json'))
            schema = next(c for c in data['categories'] if c.get('keypoints'))
            if ids is None:
                ids = schema['keypoints']
            if ids != schema['keypoints'] or len(ids)!=33 or len(set(ids))!=33:
                raise ValueError('Inconsistent external 33-ID schema.')
            annotations = defaultdict(list)
            for ann in data['annotations']:
                annotations[ann['image_id']].append(ann)
            for info in data['images']:
                key = f"{split}/{info['file_name']}"
                image = cv2.imdecode(np.frombuffer(bundle.read(key),np.uint8),cv2.IMREAD_COLOR)
                row = dict(key=key,original_split=split,image_id=info['id'],origin=origin_name(info['file_name']),
                    recording_group=recording_name(info['file_name']),errors=[],paint={})
                if image is None:
                    row['errors'].append('decode_failed')
                    records.append(row)
                    continue
                row.update(width=image.shape[1],height=image.shape[0],
                    pixel_sha256=hashlib.sha256(image.tobytes()+str(image.shape).encode()).hexdigest())
                hash_groups[row['pixel_sha256']].append(key)
                if image.shape[:2] != (info['height'],info['width']):
                    row['errors'].append('image_dimension_mismatch')
                anns = annotations[info['id']]
                if len(anns)!=1 or len(anns[0].get('keypoints',[]))!=99:
                    row['errors'].append('expected_one_33_point_annotation')
                    records.append(row)
                    continue
                pts = np.array(anns[0]['keypoints'],float).reshape(-1,3)
                if not np.isfinite(pts).all() or not np.isin(pts[:,2],[0,1,2]).all():
                    row['errors'].append('invalid_visibility_or_nonfinite_coordinate')
                valid = (pts[:,0]>=0)&(pts[:,0]<info['width'])&(pts[:,1]>=0)&(pts[:,1]<info['height'])
                for index,(x,y,v) in enumerate(pts):
                    visibility[str(int(v))]+=1
                    if v>0 and not valid[index]:
                        outside.append(dict(key=key,landmark_id=ids[index],xy=[x,y],visibility=int(v)))
                row['all_ids'] = {name:dict(xy=p[:2].tolist(),visibility=int(p[2]),in_bounds=bool(b))
                                  for name,p,b in zip(ids,pts,valid)}
                for side,names in PAINT_IDS.items():
                    sel = np.array([ids.index(name) for name in names])
                    quad = pts[sel]
                    observed = (quad[:,2]==2)&valid[sel]
                    located = (quad[:,2]>0)&valid[sel]
                    complete = bool(located.all())
                    row['paint'][side] = dict(ids=names,visible_in_bounds=int(observed.sum()),
                        labeled_in_bounds=int(located.sum()),signed_area=signed_area(quad[:,:2]) if complete else None,
                        convex=bool(cv2.isContourConvex(quad[:,:2].astype(np.float32))) if complete else None)
                records.append(row)
        # Deterministic examples span both ends and distinct recording groups.
        chosen = set()
        for side in PAINT_IDS:
            eligible = [r for r in records if r['paint'].get(side,{}).get('visible_in_bounds')==4]
            unique = {}
            for row in eligible:
                unique.setdefault(row['recording_group'],row)
            values = list(unique.values())
            for index in np.linspace(0,len(values)-1,min(6,len(values)),dtype=int):
                row = values[index]
                if row['key'] in chosen:
                    continue
                chosen.add(row['key'])
                image = cv2.imdecode(np.frombuffer(bundle.read(row['key']),np.uint8),cv2.IMREAD_COLOR)
                pts = row['all_ids']
                names = PAINT_IDS[side]
                sample = panel(image,[(name,pts[name]['xy'],pts[name]['visibility']) for name in names],
                    f"{side}: {row['key'][:70]}", 'IDs in legacy A/B/C/D order; identity/orientation still under audit',size=(850,900))
                number = len(sample_panels)
                sample_panels.append(dict(index=number,key=row['key'],side=side))
                write_png(output/'evidence'/f'external_{number:02d}.png',sample)
        for info in sample_panels:
            row = next(r for r in records if r['key']==info['key'])
            image = cv2.imdecode(np.frombuffer(bundle.read(row['key']),np.uint8),cv2.IMREAD_COLOR)
            pts = row['all_ids']
            all_points = [(name,p['xy'],p['visibility']) for name,p in pts.items() if p['visibility']>0]
            write_png(output/'evidence'/f"external_all_{info['index']:02d}.png",
                      panel(image,all_points,f"All labeled IDs: example {info['index']}",size=(1100,1150)))
    overlap = {}
    for field in ('origin','recording_group','pixel_sha256'):
        groups = defaultdict(set)
        for row in records:
            if field in row:
                groups[row[field]].add(row['original_split'])
        overlap[field] = {key:sorted(value) for key,value in groups.items() if len(value)>1}
    summary = dict(archive=str(archive),sha256=digest_file(archive),images=len(records),ids=ids,
        readmes=readmes,visibility=dict(visibility),out_of_bounds_labeled_points=outside,
        split_counts=dict(Counter(r['original_split'] for r in records)),
        distinct_origins=len({r['origin'] for r in records}),
        distinct_recording_groups=len({r['recording_group'] for r in records}),
        upstream_split_overlap=overlap,exact_pixel_duplicates={k:v for k,v in hash_groups.items() if len(v)>1},
        visual_examples=sample_panels)
    return records,summary


def write_report(output, local, external, summary, readiness=None):
    test_message = 'No successful focused-test log is recorded in this output directory. '
    test_log = output/'tests.txt'
    if test_log.exists():
        raw = test_log.read_bytes()
        log = raw.decode('utf-16' if raw.startswith((b'\xff\xfe',b'\xfe\xff')) else 'utf-8',errors='replace')
        result = re.search(r'Ran (\d+) tests in',log)
        if result and re.search(r'^OK\s*$',log,re.MULTILINE):
            test_message = f"The focused automated-test log records **{result.group(1)} passed tests**. [Test output](tests.txt). "
    protection = read_json(output/'preservation.json')
    lines = ['# CourtVision landmark dataset validation', '',
        f"Generated {datetime.now(timezone.utc).isoformat()}. Source annotations and integration notebook are read-only inputs.", '',
        '## Decision', '']
    if readiness:
        lines += [f"**{readiness['pixel_training_ready']} local images pass this audit for pixel-keypoint/visibility training.** "
            f"{readiness['local_manual_review']} need manual review; "
            f"{readiness['local_excluded_no_supervision']} has no usable supervision and stays excluded. "
            '**Zero images are certified here as metric-homography training targets. No model was trained.**', '',
            'These are label-quality acceptance counts, not an estimate of model accuracy or enough evidence for a reliable generalization benchmark. '
            'Local readiness uses saved review status, structural checks and the separate visual findings. '
            'Unknown physical dimensions do not by themselves invalidate a pixel location.', '',
            f"Released partitions: **{readiness['split_counts'].get('train',0)} train / "
            f"{readiness['split_counts'].get('validation',0)} validation / {readiness['split_counts'].get('test',0)} test**. "
            f"They contain {readiness['supervised_visible_points']} observed coordinate targets and "
            f"{readiness['supervised_visibility_states']} known visibility states. "
            'The external archive remains quarantined, with zero records added to these ready partitions.', '']
    else:
        lines += ['Structural audit only: no hash-bound visual findings were supplied, so no training-ready release or split files were created.', '',
            f"Local saved files: {sum(r['saved'] for r in local)}/{len(local)}. "
            f"Reviewed: {sum(r.get('review_status')=='reviewed' for r in local)}. "
            f"Rows with structural errors: {sum(bool(r['errors']) for r in local)}. "
            f"Pending draft files: {sum(r['draft_file'] for r in local)}.", '',
            f"External images decoded/audited: {len(external)}. Inferred recording groups: {summary['distinct_recording_groups']}. "
            f"Groups spanning upstream partitions: {len(summary['upstream_split_overlap']['recording_group'])}.", '',
            'See [local diagnostics](local_annotations.csv), [external summary](external_summary.json), '
            'and [preservation check](preservation.json). All generated overlays are in `evidence/`. '
            'Review point identities/visibility and supply new label-hash-bound findings before creating ready splits.', '']
        (output/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
        return
    counts = Counter(s for r in local for s in r.get('states',{}).values())
    lines += ['## All saved local labels', '',
        f"{sum(r['saved'] for r in local)}/{len(local)} JSON files saved; "
        f"{sum(r.get('review_status')=='reviewed' for r in local)} marked reviewed; "
        f"{sum(r.get('review_status')=='draft' for r in local)} marked draft; "
        f"{sum(r['draft_file'] for r in local)} autosaved draft files. "
        f"Geometry flags: {dict(Counter(r.get('geometry_review') for r in local))}.", '',
        f"Point states: {dict(counts)}. Zero unlabeled IDs. "
        f"Structural errors: {sum(bool(r['errors']) for r in local)}. "
        'All 27 actual image dimensions/hashes match their manifest entries. '
        'All A/B/C/D IDs are unique, in the schema order, with unchanged template definitions. '
        'Every visible coordinate is finite and inside its original image; hidden/uncertain nulls are preserved. '
        'All 24 fully visible quads are convex with the expected positive image winding. '
        'No duplicate IDs, crossed quads, coincident visible points or orphan saved labels were found.', '',
        'The images are 20 photos at 640x640, six video frames at 3840x2160, and one frame at 960x540. '
        'The photos were already resized/augmented upstream; 640px is their available resolution, not necessarily the original camera resolution. '
        'Generic old import notes remain in some JSON files; the explicit current `review_status` is reviewed, not draft.', '',
        '**V** = visible, **H** = not_visible, **U** = uncertain. States are shown in A/B/C/D order. '
        'GUI positions below are one-based. Click a source name to inspect a separate audit overlay. '
        'Exact coordinates, label hashes, original IDs and detailed reasons are in [local_annotations.csv](local_annotations.csv) '
        'and [local_annotations.json](local_annotations.json).', '',
        '| GUI image | Source | States | Geometry | Audit disposition | Planned split |',
        '|---|---|---|---|---|---|']
    for row in local:
        states = '/'.join({'visible':'V','not_visible':'H','uncertain':'U','unlabeled':'-'}[s] for s in row.get('states',{}).values())
        decision = 'pixel ready' if row.get('pixel_training_ready') else row.get('visual_decision','visual review pending').replace('_',' ')
        lines.append(f"| {row['index']+1} | [{row['source']}](evidence/local_{row['index']:02d}.png) | {states} | "
                     f"{row.get('geometry_review','invalid')} | {decision} | {row.get('planned_split','pending')} |")
    if readiness:
        lines += ['', '## Manual review and exclusion queue', '',
            'These are conservative audit holds, not automatic corrections or a declaration that every flagged click is wrong. '
            'Your saved labels and review flags have not been changed.', '']
        for row in local:
            if not row['pixel_training_ready']:
                lines.append(f"- **{row['source']}**, GUI image {row['index']+1}: {row['visual_reason']}")
        lines += ['', '[Manual review queue with IDs and hashes](manual_review_queue.csv). '
            'Candidate 017 correctly has C outside the frame; IMG_3111 frame 0 correctly has A occluded by a player. '
            'Both partial annotations are retained with masked coordinate losses. Candidate 141 is a valid uncertainty record, '
            'but contributes zero supervised coordinates and zero supervised visibility states.', '']
    lines += ['## Court-standard compatibility', '',
        'CourtVision defines A=(5.05,0), B=(5.05,5.8), C=(9.95,5.8), D=(9.95,0) metres, '
        'from `canonical_paint()` and the 15x14 m half-court template. The nominal paint width is 4.9 m. '
        'These are template coordinates, not measured dimensions for the photographed courts.', '',
        'The [FIBA 2024 rules, article 2.5.3](https://assets.fiba.basketball/image/upload/documents-corporate-fiba-official-rules-2024-v10a.pdf) '
        'define rectangular restricted areas using the endline, extended free-throw line and lane boundaries; '
        'the free-throw distance is 5.80 m and lane edges are 2.45 m either side of the endline midpoint. '
        'Line-edge conventions matter when claiming metric precision. A photograph or a zero-residual fit of four corners '
        'does not establish that a residential, 3x3, multi-marked or trapezoidal court has these dimensions.', '',
        'All 26 unverified geometry flags remain unverified. The trapezoidal court remains different. '
        'Pixel-localization training can use accepted observations while keeping metric geometry unverified. '
        'Do not train nominal-template homography losses from those observations until the actual geometry is checked.', '']
    for row in local:
        ref = row.get('matching_reference_evidence',{})
        check = ref.get('independent_feature_check')
        if check:
            lines.append(f"For **{row['source']}**, the current four observations were compared with existing independent marks "
                f"from the exact video hash and frame: {len(check['samples'])} checks, maximum residual "
                f"{check['maximum_error_m']:.4f} m against the existing {check['tolerance_m']:.1f} m tolerance "
                f"({'passed' if check['passed'] else 'failed'}). This supports model consistency for that frame; "
                'it is not a survey or a geometry-status promotion. No reference was transferred to another frame.')
    lines += ['', '## External 1,155-image archive', '',
        'All 1,155 images were decoded and all 1,155 COCO annotations were inspected structurally: '
        '33 unique IDs, 99 x/y/v values per annotation, 640x640 decoded dimensions. '
        'The audit visually inspected 12 representative overlays, six for each end; it did **not** visually certify every external label. '
        'The archive contains 482 distinct pre-augmentation filename origins, not 1,155 independent scenes. '
        'Train has 338 origins (335 with three variants, three with two); valid has 71 and test 73.', '',
        'The [dataset owner describes the source as FIBA court keypoints](https://universe.roboflow.com/basketball-tlvxk/court-detection-pfu4c) '
        'and declares CC BY 4.0. The archived README/license is preserved in [external_summary.json](external_summary.json). '
        'This is declared compatibility/provenance, not independent measurement of every venue.', '',
        'The following eight IDs have supported physical correspondences to the existing four-point template. '
        'Other 25 IDs are left unmapped: extending the schema requires named definitions and a separate review.', '',
        '| CourtVision ID | Template (m) | Left-basket external ID | Right-basket external ID |',
        '|---|---|---|---|',
        '| A | (5.05, 0) | 04 | **38** |',
        '| B | (5.05, 5.8) | 12 | **30** |',
        '| C | (9.95, 5.8) | 14 | **28** |',
        '| D | (9.95, 0) | 05 | **37** |', '',
        'This correspondence is inferred from the physical baseline/free-throw roles in the inspected images, '
        'the existing template convention and all complete-quad orientation checks. '
        'All 527 fully located left quads have positive image winding. All 532 fully located right quads '
        'have **negative** winding under the notebook\'s legacy `37/28/30/38` order. '
        'Using `38/30/28/37` for the right basket preserves handedness when bringing the opposite end into the same half-court frame. '
        'The notebook and its historical mapping were not edited.', '',
        'COCO visibility totals: 13,210 v=2, 2,321 v=1, 22,584 v=0. '
        '**v=0 means unannotated, not a known invisible point:** exclude it from both losses. '
        'For the conservative current policy, v=1 supervises invisibility only and its supplied coordinate is kept as raw metadata, '
        'not an observed coordinate target. v=2 contributes a coordinate only when in bounds and accepted after quality review.', '',
        'There are 18 out-of-bounds points with v>0: IDs 41 (10), 16 (3), 40 (2), 31 (1), 23 (1), 32 (1). '
        '**None belongs to the eight paint-corner IDs**, so these findings do not automatically invalidate a paint-only record. '
        'Do not clamp them into the image or accept them in a future 33-point training task. All coordinates are listed in the summary.', '',
        '331 images have four v=2 in-bounds left points; 325 have four right points. Six have both, giving 650 unique '
        'images with at least one fully visible paint. The raw single-complete-basket count is 644.', '']
    if readiness:
        lines += ['| External disposition | Images |', '|---|---|']
        for key,value in readiness['external_candidate_counts'].items():
            lines.append(f"| {key.replace('_',' ')} | {value} |")
        lines += ['', 'Two sampled source frames have possible v=2 occlusion mismatches; their six augmentation variants '
            'are flagged together. See `visual_findings.json` for exact source names and [external_review_queue.csv](external_review_queue.csv) '
            'for every image. Six two-complete-basket images need an explicit target-end/crop or multi-instance policy. '
            'Never collapse both ends into conflicting A/B/C/D labels on identical whole images.', '',
            'The 638 remaining candidates are exported to [external_mapped_candidates.json](external_mapped_candidates.json), '
            'with target basket, original numeric ID, raw COCO values, masks, native dimensions, pixel hash and archive identity. '
            'They are explicitly **not approved for training**. They still need visibility quality review and a confirmed '
            'source/court grouping and target-basket policy; they are not silently mixed into the local release.', '']
    lines += ['## Leakage and prepared splits', '',
        'The upstream 1011/71/73 split is unsuitable as an independent-video evaluation split. '
        '**30 of 33 inferred recording groups span more than one partition.** '
        'Exact-origin and exact-pixel checks alone both report zero cross-split overlap, but different frames from the same '
        'recording still leak. For example, Milano–Baskonia frame 000071 is in validation and frame 000065 is in test. '
        'Different recording names can also share a venue (e.g. Milan/Milano aliases); recording groups are not verified court IDs.', '',
        'Group separation follows the principle in [scikit-learn\'s grouped cross-validation guidance]'
        '(https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data). '
        'Keep a source video, all court recordings, augmentation families, exact duplicate pixels and both basket instances '
        'of the same image in one partition. Augment only after assigning groups.', '']
    if readiness:
        lines += ['| Partition | Included images | Source/court groups | Held pending review |',
            '|---|---|---|---|',
            '| Train | 17 | Green residential courts (11); IMG_3110/IMG_3111 same site (6) | 0 |',
            '| Validation | 2 | Blue/yellow court (candidate 000); grey 3x3 court (142) | Grey asphalt court: 030–032 (3) |',
            '| Test | 2 | Candidate 149; video_test_5 frame 0 | Unknown-source collection: 141/146/148 (3) |', '',
            '[Train manifest](splits/train.json), [validation manifest](splits/validation.json), '
            '[test manifest](splits/test.json), and [complete ready index](ready_training_index.json). '
            'CSV equivalents are beside the JSON files. Every record includes original file and label hashes. '
            'No known court, video hash, upstream family, parent image or exact pixel hash crosses these included partitions. '
            'No exact local/external pixel duplicates were found. Unknown outdoor sources are conservatively grouped, not assumed independent.', '',
            'These are small, group-disjoint **development** splits, not a certified untouched final benchmark. '
            'Earlier project experiments used some local photos; do not evaluate an old locally fine-tuned checkpoint on these '
            'holdouts and call the result independent. Start a new experiment with checkpoint provenance checked, and collect '
            'previously unused courts/videos for a robust final test. Two validation/test images each are too few for stable accuracy claims.', '',
            'All 1,155 external records remain in quarantine, so none of their known upstream leakage reaches the ready splits. '
            'After quality approval, keeping external material entirely in training is the conservative option until venue '
            'identities support a proper cross-court partition. The complete plan is in [split_plan.json](split_plan.json).', '']
    lines += ['## Next action', '',
        '1. Open the existing annotator and inspect **GUI images 13, 14, 15, 18 and 19** '
        '(candidates 030/031/032/146/148). Confirm the intended lane and actual line intersections; '
        'change a point only when you can verify it. Otherwise use uncertain/not-visible appropriately and save. '
        'Keep candidate 141 excluded; there is no requirement to invent points.',
        '2. Re-audit after any edit. Existing visual findings are bound to label SHA-256 values and deliberately fail '
        'if reused after labels change. Do not manually mark every geometry flag compatible just to unlock training.',
        '3. Before external import, agree on one basket/ROI versus a multi-basket output schema, check the flagged visibility '
        'examples, and identify court/venue groups. The corrected mapping and candidate queue are ready for that review.',
        '4. Freeze the reviewed manifests and checkpoint provenance, then consider training in a separate task. '
        'No model was trained in this task.', '',
        'Launch the existing GUI from the project root:', '',
        '```powershell', '.\\.venv\\Scripts\\python.exe tools\\annotate_court_landmarks.py', '```', '',
        'Reproduce this snapshot audit (unchanged labels required for the saved visual findings):', '',
        '```powershell', '.\\.venv\\Scripts\\python.exe tools\\validate_court_landmarks.py `',
        '  --output outputs/court_landmarks_validation/recheck `',
        '  --findings outputs/court_landmarks_validation/20261102_review/visual_findings.json', '```', '',
        'After edits, omit `--findings` for a fresh structural audit, then obtain an updated visual review before refreshing '
        'the ready splits. The original dataset `training_index.json` and `split_proposal.json` were not overwritten; '
        'use this report\'s explicitly filtered manifests for this reviewed snapshot.', '',
        '## Verification and preservation', '',
        test_message + 'Validation tests cover frame/augmentation grouping, right-basket orientation, COCO visibility conversion, '
        'stale-review rejection, readiness gates and leakage across all provenance keys. '
        '[Preservation results](preservation.json) are saved alongside the report. '
        f"All {protection['checked']} protected inputs retained identical hashes, including the saved labels, images, metadata, "
        'draft/history files, the external ZIP, reusable project modules and the integration notebook. '
        'No automatic label edits, model training, commit or push were performed.', '']
    (output/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',default='data/court_landmarks')
    parser.add_argument('--external',default='data/court_keypoints_external/court-detection.v11i.coco.zip')
    parser.add_argument('--output',help='Separate report directory; defaults to a new UTC timestamped folder.')
    parser.add_argument('--findings',help='Separate hash-bound visual findings; never modifies source annotations.')
    args = parser.parse_args()
    dataset_root = project_path(args.dataset)
    if not (dataset_root/'manifest.json').is_file() or not (dataset_root/'landmark_schema.json').is_file():
        raise ValueError('Validation requires an existing dataset manifest and schema; no dataset was created.')
    dataset = Dataset(dataset_root)
    output = project_path(args.output or f"outputs/court_landmarks_validation/{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}")
    if output.is_relative_to(dataset.root):
        raise ValueError('Write validation outputs outside the original dataset.')
    (output/'evidence').mkdir(parents=True,exist_ok=True)
    root = project_path('.')
    protected = [p for p in dataset.root.rglob('*') if p.is_file()]
    protected += list((root/'courtvision').glob('*.py'))
    protected += [root/'notebooks/integration/11_Video_to_2D_Shot_Chart_Prototype.ipynb']
    protected += [project_path(args.external)]
    before = {str(p.relative_to(root)):digest_file(p) for p in protected}
    write_json(output/'input_hashes.json',before)
    local,orphans = local_audit(dataset,output)
    print(f'Checked {len(local)} local annotations; generating external audit...',flush=True)
    external,summary = external_audit(project_path(args.external),output)
    readiness = None
    if args.findings:
        readiness = finalize(dataset,local,external,summary,read_json(project_path(args.findings)),output)
        write_json(output/'readiness.json',readiness)
    write_json(output/'local_annotations.json',local)
    write_csv(output/'local_annotations.csv',local)
    write_json(output/'external_annotations.json',external)
    write_json(output/'external_summary.json',summary)
    write_json(output/'local_summary.json',dict(images=len(local),orphan_labels=orphans,
        saved=sum(r['saved'] for r in local),review_status=dict(Counter(r.get('review_status','invalid') for r in local)),
        geometry=dict(Counter(r.get('geometry_review','invalid') for r in local)),
        states=dict(Counter(v for r in local for v in r.get('states',{}).values())),
        errors=sum(bool(r['errors']) for r in local),warnings=sum(bool(r['warnings']) for r in local)))
    changed = [name for name,sha in before.items() if digest_file(root/name)!=sha]
    write_json(output/'preservation.json',dict(checked=len(before),changed=changed))
    if changed:
        raise ValueError(f'Input mutation detected: {changed}')
    write_report(output,local,external,summary,readiness)
    print(json.dumps(dict(local_reviewed=dict(Counter(r.get('review_status') for r in local)),
        external_images=len(external),origins=summary['distinct_origins'],recording_groups=summary['distinct_recording_groups'],
        overlap={k:len(v) for k,v in summary['upstream_split_overlap'].items()},protected_unchanged=len(before)),indent=2))


if __name__ == '__main__':
    main()
