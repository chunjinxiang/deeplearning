"""Build an eight-image reference worklist; never copy images or verify suggestions."""
from pathlib import Path
import sys
import zipfile
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from courtvision.court_registration_v2.core import ROOT,DATA,read_json,write_json,read_image,digest,template,save_png
from courtvision.court_registration_v2.examples import legacy_pixel_example
from courtvision.court_registration_v2.suggestions import edge_segments

def create_json(destination,obj):
    if destination.exists():
        if read_json(destination)!=obj:raise ValueError('Existing v2 file differs; review it instead of overwriting: '+str(destination))
    else:write_json(destination,obj)

def main():
    for name in ('annotations','drafts','history','previews','suggestions','manifests','templates'):
        (DATA/name).mkdir(parents=True,exist_ok=True)
    release=ROOT/'data/court_landmark_training/expanded75_20261108'
    index=read_json(release/'training_index.json')['records']
    ids=['img_7e6dd54e9e1526bb877c','img_a3c4b2c58e9237d564c3','img_68cab7a8c73a2b6b9e0b',
         'img_75ba524dbca2596bda12','img_28e27d95fad250a8b02b','img_0d63fe04619496b32107',
         'img_186c6bb36920d6cfd1f2','ext_1f4220881a9c6a5b1745']
    entries=[]
    for image_id in ids:
        r=next(r for r in index if r['image_id']==image_id);doc=read_json(r['label_path']);src=doc['image']['source']
        if digest(r['image_path'])!=r['image_sha256'] or digest(r['label_path'])!=r['label_sha256']:raise ValueError('Validated source changed.')
        entry=dict(image_id=image_id,path=r['image_path'],sha256=r['image_sha256'],width=r['width'],height=r['height'],
            court_id=r['court_group'],recording_id=src.get('video') or src.get('recording_group') or src.get('upstream_group'),
            frame_index=src.get('frame_index'),timestamp_seconds=src.get('timestamp_seconds'),
            source=src,source_label=r['label_path'],source_label_sha256=r['label_sha256'],
            prior_split=r['split'],previously_inspected=True,
            court_identity_certainty='same local physical court, grouped conservatively' if r['court_group']=='local_court_recordings_unverified' else 'visual court family; exact venue requires human confirmation',
            role='annotation_worklist_only; not a frozen training split')
        entries.append(entry)
        proposals=[]
        for p in doc['landmarks']:
            proposals.append(dict(kind='point',pixels=[p['xy']] if p['xy'] is not None else [],
                state=p['state'] if p['state'] in ('visible','uncertain') else 'not_visible',
                origin='legacy_reviewed_pixel_label',description=f"Legacy {p['id']}; v2 end/side identity UNCONFIRMED",
                confirmed=False,source_label=r['label_path'],source_label_sha256=r['label_sha256']))
        create_json(DATA/'suggestions'/f'{image_id}.json',dict(image_sha256=r['image_sha256'],
            review_status='unverified_suggestions',suggestions=proposals))
    manifest=dict(schema_version=2,policy='References only. No image copies or v2 ground truth manufactured.',images=entries)
    create_json(DATA/'manifests/phase1_worklist.json',manifest)
    groups={}
    for e in entries:
        g=e['court_id']
        role=('train_candidate' if g in ('local_court_recordings_unverified','green_residential_courts') else
              'validation_candidate' if g=='blue_yellow_court' else 'diagnostic_or_quarantine')
        groups.setdefault(g,dict(proposed_role=role,image_ids=[],identity_status=e['court_identity_certainty']))['image_ids'].append(e['image_id'])
    create_json(DATA/'manifests/split_proposal.json',dict(status='NOT FROZEN; no training-eligible v2 labels yet',groups=groups,
        train_image_ids=[e['image_id'] for e in entries if groups[e['court_id']]['proposed_role']=='train_candidate'],
        validation_image_ids=[e['image_id'] for e in entries if groups[e['court_id']]['proposed_role']=='validation_candidate'],
        test_image_ids=[],test_status='PENDING: a genuinely unseen, verified independent physical court is required. All worklist images were previously inspected.',
        policy=['All recordings, angles, crops and augmentations from one physical court stay together.',
            'Resolve court aliases and unknown external venues before freezing any split.',
            'Reserve the complete new court before annotation/model development; never tune on it.',
            'Same-court repeat views are diagnostic, not cross-court testing.']))
    for standard in ('FIBA_2024','NBA_2025_26','unknown'):create_json(DATA/'templates'/f'{standard}.json',template(standard))
    videos=[]
    for p in sorted((ROOT/'data/videos').iterdir()):
        if p.suffix.lower() in ('.mp4','.mov','.avi','.mpg','.mpeg','.mkv'):
            videos.append(dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,archive_member=None))
        if p.name=='season2.zip':
            with zipfile.ZipFile(p) as z:
                for i in z.infolist():
                    if i.filename.lower().endswith(('.mov','.mp4')):videos.append(dict(path=p.relative_to(ROOT).as_posix(),archive_member=i.filename,bytes=i.file_size))
    out=ROOT/'outputs/court_registration_v2/phase1';out.mkdir(parents=True,exist_ok=True)
    write_json(out/'repository_inventory.json',dict(video_entries=videos,worklist_images=len(entries),
        original_local_annotations=len(read_json(ROOT/'data/court_landmarks/manifest.json')['images']),
        new_recording_batch_annotations=len(read_json(ROOT/'data/court_landmarks/batches/new_recordings_20261108/manifest.json')['images']),
        historical_release_images=len(index),images_copied=0,zip_videos_extracted=0,
        segmentation_sources=['data/court_segmentation_external','data/court_segmentation_processed',
            'data/court_mapping/court_segmentation_IMG3110_323s','data/court_mapping/court_segmentation_pilot'],
        trusted_models_policy='Existing model evaluations are historical evidence only; no model loaded/downloaded in Phase 1.'))
    first=entries[0]
    image,preview,result=legacy_pixel_example(first['source_label'],first['path'])
    save_png(out/'local_reviewed_nonmetric.png',preview);write_json(out/'local_reviewed_nonmetric.json',result)
    edges=edge_segments(image);write_json(out/'edge_suggestions.json',dict(image_sha256=first['sha256'],suggestions=edges,review_status='unverified'))
    print(f'Prepared {len(entries)} referenced images; {len(videos)} video entries (5 in ZIP), no copies/extraction. {len(edges)} unverified edge proposals.')
    print('Real reviewed example is non-metric:',result['mean_inlier_error_px'],'px fit residual; four-point residual is NOT validation accuracy.')

if __name__=='__main__':main()
