"""Verify and materialize the proposed 75 images without editing source files."""
from pathlib import Path
from copy import deepcopy
import argparse
import shutil
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from courtvision.landmark_annotations import (Dataset, digest_file, project_path, read_json,
    write_json, validate_annotation, training_targets, read_image)
from tools.validate_court_landmarks import check_split_leakage


def freeze(proposal, output):
    root = project_path('.')
    if output.exists() or not output.is_relative_to(root/'data/court_landmark_training'):
        raise ValueError('Use a new release directory under data/court_landmark_training/.')
    audit = proposal.parent
    findings = {r['image_id']:r for r in read_json(audit/'visual_findings.json')['local']}
    protected = read_json(audit/'input_hashes.json')
    for path,sha in protected.items():
        if digest_file(root/path)!=sha:
            raise ValueError('Input changed after validation; revalidate first: '+path)
    base = root/'data/court_landmark_training/first_experiment_20261102'
    schema = read_json(proposal/'landmark_schema.json')
    partitions = {s:read_json(proposal/'splits'/f'{s}.json')['records'] for s in ('train','validation','test')}
    assert [len(v) for v in partitions.values()]==[66,5,4]
    assert partitions['train'][:54]==read_json(base/'splits/train.json')['records']
    for split in ('validation','test'):
        assert partitions[split]==read_json(base/'splits'/f'{split}.json')['records']
    records = sum(partitions.values(),[])
    assert len({r['image_id'] for r in records})==75
    assert len({r['pixel_sha256'] for r in records})==75
    check_split_leakage(records)
    for row in records:
        image,label = root/row['image_path'],root/row['label_path']
        assert digest_file(image)==row['image_sha256'] and digest_file(label)==row['label_sha256']
        doc = read_json(label)
        validate_annotation(doc,doc['image'],schema)
        assert doc['review_status']=='reviewed' and training_targets(doc)==row['targets']
        assert read_image(image).shape[:2]==(row['height'],row['width'])
        assert not (label.parent/'.drafts'/label.name).exists()
        if 'batch_number' in row:
            finding = findings[row['image_id']]
            assert finding['decision']=='pixel_ready' and finding['label_sha256']==row['label_sha256']
            assert row['batch_number'] not in (7,14)
            assert row['court_group']=='local_court_recordings_unverified' and row['split']=='train'
    # Creation begins only after every record and group has passed preflight.
    output.mkdir(parents=True)
    (output/'images').mkdir()
    (output/'labels').mkdir()
    (output/'splits').mkdir()
    frozen, entries, provenance = [], [], []
    for row in records:
        doc = read_json(root/row['label_path'])
        entry = doc['image']
        target_image = (output/entry['file']).resolve()
        assert target_image.is_relative_to(output/'images') and not target_image.exists()
        target_label = output/'labels'/f"{row['image_id']}.json"
        shutil.copyfile(root/row['image_path'],target_image)
        shutil.copyfile(root/row['label_path'],target_label)
        copied = deepcopy(row)
        copied['image_path'] = target_image.relative_to(root).as_posix()
        copied['label_path'] = target_label.relative_to(root).as_posix()
        frozen.append(copied)
        entries.append(entry)
        provenance.append(dict(image_id=row['image_id'],source_image=row['image_path'],source_label=row['label_path'],
                               source_image_sha256=row['image_sha256'],source_label_sha256=row['label_sha256']))
    write_json(output/'landmark_schema.json',schema)
    write_json(output/'manifest.json',dict(schema_version=1,schema_id=schema['schema_id'],images=entries))
    write_json(output/'training_index.json',dict(records=frozen))
    for split in partitions:
        write_json(output/'splits'/f'{split}.json',dict(split=split,records=[r for r in frozen if r['split']==split]))
    write_json(output/'source_provenance.json',provenance)
    for entry in Dataset(output).entries:
        doc,token = Dataset(output).load(entry)
        assert token and doc['review_status']=='reviewed'
    fingerprints = {p.relative_to(output).as_posix():digest_file(p) for p in output.rglob('*') if p.is_file()}
    write_json(output/'freeze.json',dict(status='Frozen versioned snapshot; content hashes verified by consumers',
        images=75,splits={'train':66,'validation':5,'test':4},source_proposal=proposal.relative_to(root).as_posix(),
        source_proposal_sha256={f'splits/{s}.json':digest_file(proposal/'splits'/f'{s}.json') for s in partitions},
        court_group_aliases={'new_collection_same_physical_court':'local_court_recordings_unverified'},
        hashes=fingerprints,metric_homography_ready=False))
    assert all(digest_file(root/path)==sha for path,sha in protected.items())
    print(f'Frozen 75 verified images (66/5/4) at {output}; all original labels/splits unchanged.',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--proposal',default='outputs/court_landmarks_validation/new_recordings_20261108/expanded_dataset_proposal')
    parser.add_argument('--output',default='data/court_landmark_training/expanded75_20261108')
    args = parser.parse_args()
    freeze(project_path(args.proposal),project_path(args.output))
