"""Create a NEW GUI batch of same-recording proposals from a reviewed seed.

Old target drafts/annotations are never overwritten. After reviewing these
variants, the learning exporter matches their source image hashes and rejects
conflicting reviewed aliases.
"""
from pathlib import Path
from copy import deepcopy
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from courtvision.court_registration_v2.core import ROOT,DATA,read_json,write_json,read_image,digest,validate
from courtvision.court_registration_v2.registration_assistance import propose
from courtvision.court_registration_v2.workflow_policy import require_active, exclusion_reason


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True)
    p.add_argument('--manifest',default='data/court_registration_v2/batches/phase3b_five_videos_20261109/manifest.json')
    p.add_argument('--batch-name',required=True);args=p.parse_args()
    if not args.batch_name.replace('_','').isalnum():p.error('Use letters/digits/underscores for batch name.')
    source=read_json(args.source)
    try:require_active(source, 'Source propagation')
    except ValueError as exc:p.error(str(exc))
    validate(source,check_image=True)
    if source['image']['recording_id']=='test3.mp4':p.error('Held-out test3 is excluded.')
    if source['review_status'] not in ('reviewed','verified') or not source['orientation']['confirmed']:p.error('Review the source and its orientation first.')
    if source['image']['recording_id']=='test2.mp4':p.error('test2 has an explicit recorded AI-development restriction; this automation does not bypass that restriction.')
    targets=[e for e in read_json(args.manifest)['images'] if not exclusion_reason(e)
             and e['recording_id']==source['image']['recording_id'] and e['sha256']!=source['image']['sha256']]
    if not targets:p.error('No other same-recording target images.')
    folder=DATA/'batches'/args.batch_name
    if folder.exists():raise FileExistsError('Never overwrite a previous proposal batch')
    token=digest(args.source);entries=[];diagnostics=[];pending=[]
    for original in targets:
        e=deepcopy(original);e['derived_from_image_id']=e['image_id'];e['image_id']+=f'_seed_{token[:10]}'
        for base in ('annotations','drafts'):
            if (DATA/base/(e['image_id']+'.json')).exists():raise FileExistsError('Proposal already exists')
        doc,details=propose(source,e,read_image(source['image']['path']),read_image(e['path']))
        doc['propagation']=dict(source_annotation=args.source,source_annotation_sha256=token,review_required=True)
        pending.append((e,doc));diagnostics.append(dict(image_id=e['image_id'],**details));entries.append(e)
    if digest(args.source)!=token:raise ValueError('Source changed during propagation')
    for e,doc in pending:write_json(DATA/'drafts'/(e['image_id']+'.json'),dict(base_sha256=None,document=doc))
    write_json(folder/'manifest.json',dict(schema_version=2,images=entries))
    write_json(folder/'registration_diagnostics.json',diagnostics)
    print('Review new proposals with:')
    print(f'.venv\\Scripts\\python.exe tools/annotate_court_geometry.py --manifest {folder.relative_to(ROOT).as_posix()}/manifest.json')


if __name__=='__main__':main()
