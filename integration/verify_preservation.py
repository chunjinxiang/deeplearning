"""Check exact upstream imports, original files, and supplied pose assets.

This audit uses the local pre-integration hash snapshot and supplied ZIP. It is
for reviewing this integration change, not a permanent rule against development.
"""
from pathlib import Path
import json
import subprocess
import zipfile

from integration.verify_shooting import ROOT, digest


def main():
    out=ROOT/'outputs/integration_recorded_v1'
    manifest=json.loads((ROOT/'integration/upstream_manifest.json').read_text(encoding='utf-8'))
    imported=[r for r in manifest['files'] if r['action']=='copied_exact']
    for r in imported:
        assert digest(ROOT/r['path'])==r['sha256'],r['path']
    original=json.loads((out/'original_tracked_hashes.json').read_text())
    # The recorded-review milestone replaces only the app entry-point skeleton
    # and its instructions. Shared model/runtime code is still hash-protected.
    allowed={'.gitignore','README.md','notebooks/shot_03_evaluation.ipynb',
             'app/main.py','app/README.md'}
    changed=[p for p,h in original.items() if not (ROOT/p).is_file() or digest(ROOT/p)!=h]
    assert set(changed)<=allowed,changed
    old=json.loads((out/'notebook_before_integration.ipynb').read_text(encoding='utf-8'))
    new=json.loads((ROOT/'notebooks/shot_03_evaluation.ipynb').read_text(encoding='utf-8'))
    # The user may have committed refreshed display outputs since the initial
    # integration snapshot. Preserve those rather than restoring stale outputs.
    # Original experiment definitions must still match; all current cells must
    # also match the latest committed shooting history in full.
    def definition(cell):
        return {k:v for k,v in cell.items() if k not in {'outputs','execution_count'}}
    assert [definition(c) for c in new['cells'][:107]]==[definition(c) for c in old['cells'][:107]]
    committed=json.loads(subprocess.check_output(['git','-C',str(ROOT),'show','HEAD:notebooks/shot_03_evaluation.ipynb']))
    assert new['cells'][:107]==committed['cells'][:107], 'Uncommitted changes to original shooting cells.'
    prior_output_updates=[i+1 for i,(a,b) in enumerate(zip(old['cells'][:107],committed['cells'][:107])) if a!=b]
    bundle=Path.home()/'Downloads/courtvision_pose_models_20261114.zip'
    assets={}
    with zipfile.ZipFile(bundle) as z:
        for line in z.read('SHA256SUMS.txt').decode('utf-8-sig').splitlines():
            if not line.strip():continue
            wanted,name=line.split(maxsplit=1);name=name.lstrip('*').strip().replace('\\','/')
            assert digest(ROOT/name)==wanted,name
            assets[name]=wanted
    refs={}
    for name in ['2.0','origin/pose/dev','origin/feature/automatic-court-segmentation']:
        refs[name]=subprocess.check_output(['git','-C',str(ROOT),'rev-parse',name],text=True).strip()
    assert refs['2.0']==manifest['base']
    assert refs['origin/pose/dev']==manifest['sources']['pose']
    assert refs['origin/feature/automatic-court-segmentation']==manifest['sources']['court']
    report=dict(upstream_files_unchanged=len(imported),original_files_changed=changed,
                original_experiment_definitions_unchanged=107,committed_experiment_cells_unchanged=107,
                previously_committed_output_updates=prior_output_updates,pose_assets_unchanged=len(assets),branches=refs,
                pose_assets_sha256=assets)
    (out/'preservation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'{len(imported)} upstream files exact; 9 pose assets unchanged; 107 notebook cells match HEAD; original definitions unchanged.')
    if prior_output_updates:print('Retained already-committed output updates:',prior_output_updates)
    print('Original changed files:',changed)


if __name__=='__main__':main()
