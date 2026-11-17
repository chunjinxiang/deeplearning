"""Verify pre-task files and the subsequently supplied frozen asset package."""
import subprocess
from courtvision.uploads.storage import ROOT, read, write, sha


def main():
    folder=ROOT/'outputs/upload_validation'
    before=read(folder/'preservation_before.json')
    assets=read(folder/'assets_before.json')
    changed=[p for p,h in before.items() if not (ROOT/p).is_file() or sha(ROOT/p)!=h]
    # The user supplied four exact frozen/label files after the initial snapshot.
    # These differ only in checkout line endings. Never rewrite them to conceal it.
    line_endings=[]
    for name in changed:
        committed=subprocess.check_output(['git','-C',str(ROOT),'show','37b4b9f:'+name.replace('\\','/')])
        current=(ROOT/name).read_bytes()
        if current.replace(b'\r\n',b'\n')==committed.replace(b'\r\n',b'\n'):
            line_endings.append(name)
    changed_assets=[p for p,h in assets.items() if sha(ROOT/p)!=h]
    shared=['courtvision/pose','courtvision/backend','courtvision/core.py','courtvision/live_recovery.py',
            'courtvision/trajectory_classifier.py','courtvision/trajectory_cnn.py','app/live','integration/results']
    unchanged=subprocess.run(['git','-C',str(ROOT),'diff','--quiet','37b4b9f','--',*shared]).returncode==0
    report=dict(original_files=len(before), byte_identical_original_files=len(before)-len(changed),
                user_supplied_text_equivalent_asset_files=line_endings,
                unexpected_original_changes=sorted(set(changed)-set(line_endings)),
                supplied_assets=len(assets),changed_supplied_assets=changed_assets,
                shared_models_tracking_and_saved_results_unchanged=unchanged)
    write(folder/'preservation_after.json',report)
    print(report)
    assert not report['unexpected_original_changes'] and not changed_assets and unchanged


if __name__=='__main__':main()
