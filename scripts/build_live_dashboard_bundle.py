"""Package the main live dashboard with existing weights; omit private recorded caches."""
from pathlib import Path
import argparse
import hashlib
import json
import zipfile

ROOT=Path(__file__).resolve().parents[1]

def package_bytes(path):
    data = path.read_bytes()
    return data.replace(b'\r\n', b'\n') if path.suffix == '.sh' else data


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=ROOT/'live-demo/CourtVision-dashboard-pose-panel-v2.zip')
    args=parser.parse_args()
    names=['app/__init__.py','app/main.py','app/live/__init__.py','app/live/service.py','app/live/routes.py','app/live/pose.py','app/live/court.py','app/live/regions.py','app/live/sample_court.json','app/live/matching.py','app/live/form.py','app/live/form_assets.json','app/pose/__init__.py','app/pose/engine.py','app/pose/environment.py',
           'app/recorded/__init__.py','app/recorded/server.py','app/recorded/data.py','app/recorded/pose_overlay.py',
           'live-demo/engine.py','live-demo/frame-buffer.js','live-demo/camera.js','live-demo/session.js','live-demo/requirements.txt',
           'requirements-live-dashboard.txt','requirements-pose.lock.txt','tools/setup_demo_machine.md','start-dashboard-mac.sh','app/live/README.md','.cache/models/yolo11m-pose.pt']
    pose=ROOT/'.cache/models/yolo11m-pose.pt'
    assert hashlib.sha256(pose.read_bytes()).hexdigest()=='29b17eaf3a3117cbea906090dbedf9159f7c6a49db58ec8b99ed2dfde1cf6eb2', 'Pose checkpoint changed.'
    files=[ROOT/n for n in names]
    files += sorted((ROOT/'app/recorded/static').glob('*'))
    files += sorted(p for p in (ROOT/'live-demo/assets').rglob('*') if p.is_file()
                    and '__pycache__' not in p.parts and p.suffix!='.pyc')
    files += sorted((ROOT/'courtvision').glob('*.py'))
    files += sorted((ROOT/'courtvision/pose').glob('*.py'))
    files += sorted((ROOT/'courtvision/backend').glob('*.py'))
    files += sorted((ROOT/'courtvision/court_registration_v2').glob('*.py'))
    files += sorted(p for p in (ROOT/'third_party/motionbert').rglob('*') if p.is_file() and (p.suffix in {'.py','.md','.txt'} or p.name=='LICENSE'))
    if (ROOT/'third_party/__init__.py').is_file():files.append(ROOT/'third_party/__init__.py')
    files += sorted((ROOT/'configs').glob('*.json'))
    files += sorted((ROOT/'data/pose').glob('*.json'))
    files += [ROOT/n for n in ['outputs/pose/models/frozen/v1-upper.pkl','outputs/pose/models/b2_final.pkl','outputs/pose/models/upper_final_lower.pkl',
        'outputs/live_form_profiles_v1/sample_navy_v1.json','outputs/live_form_profiles_v1/sample_navy_v1.npz']]
    files=list(dict.fromkeys(files))
    for relative in ['live_recovery.py','trajectory_classifier.py','trajectory_cnn.py']:
        assert (ROOT/'courtvision'/relative).read_bytes()==(ROOT/'live-demo/assets/courtvision'/relative).read_bytes(), relative
    for relative in ['combined/frozen_manifest.json','cnn/frozen_manifest.json','best_custom_v2.pt','sample.mp4']:
        assert (ROOT/'live-demo/assets'/relative).is_file(), relative
    manifest={p.relative_to(ROOT).as_posix():hashlib.sha256(package_bytes(p)).hexdigest() for p in files}
    with zipfile.ZipFile(args.output,'x',zipfile.ZIP_DEFLATED) as archive:
        for p in files:archive.writestr((Path('CourtVision-dashboard')/p.relative_to(ROOT)).as_posix(),package_bytes(p))
        archive.writestr('CourtVision-dashboard/README.md',(ROOT/'app/live/README.md').read_text(encoding='utf-8'))
        archive.writestr('CourtVision-dashboard/bundle_manifest.json',json.dumps(manifest,indent=2)+'\n')
    print('Created:',args.output)
    print('SHA256:',hashlib.sha256(args.output.read_bytes()).hexdigest())

if __name__=='__main__':main()
