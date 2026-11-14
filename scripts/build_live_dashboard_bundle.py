"""Package the main live dashboard with existing weights; omit private recorded caches."""
from pathlib import Path
import argparse
import hashlib
import json
import zipfile

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=ROOT/'live-demo/CourtVision-dashboard-live-pose-preview-Mac-v1.zip')
    args=parser.parse_args()
    names=['app/__init__.py','app/main.py','app/live/__init__.py','app/live/service.py','app/live/routes.py','app/live/pose.py',
           'app/recorded/__init__.py','app/recorded/server.py','app/recorded/data.py','app/recorded/pose_overlay.py',
           'live-demo/engine.py','live-demo/camera.js','live-demo/session.js','live-demo/requirements.txt',
           'requirements-live-dashboard.txt','start-dashboard-mac.sh','app/live/README.md','.cache/models/yolo11m-pose.pt']
    pose=ROOT/'.cache/models/yolo11m-pose.pt'
    assert hashlib.sha256(pose.read_bytes()).hexdigest()=='29b17eaf3a3117cbea906090dbedf9159f7c6a49db58ec8b99ed2dfde1cf6eb2', 'Pose checkpoint changed.'
    files=[ROOT/n for n in names]
    files += sorted((ROOT/'app/recorded/static').glob('*'))
    files += sorted(p for p in (ROOT/'live-demo/assets').rglob('*') if p.is_file()
                    and '__pycache__' not in p.parts and p.suffix!='.pyc')
    for relative in ['live_recovery.py','trajectory_classifier.py','trajectory_cnn.py']:
        assert (ROOT/'courtvision'/relative).read_bytes()==(ROOT/'live-demo/assets/courtvision'/relative).read_bytes(), relative
    for relative in ['combined/frozen_manifest.json','cnn/frozen_manifest.json','best_custom_v2.pt','sample.mp4']:
        assert (ROOT/'live-demo/assets'/relative).is_file(), relative
    manifest={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    with zipfile.ZipFile(args.output,'x',zipfile.ZIP_DEFLATED) as archive:
        for p in files:archive.write(p,Path('CourtVision-dashboard')/p.relative_to(ROOT))
        archive.writestr('CourtVision-dashboard/README.md',(ROOT/'app/live/README.md').read_text(encoding='utf-8'))
        archive.writestr('CourtVision-dashboard/bundle_manifest.json',json.dumps(manifest,indent=2)+'\n')
    print('Created:',args.output)
    print('SHA256:',hashlib.sha256(args.output.read_bytes()).hexdigest())

if __name__=='__main__':main()
