"""Build a portable Mac bundle from prepared assets without changing any weights."""
from pathlib import Path
import argparse
import hashlib
import json
import zipfile

HERE = Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=HERE/'CourtVision-live-demo-Mac-model-options-v1.zip')
    args=parser.parse_args()
    source=['run.py','engine.py','camera.js','session.js','frame-buffer.js','index.html','README.md',
            'requirements.txt','start-mac.sh']
    assets=HERE/'assets'
    if not (assets/'combined/frozen_manifest.json').is_file():
        raise SystemExit('Run prepare_from_project.py first to prepare existing model files.')
    shared=HERE.parent/'courtvision/live_recovery.py'
    if not shared.is_file() or shared.read_bytes()!=(assets/'courtvision/live_recovery.py').read_bytes():
        raise SystemExit('Packaged recovery code differs from the shared code. Run prepare_from_project.py.')
    if not (assets/'cnn/frozen_manifest.json').is_file():
        raise SystemExit('Missing CNN assets. Run prepare_from_project.py.')
    if (HERE.parent/'courtvision/trajectory_cnn.py').read_bytes() != (assets/'courtvision/trajectory_cnn.py').read_bytes():
        raise SystemExit('Packaged CNN scorer differs from the shared source. Run prepare_from_project.py.')
    files=[HERE/name for name in source]+sorted(p for p in assets.rglob('*')
        if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc')
    manifest={str(p.relative_to(HERE)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    # Exclusive creation preserves previous handoff archives.
    with zipfile.ZipFile(args.output,'x',zipfile.ZIP_DEFLATED) as archive:
        for path in files:archive.write(path,Path('live-demo')/path.relative_to(HERE))
        archive.writestr('live-demo/bundle_manifest.json',json.dumps(manifest,indent=2)+'\n')
    print('Created:',args.output)
    print('SHA256:',hashlib.sha256(args.output.read_bytes()).hexdigest())

if __name__=='__main__':main()
