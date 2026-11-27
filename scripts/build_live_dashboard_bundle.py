"""Build a self-contained source/assets dashboard ZIP; never train or convert weights."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import zipfile
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]

def package_bytes(path):
    data = path.read_bytes()
    return data.replace(b'\r\n', b'\n') if path.suffix == '.sh' else data

def payload(root=ROOT, asset_source=None):
    names = [
        'deploy/mac/start-dashboard-mac.sh', 'requirements/requirements-live-dashboard.txt',
        'requirements/requirements-upload.txt', 'requirements/requirements-pose.lock.txt', 'tools/check_dashboard_package.py',
        'docs/mac_demo_rehearsal.md', 'app/live/README.md', 'app/uploads/README.md',
        'live-demo/engine.py', 'live-demo/frame-buffer.js', 'live-demo/camera.js',
        'live-demo/session.js', '.cache/models/yolo11m-pose.pt',
        'data/independent_test/shot_ground_truth_v2.csv',
        'data/practice_mlp_test_v1/shot_ground_truth_assistant_v1.csv',
        'data/shooting_workflow_smoke_v1/source_lineage_v1.json',
        'docs/upload_validation/source_label_correction.md',
        'outputs/pose/models/frozen/v1-upper.pkl', 'outputs/pose/models/b2_final.pkl',
        'outputs/pose/models/upper_final_lower.pkl',
        # The other two form scorer choices (app/live/form.py: SCORERS); their mappings are in data/pose/*.json.
        'outputs/pose/models/frozen/v1-upper-plus-a.pkl', 'outputs/pose/models/upper_final_a.pkl',
        'outputs/live_form_profiles_v1/sample_navy_v1.json',
        'outputs/live_form_profiles_v1/sample_navy_v1.npz',
    ]
    files = [root / n for n in names]
    for directory in ('app', 'courtvision'):
        files += [p for p in (root / directory).rglob('*')
                  if p.is_file() and '__pycache__' not in p.parts
                  and p.suffix in {'.py', '.json', '.js', '.css', '.html', '.svg'}]
    assets = root / 'live-demo/assets'
    if not assets.is_dir() and asset_source is not None:
        assets = asset_source / 'live-demo/assets'
    files += [root / 'live-demo/assets' / p.relative_to(assets) for p in assets.rglob('*')
              if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc']
    files += [p for p in (root / 'third_party/motionbert').rglob('*')
              if p.is_file() and (p.suffix in {'.py', '.md', '.txt'} or p.name == 'LICENSE')]
    if (root / 'third_party/__init__.py').is_file():
        files.append(root / 'third_party/__init__.py')
    files += list((root / 'configs').glob('*.json'))
    files += list((root / 'data/pose').glob('*.json'))
    files = sorted(set(files))
    for p in files:
        if not p.is_file() and not (asset_source is not None and (asset_source / p.relative_to(root)).is_file()):
            raise FileNotFoundError(p)
    return files

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--asset-source', type=Path, help='Existing extracted package root; use only for missing local assets. Frozen hashes must match.')
    args = parser.parse_args()
    frozen = json.loads((ROOT / 'docs/upload_validation/window_completion_v1/frozen_before.json').read_text(encoding='utf-8'))
    entries = {p.relative_to(ROOT).as_posix(): package_bytes(
        p if p.is_file() else args.asset_source / p.relative_to(ROOT))
        for p in payload(asset_source=args.asset_source)}
    # Portable inference helpers must follow current source, never an old bundle.
    # This copies runtime code only; no weights, normalisation or sampler changes.
    for name in ('live_recovery.py', 'room_tracking.py', 'room_inputs.py', 'trajectory_classifier.py', 'trajectory_cnn.py'):
        entries['live-demo/assets/courtvision/' + name] = (ROOT / 'courtvision' / name).read_bytes()
    for name, expected in frozen.items():
        if name not in entries or hashlib.sha256(entries[name]).hexdigest() != expected:
            raise ValueError('Missing or changed frozen asset: ' + name)
    # Every form scorer's frozen fit and mapping (V1 upper, V1 upper + A, A), checked against app/live/form_assets.json.
    scorer_assets = json.loads((ROOT / 'app/live/form_assets.json').read_text(encoding='utf-8'))
    for name, expected in scorer_assets.items():
        if name not in entries or hashlib.sha256(entries[name]).hexdigest() != expected:
            raise ValueError('Missing or changed form scorer asset: ' + name)
    # The Mac launcher lives in deploy/mac/ in the repository and at the top of the extracted bundle.
    entries['start-dashboard-mac.sh'] = entries.pop('deploy/mac/start-dashboard-mac.sh')
    entries['README.md'] = (ROOT / 'docs/mac_demo_rehearsal.md').read_bytes()
    head = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = bool(subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain'], text=True).strip())
    release = dict(name=args.output.stem, date=datetime.now().astimezone().date().isoformat(), source_commit=head,
                   source_worktree_dirty=dirty, source_state='working-tree snapshot; payload hashes identify exact packaged code',
                   frozen_sha256=frozen, form_scorer_sha256=scorer_assets,
                   form_scorers={'v1-upper': 'V1 upper - deep, default', 'deep': 'V1 upper + A - fusion', 'upper': 'A - classical upper body'},
                   recorded_history_included=False, live_and_upload_included=True,
                   validation_limit='Windows extracted-bundle checks; Mac MPS/iPhone/miniature-hoop rehearsal required')
    entries['release_info.json'] = (json.dumps(release, indent=2) + '\n').encode()
    manifest = {name: hashlib.sha256(data).hexdigest() for name, data in entries.items()}
    with zipfile.ZipFile(args.output, 'x', zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            info = zipfile.ZipInfo('CourtVision-dashboard/' + name)
            info.create_system = 3
            info.external_attr = (0o100755 if name.endswith('.sh') else 0o100644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
        archive.writestr('CourtVision-dashboard/bundle_manifest.json', json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(dict(path=str(args.output), files=len(manifest), bytes=args.output.stat().st_size,
                         sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(), frozen_files=len(frozen))))

if __name__ == '__main__':
    main()
