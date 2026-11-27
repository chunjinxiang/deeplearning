"""Read-only byte checks plus dependency/import checks for the pose runtime."""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import importlib
import json
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]

def pose_import_problem():
    """Exercise the real frozen-scorer import chain, not just package metadata."""
    try:
        sys.path.insert(0, str(ROOT))
        importlib.import_module('app.pose.engine')
        importlib.import_module('courtvision.pose.frozen')
    except Exception as error:
        return f'Pose runtime imports failed: {error}. Reinstall requirements/requirements-upload.txt in this folder.'
    return None

def dependencies(path):
    for raw in path.read_text(encoding='utf-8').splitlines():
        line = raw.split('#', 1)[0].strip()
        if not line:
            continue
        if line.startswith('-r '):
            yield from dependencies(path.parent / line[3:].strip())
        elif '==' in line:
            yield line.split('==', 1)
        else:
            raise ValueError('Expected a pinned dependency: ' + line)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dependencies-only', action='store_true')
    args = parser.parse_args()
    problems = []
    if args.dependencies_only:
        for name, expected in dependencies(ROOT / 'requirements' / 'requirements-upload.txt'):
            try:
                actual = importlib.metadata.version(name)
                # Local CUDA wheel suffix does not change the pinned public version.
                if actual.split('+', 1)[0] != expected:
                    problems.append(f'{name}: expected {expected}, found {actual}')
            except importlib.metadata.PackageNotFoundError:
                problems.append(f'{name}: missing')
        if not problems:
            problem = pose_import_problem()
            if problem:
                problems.append(problem)
    else:
        manifest_path = ROOT / 'bundle_manifest.json'
        if not manifest_path.is_file():
            raise SystemExit('Run this check from the extracted release package.')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        for name, expected in manifest.items():
            path = (ROOT / name).resolve()
            if not path.is_relative_to(ROOT.resolve()) or not path.is_file():
                problems.append(name + ': missing or invalid path')
            elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                problems.append(name + ': differs from packaged bytes')
        release = json.loads((ROOT / 'release_info.json').read_text(encoding='utf-8'))
        for name, expected in release['frozen_sha256'].items():
            if manifest.get(name) != expected:
                problems.append(name + ': does not match frozen asset hash')
        print(f'Checked {len(manifest)} package files and {len(release["frozen_sha256"])} frozen assets.')
        print(f'Host: {platform.system()} {platform.machine()}, Python {sys.version.split()[0]}')
    if problems:
        print('\n'.join(problems))
        raise SystemExit(1)
    print('PASS: ' + ('pinned dependencies available' if args.dependencies_only else 'package bytes verified; camera/performance still require rehearsal'))

if __name__ == '__main__':
    main()
