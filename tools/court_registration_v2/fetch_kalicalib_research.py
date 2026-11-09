"""Download only official public KaliCalib resources into an isolated output tree."""
from pathlib import Path
import hashlib
import json
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/court_registration_v2/research_registration_baseline_20261109'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    tree_url = 'https://api.github.com/repos/CEA-LIST/KaliCalib/git/trees/main?recursive=1'
    response = session.get(tree_url, timeout=40)
    response.raise_for_status()
    tree = response.json()
    (OUT/'official_tree.json').write_text(json.dumps(tree, indent=2), encoding='utf-8')
    rows = []
    for entry in tree['tree']:
        name = entry['path']
        if entry['type'] != 'blob':
            continue
        print(name, entry.get('size'), flush=True)
        if not (name.endswith(('.py', '.yml', '.yaml', '.txt', '.sh', '.md', '.json', '.png', '.jpg')) or name in ['models/model_test.pth','models/model_challenge.pth','dataset/challenge_set.zip']):
            continue
        url = f"https://raw.githubusercontent.com/CEA-LIST/KaliCalib/{tree['sha']}/{name}"
        target = OUT/'official'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            if name == 'models/model_test.pth':
                cached = ROOT/'outputs/pretrained_court_models_20261108/weights/kalicalib_model_test.pth'
                data = cached.read_bytes()
                # Verify the cached bytes against the official Git blob identity.
                blob = hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
                if blob != entry['sha']:
                    raise ValueError('Cached test checkpoint differs from official Git blob')
            else:
                r = session.get(url, timeout=120)
                r.raise_for_status()
                data = r.content
            target.write_bytes(data)
        data = target.read_bytes()
        blob = hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
        if blob != entry['sha']:
            raise ValueError('Official Git blob mismatch: '+name)
        rows.append(dict(path=name,url=url,size=len(data),git_blob=blob,sha256=hashlib.sha256(data).hexdigest()))
    (OUT/'official_downloads.json').write_text(json.dumps(dict(commit=tree['sha'],files=rows),indent=2),encoding='utf-8')
    print('Verified',len(rows),'official files',flush=True)


if __name__ == '__main__':
    main()
