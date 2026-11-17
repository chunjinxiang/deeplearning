"""Local immutable inputs/results and atomic job status. No model imports."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import uuid

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STORE = ROOT / 'outputs/upload_workflow_v1'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


class Store:
    def __init__(self, root=DEFAULT_STORE):
        self.root = Path(root).resolve()

    def path(self, kind, key):
        if kind not in {'uploads', 'runs', 'profiles'} or not isinstance(key, str) or not re.fullmatch(r'[a-f0-9]{32}', key):
            raise ValueError('Invalid upload/run identifier.')
        return self.root / kind / key

    def create(self, kind, **metadata):
        key = uuid.uuid4().hex
        folder = self.path(kind, key)
        folder.mkdir(parents=True)
        write(folder / 'manifest.json', dict(id=key, created=now(), **metadata))
        return folder

    def list(self, kind):
        return sorted((read(p) for p in (self.root / kind).glob('*/manifest.json')),
                      key=lambda row: row['created'], reverse=True)

    def status(self, folder, state, **fields):
        result = dict(read(folder / 'manifest.json'), state=state, updated=now(), **fields)
        write(folder / 'manifest.json', result)
        return result
