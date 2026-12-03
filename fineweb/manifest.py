"""Portable dataset identity and atomic metadata publication."""
import hashlib
import json
import os
from pathlib import Path


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def checksum(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temp.open('w') as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)
    fsync_dir(path.parent)


def fsync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def load(path):
    return json.loads(Path(path).read_text())


def build_spec(source_manifest, config):
    source = load(source_manifest)
    files = sorted(source['files'], key=lambda x: x['path'])
    if len({f['path'] for f in files}) != len(files):
        raise ValueError('Duplicate source paths')
    if any(Path(f['path']).is_absolute() or '..' in Path(f['path']).parts for f in files):
        raise ValueError('Unsafe source path')
    spec = dict(format_version=1, source_repo=source['repo'], source_revision=source['revision'],
                sources=files, config=config)
    spec['build_id'] = identity(spec)
    return spec


def source_name(index):
    return f'source-{index:05d}'


def verify_record(root, record):
    for item in [*record['shards'], record['document_index']]:
        path = Path(root) / item['path']
        if not path.is_file() or path.stat().st_size != item['bytes'] or checksum(path) != item['sha256']:
            raise ValueError(f'Artifact failed integrity check: {path}')


def read_snapshot(path):
    snapshot = load(path)
    claimed = snapshot.pop('manifest_id')
    if identity(snapshot) != claimed:
        raise ValueError('Manifest identity mismatch')
    snapshot['manifest_id'] = claimed
    return snapshot
