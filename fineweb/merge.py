"""Publish immutable snapshots of complete sources, in canonical source order."""
import argparse
from pathlib import Path

from .manifest import atomic_json, identity, load, source_name, verify_record


def merge(root, require_complete=False, verify=True):
    root = Path(root)
    spec = load(root / 'build.json')
    records = []
    for index, source in enumerate(spec['sources']):
        path = root / 'sources' / source_name(index) / 'complete.json'
        if not path.exists():
            continue
        record = load(path)
        if record['build_id'] != spec['build_id'] or record['source_index'] != index or record['source'] != source:
            raise ValueError('Source ownership/identity mismatch')
        if verify:
            verify_record(root, record)
        records.append(record)
    if not records or (require_complete and len(records) != len(spec['sources'])):
        raise ValueError(f'Only {len(records)}/{len(spec["sources"])} sources complete')
    snapshot = dict(format_version=1, build_id=spec['build_id'], config=spec['config'],
                    source_repo=spec['source_repo'], source_revision=spec['source_revision'],
                    complete=len(records) == len(spec['sources']), expected_sources=len(spec['sources']),
                    sources=records)
    snapshot['manifest_id'] = identity(snapshot)
    path = root / 'manifests' / (snapshot['manifest_id'] + '.json')
    if path.exists() and load(path) != snapshot:
        raise ValueError('Immutable snapshot collision')
    if not path.exists():
        atomic_json(path, snapshot)
    print(path, flush=True)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--require-complete', action='store_true')
    a = p.parse_args()
    merge(a.root, a.require_complete)


if __name__ == '__main__':
    main()
