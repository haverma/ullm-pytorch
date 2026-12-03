"""Summarize an ongoing build without treating unpublished data as training-ready."""
import argparse
import json
from pathlib import Path
import shutil

from .manifest import load


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    a = p.parse_args()
    spec = load(a.root / 'build.json')
    records = [load(p) for p in sorted((a.root / 'sources').glob('*/complete.json'))]
    result = dict(build_id=spec['build_id'], expected_sources=len(spec['sources']),
                  sources_present=len(records), source_indices=[r['source_index'] for r in records],
                  train_tokens=sum(s['tokens'] for r in records for s in r['shards'] if s['split'] == 'train'),
                  validation_tokens=sum(s['tokens'] for r in records for s in r['shards'] if s['split'] == 'val'),
                  documents=sum(r['documents'] for r in records),
                  unpublished_token_bytes=sum(p.stat().st_size for p in (a.root / 'work').rglob('*.bin')),
                  free_bytes=shutil.disk_usage(a.root).free)
    ready = a.root / 'status/replica-verified.json'
    result['local_verified_snapshot'] = load(ready) if ready.exists() else None
    result['worker_exit_codes'] = {p.name: p.read_text().strip() for p in (a.root / 'status').glob('node-*.exit')}
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
