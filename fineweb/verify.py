"""Validate artifact hashes, document split decisions, and token-accounting rules."""
import argparse
import json
from pathlib import Path

import numpy as np

from .manifest import read_snapshot, verify_record
from .prepare import DOC_DTYPE


def verify(manifest, only_sources=None):
    path = Path(manifest)
    root = path.parent.parent
    snapshot = read_snapshot(path)
    seen = set()
    docs = tokens = 0
    for record in snapshot['sources']:
        if record['source_index'] in seen:
            raise ValueError('Duplicate source assignment')
        seen.add(record['source_index'])
        if only_sources is not None and record['source_index'] not in only_sources:
            continue
        if 'implementation_check_limits' not in snapshot['config'] and record['rows'] != record['parquet_rows']:
            raise ValueError('Full source did not cover every Parquet row')
        if record['documents'] + record['skipped_empty_or_null'] != record['rows']:
            raise ValueError('Source row accounting mismatch')
        verify_record(root, record)
        index = np.memmap(root / record['document_index']['path'], dtype=DOC_DTYPE, mode='r') if record['documents'] else []
        if len(index) != record['documents']:
            raise ValueError('Document index count mismatch')
        if any(s['bytes'] != s['tokens'] * 2 for s in record['shards']):
            raise ValueError('Token/dtype byte count mismatch')
        totals = [0, 0]
        last_row = -1
        for start in range(0, len(index), 65536):
            batch = index[start:start + 65536]
            hashes = np.frombuffer(batch['digest'].tobytes(), dtype='>u8').reshape(-1, 4)[:, 0]
            expected = hashes % 10000 < snapshot['config']['validation_buckets']
            if not np.array_equal(expected, batch['split']):
                raise ValueError('Document split violates stable hash rule')
            if batch['row'][0] <= last_row or np.any(batch['row'][1:] <= batch['row'][:-1]):
                raise ValueError('Document source rows are not strictly increasing')
            last_row = int(batch['row'][-1])
            for split in (0, 1):
                part = batch[batch['split'] == split]
                if len(part):
                    offsets = np.cumsum(part['length'], dtype=np.uint64) - part['length'] + totals[split]
                    if not np.array_equal(part['offset'], offsets):
                        raise ValueError('Document token offsets are discontinuous')
                    totals[split] += int(part['length'].sum())
        for split, name in enumerate(('train', 'val')):
            if totals[split] != sum(s['tokens'] for s in record['shards'] if s['split'] == name):
                raise ValueError('Document/shard token accounting mismatch')
        docs += record['documents']
        tokens += sum(totals)
    result = dict(manifest_id=snapshot['manifest_id'], sources=len(seen), documents=docs,
                  tokens=tokens, sha256_verified=True, stable_split_verified=True,
                  verification_scope='all sources' if only_sources is None else sorted(only_sources),
                  near_duplicate_leakage='not eliminated; exact-text membership consistent, not deduplicated')
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    verify(p.parse_args().manifest)
