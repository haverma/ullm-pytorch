"""Collect final build evidence after independent incremental checksum verification."""
import argparse
import json
from pathlib import Path
import shutil

from .manifest import load, read_snapshot


def collect(root, node_index):
    root = Path(root)
    spec = load(root / 'build.json')
    ready = load(root / 'status/replica-verified.json')
    snapshot = read_snapshot(root / 'manifests' / (ready['manifest_id'] + '.json'))
    if not snapshot['complete'] or not ready['complete']:
        raise ValueError('Full build is not ready')
    if ready['source_count'] != len(spec['sources']) or not ready['verified_sha256']:
        raise ValueError('Local verification incomplete')
    records = snapshot['sources']
    if [r['source_index'] for r in records] != list(range(len(spec['sources']))):
        raise ValueError('Canonical source coverage/uniqueness mismatch')
    for record in records:
        if record['source'] != spec['sources'][record['source_index']] or record['build_id'] != spec['build_id']:
            raise ValueError('Source provenance mismatch')
        if record['rows'] != record['parquet_rows'] or record['rows'] != record['documents'] + record['skipped_empty_or_null']:
            raise ValueError('Incomplete source rows')
        if any(s['bytes'] != s['tokens'] * 2 for s in record['shards']):
            raise ValueError('Shard token/dtype mismatch')
        if record['document_index']['bytes'] != record['documents'] * 57:
            raise ValueError('Document index size mismatch')
    owned = [r for r in records if r['source_index'] % 2 == node_index]
    samples = [json.loads(line) for line in (root / f'status/node-{node_index}-resources.jsonl').read_text().splitlines()]
    metrics = [load(root / 'sources' / f'source-{r["source_index"]:05d}' / 'metrics.json') for r in owned]
    end = (root / f'status/node-{node_index}.exit').stat().st_mtime
    elapsed = end - samples[0]['unix_time']
    return dict(manifest_id=ready['manifest_id'], build_id=spec['build_id'], source_count=len(records),
                complete=True, own_source_count=len(owned), node_index=node_index,
                preparation_exit_code=(root / f'status/node-{node_index}.exit').read_text().strip(),
                documents=sum(r['documents'] for r in records),
                skipped_empty_or_null=sum(r['skipped_empty_or_null'] for r in records),
                train_tokens=sum(s['tokens'] for r in records for s in r['shards'] if s['split'] == 'train'),
                validation_tokens=sum(s['tokens'] for r in records for s in r['shards'] if s['split'] == 'val'),
                shard_count=sum(len(r['shards']) for r in records),
                token_bytes=sum(s['bytes'] for r in records for s in r['shards']),
                document_index_bytes=sum(r['document_index']['bytes'] for r in records),
                local_integrity_verification=ready,
                preparation_wall_seconds_including_monitor_shutdown=elapsed,
                own_tokens_per_second=sum(s['tokens'] for r in owned for s in r['shards']) / elapsed,
                own_source_cpu_seconds=sum(m['cpu_seconds'] for m in metrics),
                peak_sampled_preparation_rss_bytes=max(s['process_tree_rss_bytes'] for s in samples),
                last_sampled_node_disk_delta=samples[-1]['disk_io_node_delta'],
                free_bytes=shutil.disk_usage(root).free,
                temporary_private_key_present=(root / 'status/replication-key').exists())


def probe_sequences(root, manifest_id):
    from .dataset import TokenDataset
    import torch
    result = {}
    for split in ('train', 'val'):
        dataset = TokenDataset(Path(root) / 'manifests' / (manifest_id + '.json'), 2048, split)
        indices = sorted({0, len(dataset) // 4, len(dataset) // 2, 3 * len(dataset) // 4, len(dataset) - 1})
        for i in indices:
            item = dataset[i]
            if not torch.equal(item['inputs'][1:], item['targets'][:-1]):
                raise ValueError('Far-position target shift mismatch')
            if int(item['inputs'].min()) < 0 or int(item['inputs'].max()) >= 50257:
                raise ValueError('Far-position token outside vocabulary')
        result[split] = dict(total_tokens=dataset.tokens, sequences=len(dataset),
                             sequence_length=2048, probed_sequence_ids=indices,
                             token_positions=[i * 2048 for i in indices], status='passed')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--node-index', type=int, required=True, choices=[0, 1])
    a = p.parse_args()
    report = collect(a.root, a.node_index)
    report['far_position_probes'] = probe_sequences(a.root, report['manifest_id'])
    print(json.dumps(report, indent=2))
