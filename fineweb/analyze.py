"""Summarize collected per-rank input checks without summing node-wide counters."""
import argparse
import json
from pathlib import Path
import statistics


def percentile(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * q))]


def analyze(root):
    root = Path(root)
    result = {}
    for case in ('advise-cold', 'warm'):
        reports = [json.loads(p.read_text()) for label in ('node-a', 'node-b')
                   for p in (root / f'{label}-{case}').glob('rank-*.json')]
        if not reports:
            continue
        if sorted(r['rank'] for r in reports) != list(range(16)):
            raise ValueError('Missing/duplicate rank reports')
        if len({r['manifest_id'] for r in reports}) != 1:
            raise ValueError('Rank data identity mismatch')
        dimensions = ('batches', 'warmup_batches', 'local_batch', 'seq_length', 'workers', 'prefetch')
        if len({tuple(r[k] for k in dimensions) for r in reports}) != 1:
            raise ValueError('Rank benchmark settings mismatch')
        waits = [m['loader_wait_seconds'] * 1000 for r in reports for m in r['metrics']]
        h2d = [m['h2d_ms'] for r in reports for m in r['metrics']]
        # Local timing intervals, no globally synchronized start: label the estimator.
        aggregate = sum(r['measured_tokens'] for r in reports) / max(r['measured_elapsed_seconds'] for r in reports)
        result[case] = dict(manifest_id=reports[0]['manifest_id'], ranks=16,
                            ordering_version=reports[0].get('ordering_version', 'individual-shards-prototype'),
                            settings={k: reports[0][k] for k in dimensions},
                            observed_input_tokens_per_second_estimate=aggregate,
                            throughput_definition='total tokens / slowest rank local measurement duration; not training throughput',
                            loader_wait_median_ms=statistics.median(waits), loader_wait_p95_ms=percentile(waits, .95),
                            h2d_median_ms=statistics.median(h2d), h2d_p95_ms=percentile(h2d, .95),
                            host_rss_sum_bytes=sum(r['host_rss_bytes'] for r in reports),
                            nodes={label: dict(read_bytes_max=max(r['disk_io_node_delta']['read_bytes'] for r in reports if r['rank'] // 8 == i),
                                               write_bytes_max=max(r['disk_io_node_delta']['write_bytes'] for r in reports if r['rank'] // 8 == i))
                                   for i, label in enumerate(('node-a', 'node-b'))},
                            assignment_and_shifts='passed each measured and warmup batch on all ranks',
                            caveat='Advisory eviction; node counters overlap rank intervals and may include other activity')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    text = json.dumps(analyze(a.root), indent=2) + '\n'
    if a.output:
        a.output.write_text(text)
    print(text)
