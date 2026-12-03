"""Sample preparation's process tree plus node I/O; includes interference."""
import argparse
import json
from pathlib import Path
import time

import psutil


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pid', type=int, required=True)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    proc = psutil.Process(a.pid)
    started = time.monotonic()
    disk = psutil.disk_io_counters()._asdict()
    previous_time, previous_tokens = started, 0
    with a.output.open('a') as stream:
        while proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE:
            rows = []
            for path in sorted((a.root / 'sources').glob('*/complete.json')):
                rows.append(json.loads(path.read_text()))
            processes = [proc, *proc.children(recursive=True)]
            rss = cpu = 0
            for child in processes:
                try:
                    rss += child.memory_info().rss
                    t = child.cpu_times()
                    cpu += t.user + t.system
                except psutil.NoSuchProcess:
                    pass
            now = time.monotonic()
            tokens = sum(s['tokens'] for r in rows for s in r['shards'])
            item = dict(unix_time=time.time(), elapsed_seconds=now - started,
                        process_tree_rss_bytes=rss, process_tree_live_cpu_seconds=cpu,
                        completed_sources_visible=len(rows), completed_tokens_visible=tokens,
                        published_tokens_per_second_interval=(tokens - previous_tokens) / max(now - previous_time, 1e-9),
                        disk_io_node_delta={k: v - disk[k] for k, v in psutil.disk_io_counters()._asdict().items()},
                        note='Publication is source-atomic; token progress is staircase-shaped; node I/O includes peers/replication')
            stream.write(json.dumps(item) + '\n')
            stream.flush()
            previous_time, previous_tokens = now, tokens
            time.sleep(10)


if __name__ == '__main__':
    main()
