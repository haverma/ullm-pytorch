"""Audit global IDs and measure the input/H2D path; no model training."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import time

import psutil
import torch
import torch.distributed as dist

from .dataset import TokenDataset, make_loader
from .manifest import atomic_json
from .sampler import GlobalBatchSampler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seq-length', type=int, default=2048)
    p.add_argument('--local-batch', type=int, default=4)
    p.add_argument('--batches', type=int, default=64)
    p.add_argument('--warmup', type=int, default=8)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--prefetch', type=int, default=2)
    p.add_argument('--start-batch', type=int, default=0)
    p.add_argument('--cache-mode', choices=['warm', 'advise-cold', 'as-is'], default='as-is')
    a = p.parse_args()
    rank, world, local = int(os.getenv('RANK', 0)), int(os.getenv('WORLD_SIZE', 1)), int(os.getenv('LOCAL_RANK', 0))
    torch.set_num_threads(1)
    torch.cuda.set_device(local)
    device = torch.device('cuda', local)
    if world > 1:
        dist.init_process_group('nccl', timeout=timedelta(minutes=5), device_id=device)
    try:
        dataset = TokenDataset(a.manifest, a.seq_length)
        if world > 1:
            ids = [None] * world
            dist.all_gather_object(ids, dataset.manifest['manifest_id'])
            if len(set(ids)) != 1:
                raise ValueError('Ranks disagree on dataset identity')
        # Only local rank 0 issues advisory eviction. This is not a global cache drop.
        if a.cache_mode == 'advise-cold' and local == 0:
            for shard in dataset.shards:
                with (dataset.root / shard['path']).open('rb') as f:
                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        if world > 1:
            dist.barrier()
        def loader():
            sampler = GlobalBatchSampler(len(dataset), a.local_batch, rank, world,
                                         a.start_batch, a.batches + a.warmup)
            return make_loader(dataset, sampler, a.workers, a.prefetch)
        if a.cache_mode == 'warm':
            for batch in loader():
                _ = batch['inputs'].sum()
        disk_before = psutil.disk_io_counters()._asdict()
        proc = psutil.Process()
        cpu_before = psutil.cpu_times()._asdict()
        iterator = iter(loader())
        metrics = []
        started = time.perf_counter()
        measured_started = None
        for step in range(a.batches + a.warmup):
            if step == a.warmup:
                measured_started = time.perf_counter()
            then = time.perf_counter()
            batch = next(iterator)
            wait = time.perf_counter() - then
            cursor = a.start_batch + step
            sampler = GlobalBatchSampler(len(dataset), a.local_batch, rank, world, cursor, 1)
            expected = next(iter(sampler))
            if batch['sample_id'].tolist() != [list(v) for v in expected]:
                raise ValueError('Rank/worker assignment mismatch')
            if not torch.equal(batch['inputs'][:, 1:], batch['targets'][:, :-1]):
                raise ValueError('Target shift mismatch')
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            inputs = batch['inputs'].to(device, non_blocking=True)
            targets = batch['targets'].to(device, non_blocking=True)
            end.record()
            end.synchronize()
            if inputs.shape != targets.shape:
                raise ValueError('Transfer shape mismatch')
            if step >= a.warmup:
                metrics.append(dict(loader_wait_seconds=wait, h2d_ms=begin.elapsed_time(end)))
        elapsed = time.perf_counter() - started
        measured_elapsed = time.perf_counter() - measured_started
        children = proc.children(recursive=True)
        report = dict(rank=rank, world_size=world, local_rank=local,
                      manifest_id=dataset.manifest['manifest_id'], cache_mode=a.cache_mode,
                      ordering_version='source-groups-v1',
                      cache_caveat='advisory eviction only; physical read counters determine storage activity',
                      batches=a.batches, warmup_batches=a.warmup, seq_length=a.seq_length,
                      local_batch=a.local_batch, workers=a.workers, prefetch=a.prefetch,
                      elapsed_including_warmup_seconds=elapsed,
                      measured_tokens=a.batches * a.local_batch * a.seq_length,
                      measured_elapsed_seconds=measured_elapsed,
                      observed_tokens_per_second=a.batches * a.local_batch * a.seq_length / measured_elapsed,
                      input_path_tokens_per_second=a.batches * a.local_batch * a.seq_length /
                          sum(m['loader_wait_seconds'] + m['h2d_ms'] / 1000 for m in metrics),
                      loader_wait_seconds=sum(m['loader_wait_seconds'] for m in metrics),
                      h2d_ms=sum(m['h2d_ms'] for m in metrics),
                      host_rss_bytes=proc.memory_info().rss + sum(c.memory_info().rss for c in children if c.is_running()),
                      disk_io_node_delta={k: v - disk_before[k] for k, v in psutil.disk_io_counters()._asdict().items()},
                      cpu_times_node_delta={k: v - cpu_before[k] for k, v in psutil.cpu_times()._asdict().items()},
                      cpu_affinity=proc.cpu_affinity(),
                      sample_assignment='checked each batch against disjoint arithmetic global stream',
                      tail_sequences_per_epoch=sampler.dropped_sequences_per_epoch,
                      unused_token_tail=dataset.tokens - 1 - len(dataset) * a.seq_length,
                      next_consumed_global_batch=a.start_batch + a.batches + a.warmup,
                      metrics=metrics)
        a.output.mkdir(parents=True, exist_ok=True)
        atomic_json(a.output / f'rank-{rank:02d}.json', report)
        if world > 1:
            dist.barrier()
        if rank == 0:
            print(json.dumps(dict(status='passed', world_size=world, output=str(a.output))), flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
