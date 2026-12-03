"""FineWeb integration trainer: one process or torchrun; legacy trainers untouched.

Checkpoint data position is recorded, but full distributed recovery is Exercise 5.
"""
import argparse
from contextlib import nullcontext
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from model import TinyLM
from .dataset import TokenDataset, make_loader
from .manifest import atomic_json, fsync_dir
from .sampler import GlobalBatchSampler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--seq-length', type=int, default=128)
    p.add_argument('--local-batch', type=int, default=2)
    p.add_argument('--embed-dim', type=int, default=192)
    p.add_argument('--n-heads', type=int, default=6)
    p.add_argument('--n-layers', type=int, default=6)
    p.add_argument('--steps', type=int, default=20)
    p.add_argument('--eval-interval', type=int, default=20)
    p.add_argument('--eval-batches', type=int, default=4)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--prefetch', type=int, default=2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--learning-rate', type=float, default=3e-4)
    p.add_argument('--bf16', action='store_true')
    a = p.parse_args()
    if min(a.steps, a.eval_interval, a.eval_batches, a.local_batch, a.seq_length) < 1:
        p.error('Step/batch/sequence dimensions must be positive')
    rank, world, local = int(os.getenv('RANK', 0)), int(os.getenv('WORLD_SIZE', 1)), int(os.getenv('LOCAL_RANK', 0))
    torch.set_num_threads(1)
    device = torch.device('cuda', local) if a.device == 'cuda' else torch.device(a.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo',
                                timeout=timedelta(minutes=5), device_id=device if device.type == 'cuda' else None)
    try:
        torch.manual_seed(a.seed)
        dataset = TokenDataset(a.manifest, a.seq_length, seed=a.seed)
        validation = TokenDataset(a.manifest, a.seq_length, split='val', seed=a.seed)
        signature = dict(manifest_id=dataset.manifest['manifest_id'],
                         settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items() if k != 'run_dir'})
        if world > 1:
            signatures = [None] * world
            dist.all_gather_object(signatures, signature)
            if any(v != signatures[0] for v in signatures):
                raise ValueError('Rank configuration/data mismatch')
        sampler = GlobalBatchSampler(len(dataset), a.local_batch, rank, world, batches=a.steps)
        loader = make_loader(dataset, sampler, a.workers, a.prefetch, device.type == 'cuda')
        model = TinyLM(50257, a.seq_length, a.embed_dim, a.n_heads, a.n_layers).to(device)
        ddp = DistributedDataParallel(model, device_ids=[local] if device.type == 'cuda' else None) if world > 1 else model
        optimizer = torch.optim.AdamW(model.parameters(), lr=a.learning_rate, weight_decay=0.1)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.steps)
        a.run_dir.mkdir(parents=True, exist_ok=True)
        if rank == 0:
            with (a.run_dir / 'config.json').open('x') as f:
                json.dump(dict(signature, world_size=world), f, indent=2)
        def precision():
            return torch.autocast(device.type, dtype=torch.bfloat16) if a.bf16 else nullcontext()
        def sync():
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
        iterator = iter(loader)
        log = []
        started = time.perf_counter()
        for step in range(1, a.steps + 1):
            before = time.perf_counter()
            batch = next(iterator)
            waited = time.perf_counter() - before
            x, y = batch['inputs'].to(device, non_blocking=True), batch['targets'].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with precision():
                _, loss = ddp(x, y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite loss at step {step}, rank {rank}')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            # Advance only after the optimizer has consumed the returned batch.
            cursor = sampler.state(dataset.manifest['manifest_id'], a.seq_length, step, a.seed)
            if step == 1 or step % a.eval_interval == 0 or step == a.steps:
                mean = loss.detach().clone()
                if world > 1:
                    dist.all_reduce(mean)
                    mean /= world
                sync()
                metric = dict(step=step, train_loss=mean.item(), gradient_norm=float(norm),
                              loader_wait_seconds=waited, elapsed_seconds=time.perf_counter() - started,
                              consumed_tokens=step * world * a.local_batch * a.seq_length)
                if step % a.eval_interval == 0 or step == a.steps:
                    ddp.eval()
                    val_loader = make_loader(validation, GlobalBatchSampler(len(validation), a.local_batch,
                                             rank, world, batches=a.eval_batches), workers=0,
                                             pin_memory=device.type == 'cuda')
                    value = torch.zeros((), device=device)
                    with torch.no_grad():
                        for vb in val_loader:
                            with precision():
                                _, vl = model(vb['inputs'].to(device), vb['targets'].to(device))
                            value += vl.detach()
                    if world > 1:
                        dist.all_reduce(value)
                    metric['validation_loss'] = value.item() / (a.eval_batches * world)
                    ddp.train()
                if rank == 0:
                    log.append(metric)
                    with (a.run_dir / 'metrics.jsonl').open('a') as f:
                        f.write(json.dumps(metric) + '\n')
                    print(json.dumps(metric), flush=True)
        if world > 1:
            dist.barrier()
        final_hash = hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
        if world > 1:
            hashes = [None] * world
            dist.all_gather_object(hashes, final_hash)
            if len(set(hashes)) != 1:
                raise ValueError('DDP model replicas diverged')
        if rank == 0:
            checkpoint = a.run_dir / 'checkpoint.pt'
            temp = a.run_dir / 'checkpoint.pt.partial'
            with temp.open('wb') as f:
                torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                scheduler=scheduler.state_dict(), completed_steps=a.steps,
                                data_cursor=cursor, config=signature,
                                recovery_support='data cursor only; no full DDP restore yet'), f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp, checkpoint)
            fsync_dir(a.run_dir)
            atomic_json(a.run_dir / 'summary.json', dict(manifest_id=dataset.manifest['manifest_id'],
                        world_size=world, steps=a.steps, parameter_count=sum(p.numel() for p in model.parameters()),
                        final_parameter_sha256=final_hash, replicas_identical=True, data_cursor=cursor,
                        final_validation_loss=log[-1]['validation_loss'],
                        elapsed_seconds=time.perf_counter() - started,
                        purpose='FineWeb data integration; not a realistic workload scaling result'))
        if world > 1:
            dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
