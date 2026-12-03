"""One source file per task; bounded Arrow batches and deterministic publication."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import resource
import shutil
import time

import numpy as np
import pyarrow.parquet as pq
import tiktoken

from .manifest import atomic_json, build_spec, checksum, fsync_dir, identity, load, source_name, verify_record

# Raw digest, split (0=train,1=val), source row, split-local token offset, token length.
DOC_DTYPE = np.dtype([('digest', 'V32'), ('split', 'u1'), ('row', '<u8'),
                      ('offset', '<u8'), ('length', '<u8')])


def split_digest(digest, buckets):
    return int.from_bytes(digest[:8], 'big') % 10000 < buckets


class ShardWriter:
    def __init__(self, directory, split, limit, dtype):
        self.directory, self.split, self.limit = directory, split, limit
        self.dtype, self.stream = np.dtype(dtype), None
        self.count = self.total = 0
        self.files = []

    def add(self, tokens):
        if tokens and (min(tokens) < 0 or max(tokens) >= 50257):
            raise ValueError('Token outside GPT-2 vocabulary')
        values = np.asarray(tokens, dtype=self.dtype)
        start = 0
        while start < len(values):
            if self.stream is None:
                name = f'{self.split}-{len(self.files):05d}.bin'
                self.path = self.directory / name
                self.stream = self.path.open('xb')
                self.count = 0
            take = min(self.limit - self.count, len(values) - start)
            self.stream.write(values[start:start + take].tobytes())
            self.count += take
            self.total += take
            start += take
            if self.count == self.limit:
                self.close_shard()

    def close_shard(self):
        if self.stream is not None:
            self.stream.flush()
            os.fsync(self.stream.fileno())
            self.stream.close()
            self.files.append(dict(path=self.path.name, split=self.split, tokens=self.count,
                                   bytes=self.path.stat().st_size, sha256=checksum(self.path)))
            self.stream = None


def process_source(task):
    spec, source_root, output, index, batch_rows, max_records = task
    root, config = Path(output), spec['config']
    name = source_name(index)
    final = root / 'sources' / name
    lock = root / 'work' / f'{name}.lock'
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('w') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if final.exists():
            record = load(final / 'complete.json')
            if record['build_id'] != spec['build_id'] or record['source_index'] != index:
                raise ValueError('Existing source belongs to a different build')
            verify_record(root, record)
            return dict(source_index=index, status='reused', tokens=sum(s['tokens'] for s in record['shards']))
        temp = root / 'work' / f'{name}.partial'
        if temp.exists():
            shutil.rmtree(temp)  # Only this task's unpublished scratch directory.
        temp.mkdir()
        source = spec['sources'][index]
        path = Path(source_root) / source['path']
        if path.stat().st_size != source['bytes']:
            raise ValueError(f'Source size mismatch: {path}')
        before = resource.getrusage(resource.RUSAGE_SELF)
        started = time.perf_counter()
        source_hash = checksum(path)
        tokenizer = tiktoken.get_encoding('gpt2')
        writers = {s: ShardWriter(temp, s, config['shard_tokens'], config['dtype']) for s in ('train', 'val')}
        rows = skipped = accepted = 0
        counts = {'train': 0, 'val': 0}
        parquet = pq.ParquetFile(path)
        index_path = temp / 'documents.idx'
        with index_path.open('xb') as doc_index:
            for batch in parquet.iter_batches(batch_size=batch_rows, columns=['text'], use_threads=False):
                texts = batch.column(0).to_pylist()
                if max_records:
                    texts = texts[:max(0, max_records - rows)]
                valid = [(i, text) for i, text in enumerate(texts) if isinstance(text, str) and text]
                # Literal special-token strings in web text remain ordinary text.
                encoded = tokenizer.encode_ordinary_batch([text for _, text in valid], num_threads=1)
                for (offset, text), tokens in zip(valid, encoded):
                    digest = hashlib.sha256(text.encode('utf-8')).digest()
                    is_val = split_digest(digest, config['validation_buckets'])
                    split = 'val' if is_val else 'train'
                    tokens.append(config['eod_token'])
                    writer = writers[split]
                    rec = np.array([(np.void(digest), int(is_val), rows + offset,
                                     writer.total, len(tokens))], dtype=DOC_DTYPE)
                    doc_index.write(rec.tobytes())
                    writer.add(tokens)
                    counts[split] += 1
                accepted += len(valid)
                skipped += len(texts) - len(valid)
                rows += len(texts)
                if max_records and rows >= max_records:
                    break
            doc_index.flush()
            os.fsync(doc_index.fileno())
        for writer in writers.values():
            writer.close_shard()
        prefix = f'sources/{name}/'
        shards = [dict(s, path=prefix + s['path']) for split in ('train', 'val') for s in writers[split].files]
        record = dict(build_id=spec['build_id'], source_index=index, source=source,
                      source_sha256=source_hash, rows=rows, parquet_rows=parquet.metadata.num_rows,
                      skipped_empty_or_null=skipped, documents=accepted, split_documents=counts,
                      shards=shards, document_index=dict(path=prefix + 'documents.idx',
                          bytes=index_path.stat().st_size, sha256=checksum(index_path)))
        atomic_json(temp / 'complete.json', record)
        elapsed = time.perf_counter() - started
        after = resource.getrusage(resource.RUSAGE_SELF)
        io = Path('/proc/self/io').read_text() if Path('/proc/self/io').exists() else None
        atomic_json(temp / 'metrics.json', dict(seconds=elapsed,
                    tokens_per_second=sum(w.total for w in writers.values()) / elapsed,
                    cpu_seconds=(after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime),
                    process_peak_rss_KiB=after.ru_maxrss, process_io_cumulative=io,
                    pid=os.getpid(), pyarrow_version=__import__('pyarrow').__version__))
        final.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temp, final)
        fsync_dir(final.parent)
        return dict(source_index=index, status='published', seconds=elapsed,
                    documents=accepted, tokens=sum(w.total for w in writers.values()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-manifest', type=Path, required=True)
    p.add_argument('--source-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--config', type=Path, default=Path('configs/fineweb/prepare.json'))
    p.add_argument('--node-index', type=int, required=True)
    p.add_argument('--nodes', type=int, default=2)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--batch-rows', type=int, default=128)
    p.add_argument('--max-records-per-source', type=int, default=0, help='Implementation checks ONLY; creates a different build')
    p.add_argument('--source-limit', type=int, default=0)
    a = p.parse_args()
    if min(a.nodes, a.workers, a.batch_rows) < 1 or not 0 <= a.node_index < a.nodes:
        p.error('Invalid node assignment or concurrency')
    if min(a.max_records_per_source, a.source_limit) < 0:
        p.error('Limits cannot be negative')
    config = load(a.config)
    if config['tokenizer'] != 'gpt2' or config['tiktoken_version'] != tiktoken.__version__:
        raise ValueError('Tokenizer/version does not match config')
    if config['dtype'] != '<u2' or config['eod_token'] != 50256 or not config['cross_document_attention']:
        raise ValueError('Unsupported token representation or attention policy')
    if config['split_rule'] != 'sha256-raw-utf8-first8-big-mod10000-v1' or not 0 < config['validation_buckets'] < 10000 or config['shard_tokens'] < 2:
        raise ValueError('Invalid split/shard configuration')
    if a.max_records_per_source or a.source_limit:
        config = dict(config, implementation_check_limits=dict(records=a.max_records_per_source, sources=a.source_limit))
    spec = build_spec(a.source_manifest, config)
    a.output.mkdir(parents=True, exist_ok=True)
    build_path = a.output / 'build.json'
    if build_path.exists() and load(build_path) != spec:
        raise ValueError('Output already belongs to a different build')
    atomic_json(build_path, spec)
    indices = [i for i in range(len(spec['sources'])) if i % a.nodes == a.node_index]
    if a.source_limit:
        indices = [i for i in indices if i < a.source_limit]
    tasks = [(spec, str(a.source_root), str(a.output), i, a.batch_rows, a.max_records_per_source) for i in indices]
    print(json.dumps(dict(event='assignment', build_id=spec['build_id'], node=a.node_index, sources=indices, workers=a.workers)), flush=True)
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for result in pool.map(process_source, tasks, chunksize=1):
            print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
