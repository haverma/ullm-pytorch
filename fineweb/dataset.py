"""Read a logical token stream across shards, with bounded open memmaps."""
from bisect import bisect_right
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .manifest import read_snapshot


class TokenDataset(Dataset):
    def __init__(self, manifest, seq_length, split='train', seed=42):
        self.manifest_path = Path(manifest)
        self.root = self.manifest_path.parent.parent
        self.manifest = read_snapshot(manifest)
        self.seq_length, self.split, self.seed = seq_length, split, seed
        if seq_length < 1 or split not in ('train', 'val'):
            raise ValueError('Invalid sequence length/split')
        self.shards, self.source_groups = [], []
        for record in self.manifest['sources']:
            first = len(self.shards)
            self.shards.extend(s for s in record['shards'] if s['split'] == split)
            if len(self.shards) > first:
                self.source_groups.append(list(range(first, len(self.shards))))
        self.tokens = sum(s['tokens'] for s in self.shards)
        self.sequences = max(0, (self.tokens - 1) // seq_length)
        if not self.sequences:
            raise ValueError(f'Not enough {split} tokens for sequence length {seq_length}')
        self.maps = OrderedDict()

    def __len__(self):
        return self.sequences

    @lru_cache(maxsize=2)
    def layout(self, epoch):
        groups = list(self.source_groups)
        if self.split == 'train':
            random.Random(self.seed + epoch).shuffle(groups)
        # Keep shards within each source in order: boundaries then either preserve
        # original continuity or join an EOD to the start of a whole document.
        order = [index for group in groups for index in group]
        ends, count = [], 0
        for i in order:
            count += self.shards[i]['tokens']
            ends.append(count)
        return order, ends

    def token_slice(self, start, count, epoch=0):
        if start < 0 or count < 0 or start + count > self.tokens:
            raise IndexError('Token slice outside corpus')
        order, ends = self.layout(epoch)
        result = np.empty(count, dtype=np.int64)
        written = 0
        while written < count:
            slot = bisect_right(ends, start)
            shard_index = order[slot]
            shard = self.shards[shard_index]
            if shard_index not in self.maps:
                path = self.root / shard['path']
                if path.stat().st_size != shard['tokens'] * 2:
                    raise ValueError(f'Shard size mismatch: {path}')
                self.maps[shard_index] = np.memmap(path, dtype='<u2', mode='r')
            self.maps.move_to_end(shard_index)
            values = self.maps[shard_index]
            offset = start - (ends[slot - 1] if slot else 0)
            take = min(count - written, len(values) - offset)
            result[written:written + take] = values[offset:offset + take]
            written += take
            start += take
            if len(self.maps) > 16:
                self.maps.popitem(last=False)
        return result

    def __getitem__(self, key):
        epoch, seq_id = key if isinstance(key, tuple) else (0, key)
        if not 0 <= seq_id < self.sequences:
            raise IndexError(seq_id)
        values = self.token_slice(seq_id * self.seq_length, self.seq_length + 1, epoch)
        return dict(inputs=torch.from_numpy(values[:-1].copy()),
                    targets=torch.from_numpy(values[1:].copy()),
                    sample_id=torch.tensor([epoch, seq_id], dtype=torch.int64))


def make_loader(dataset, sampler, workers=2, prefetch=2, pin_memory=True):
    return DataLoader(dataset, batch_sampler=sampler, num_workers=workers,
                      pin_memory=pin_memory,
                      **(dict(prefetch_factor=prefetch, persistent_workers=True,
                              multiprocessing_context='spawn') if workers else {}))
