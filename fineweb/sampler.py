"""Arithmetic sequence assignment; prefetch never advances the consumed cursor."""


class GlobalBatchSampler:
    def __init__(self, sequences, local_batch, rank=0, world=1, start_batch=0, batches=100):
        if min(sequences, local_batch, world, batches) < 1 or not 0 <= rank < world or start_batch < 0:
            raise ValueError('Invalid sampler dimensions/cursor')
        self.sequences, self.local_batch = sequences, local_batch
        self.rank, self.world = rank, world
        self.start_batch, self.batches = start_batch, batches
        self.global_batch = local_batch * world
        self.batches_per_epoch = sequences // self.global_batch
        if not self.batches_per_epoch:
            raise ValueError('Corpus has fewer sequences than one global batch')

    @property
    def dropped_sequences_per_epoch(self):
        return self.sequences % self.global_batch

    def __len__(self):
        return self.batches

    def __iter__(self):
        for cursor in range(self.start_batch, self.start_batch + self.batches):
            epoch, batch = divmod(cursor, self.batches_per_epoch)
            first = batch * self.global_batch + self.rank * self.local_batch
            yield [(epoch, i) for i in range(first, first + self.local_batch)]

    def state(self, manifest_id, seq_length, consumed_batch, seed=42):
        return dict(manifest_id=manifest_id, seq_length=seq_length,
                    ordering_version='source-groups-v1',
                    seed=seed,
                    local_batch=self.local_batch, world_size=self.world,
                    next_global_batch=consumed_batch,
                    dropped_sequences_per_epoch=self.dropped_sequences_per_epoch)


def restore_sampler(dataset, state, local_batch, rank, world, batches):
    """Restore data position only; reject a changed corpus or stream layout."""
    expected = dict(manifest_id=dataset.manifest['manifest_id'], seq_length=dataset.seq_length,
                    seed=dataset.seed, ordering_version='source-groups-v1',
                    local_batch=local_batch, world_size=world)
    for key, value in expected.items():
        if state.get(key) != value:
            raise ValueError(f'Incompatible data cursor: {key}')
    return GlobalBatchSampler(len(dataset), local_batch, rank, world,
                              state['next_global_batch'], batches)
