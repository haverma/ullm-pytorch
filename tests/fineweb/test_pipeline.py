"""Meaningful data integrity, deterministic construction, and cursor tests."""
from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
import multiprocessing
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import tiktoken

from fineweb.dataset import TokenDataset, make_loader
from fineweb.manifest import atomic_json, build_spec, load
from fineweb.merge import merge
from fineweb.prepare import DOC_DTYPE, process_source, ShardWriter, split_digest
from fineweb.sampler import GlobalBatchSampler, restore_sampler
from fineweb.verify import verify
from fineweb.watch_verify import main as watch_verify


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = load('configs/fineweb/prepare.json')
        self.config.update(shard_tokens=43, validation_buckets=3000)
        # Identical text in two source files, null/empty text, literal special text, Unicode.
        texts = [f'Document {i}: hello world and café. ' * 5 for i in range(100)]
        self.texts = texts + [texts[0], '', None, 'literal <|endoftext|> ordinary text']
        sources = []
        for i in range(2):
            path = self.root / f'input-{i}.parquet'
            pq.write_table(pa.table({'text': self.texts}), path, row_group_size=17)
            sources.append(dict(path=path.name, bytes=path.stat().st_size))
        atomic_json(self.root / 'source.json', dict(repo='test', revision='fixture-v1', files=sources))
        self.spec = build_spec(self.root / 'source.json', self.config)

    def build(self, name='build', workers=1, batch_rows=13):
        output = self.root / name
        output.mkdir(exist_ok=True)
        atomic_json(output / 'build.json', self.spec)
        tasks = [(self.spec, str(self.root), str(output), i, batch_rows, 0) for i in range(2)]
        if workers == 1:
            for task in tasks:
                process_source(task)
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
                list(pool.map(process_source, tasks))
        return merge(output, require_complete=True)

    def test_deterministic_parallel_build_and_duplicate_membership(self):
        a = self.build()
        b = self.build('parallel', workers=2, batch_rows=9)
        self.assertEqual(load(a), load(b))
        result = verify(a)
        self.assertEqual(result['documents'], 204)
        digest = hashlib.sha256(self.texts[0].encode()).digest()
        memberships = []
        for record in load(a)['sources']:
            index = np.fromfile(a.parent.parent / record['document_index']['path'], dtype=DOC_DTYPE)
            memberships.extend(int(row['split']) for row in index if row['digest'].tobytes() == digest)
        self.assertEqual(len(memberships), 4)
        self.assertEqual(len(set(memberships)), 1)
        self.assertFalse(split_digest(digest, 0))
        self.assertTrue(split_digest(digest, 10000))

    def test_exact_document_tokens_eod_and_literal_special_text(self):
        path = self.build()
        tokenizer = tiktoken.get_encoding('gpt2')
        for record in load(path)['sources']:
            for name in ('train', 'val'):
                expected = []
                for text in self.texts:
                    if not text:
                        continue
                    is_val = split_digest(hashlib.sha256(text.encode()).digest(), 3000)
                    if is_val == (name == 'val'):
                        expected.extend(tokenizer.encode_ordinary(text) + [50256])
                shards = [s for s in record['shards'] if s['split'] == name]
                actual = np.concatenate([np.fromfile(path.parent.parent / s['path'], dtype='<u2') for s in shards])
                np.testing.assert_array_equal(actual, expected)

    def test_interrupted_unpublished_source_restarts_and_reuses_complete(self):
        output = self.root / 'interrupted'
        task = (self.spec, str(self.root), str(output), 0, 13, 0)
        with patch.object(ShardWriter, 'add', side_effect=RuntimeError('injected writer failure')):
            with self.assertRaisesRegex(RuntimeError, 'injected'):
                process_source(task)
        self.assertFalse((output / 'sources/source-00000').exists())
        self.assertTrue((output / 'work/source-00000.partial').exists())
        self.assertEqual(process_source(task)['status'], 'published')
        self.assertEqual(process_source(task)['status'], 'reused')
        shard = next((output / 'sources/source-00000').glob('train-*.bin'))
        with shard.open('r+b') as f:
            f.write(b'XX')
        with self.assertRaisesRegex(ValueError, 'integrity'):
            process_source(task)

    def test_cross_shard_shift_and_stride(self):
        path = self.build()
        dataset = TokenDataset(path, 37, split='val')
        expected = np.concatenate([np.fromfile(dataset.root / s['path'], dtype='<u2') for s in dataset.shards])
        for seq_id in range(min(20, len(dataset))):
            item = dataset[seq_id]
            np.testing.assert_array_equal(item['inputs'], expected[seq_id * 37:seq_id * 37 + 37])
            np.testing.assert_array_equal(item['targets'], expected[seq_id * 37 + 1:seq_id * 37 + 38])
        self.assertEqual(int(dataset[0]['targets'][-1]), int(dataset[1]['inputs'][0]))

    def test_training_shuffle_preserves_within_source_token_continuity(self):
        path = self.build()
        dataset = TokenDataset(path, 37)
        for epoch in range(3):
            order, _ = dataset.layout(epoch)
            for group in dataset.source_groups:
                positions = [order.index(index) for index in group]
                self.assertEqual(positions, list(range(positions[0], positions[0] + len(group))))
            # Only shuffled whole-source boundaries are new joins; each ends in EOD.
            for group in dataset.source_groups:
                last_shard = dataset.shards[group[-1]]
                tokens = np.fromfile(dataset.root / last_shard['path'], dtype='<u2')
                self.assertEqual(int(tokens[-1]), 50256)

    def test_16_rank_assignment_tail_epoch_and_cursor(self):
        world, batch, sequences = 16, 2, 101
        samplers = [GlobalBatchSampler(sequences, batch, rank, world, batches=8) for rank in range(world)]
        streams = [list(s) for s in samplers]
        for step in range(8):
            combined = [sample for rank in range(world) for sample in streams[rank][step]]
            epoch, local_step = divmod(step, 3)
            self.assertEqual(combined, [(epoch, i) for i in range(local_step * 32, (local_step + 1) * 32)])
            self.assertEqual(len(set(combined)), 32)
        self.assertEqual(samplers[0].dropped_sequences_per_epoch, 5)
        resumed = list(GlobalBatchSampler(sequences, batch, 7, world, start_batch=4, batches=4))
        self.assertEqual(resumed, streams[7][4:])

    def test_worker_prefetch_does_not_skip_consumed_data_on_restore(self):
        path = self.build()
        dataset = TokenDataset(path, 11)
        sampler = GlobalBatchSampler(len(dataset), 2, batches=10)
        iterator = iter(make_loader(dataset, sampler, workers=2, prefetch=3, pin_memory=False))
        first = [next(iterator)['sample_id'].tolist() for _ in range(3)]
        expected_next = next(iterator)
        state = sampler.state(dataset.manifest['manifest_id'], 11, 3, dataset.seed)
        restored = iter(make_loader(TokenDataset(path, 11), restore_sampler(dataset, state, 2, 0, 1, 1), workers=0, pin_memory=False))
        actual = next(restored)
        np.testing.assert_array_equal(actual['sample_id'], expected_next['sample_id'])
        np.testing.assert_array_equal(actual['inputs'], expected_next['inputs'])
        self.assertEqual(len(first), 3)
        for key in ('manifest_id', 'ordering_version', 'world_size', 'seed', 'seq_length', 'local_batch'):
            altered = dict(state, **{key: 'changed'})
            with self.assertRaisesRegex(ValueError, key):
                restore_sampler(dataset, altered, 2, 0, 1, 1)

    def test_manifest_tampering_rejected(self):
        path = self.build()
        value = copy.deepcopy(load(path))
        value['source_revision'] = 'changed'
        atomic_json(path, value)
        with self.assertRaisesRegex(ValueError, 'identity'):
            TokenDataset(path, 11)

    def test_late_snapshots_do_not_regress_verified_readiness(self):
        third = self.root / 'input-2.parquet'
        pq.write_table(pa.table({'text': self.texts}), third)
        sources = load(self.root / 'source.json')
        sources['files'].append(dict(path=third.name, bytes=third.stat().st_size))
        atomic_json(self.root / 'source.json', sources)
        spec = build_spec(self.root / 'source.json', self.config)
        output = self.root / 'late-snapshots'
        atomic_json(output / 'build.json', spec)
        process_source((spec, str(self.root), str(output), 0, 13, 0))
        first = merge(output)
        first.rename(first.with_name('zzz-smaller.json'))
        process_source((spec, str(self.root), str(output), 1, 13, 0))
        second = merge(output)
        expected = load(second)['manifest_id']
        second.rename(second.with_name('aaa-larger.json'))
        # Stop after one observation round; neither snapshot covers all 3 sources.
        with patch('sys.argv', ['watch_verify', '--root', str(output)]), \
             patch('fineweb.watch_verify.time.sleep', side_effect=RuntimeError('stop observation')):
            with self.assertRaisesRegex(RuntimeError, 'stop observation'):
                watch_verify()
        ready = load(output / 'status/replica-verified.json')
        self.assertEqual(ready['source_count'], 2)
        self.assertEqual(ready['manifest_id'], expected)


if __name__ == '__main__':
    unittest.main()
