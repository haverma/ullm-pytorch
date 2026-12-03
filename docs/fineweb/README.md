# FineWeb data preparation, tokenization and input validation: step by step

**Continuing in a new chat? Start with the [project handoff](HANDOFF.md).** It
records dataset/environment details, current code limits and proposed next steps.

This is the repository version of the answer to **“details of everything you did
stepwise.”** It describes the implementation and B200 runs recorded on
November 26, 2026; this walkthrough was added on December 3. The measurements
below are historical results, not new runs performed while writing this page.

## Scope of this page

**These steps cover preparing and validating the FineWeb data pipeline.** They
include document splitting, tokenization, shard creation, replication and
verification, distributed batch loading, and input-path measurements.

The result was a complete, verified input pipeline on two B200 nodes. The short
single-GPU and 16-GPU checks below performed a few optimizer updates only to
verify that the prepared data feeds the trainer correctly. They are smoke tests,
not a sustained model-training experiment; the final distributed check ran
four updates and consumed 16,384 training token positions.

**A full FineWeb training run, training recipe, convergence/quality evaluation
and model-training performance study are outside this page's scope.** Any such
work will be documented separately if undertaken. Preparing the entire corpus
does not mean a model was trained on the entire corpus.

For the design, read the [FineWeb conceptual README](../../fineweb/README.md).
For the measured evidence, read the [findings](../../findings/fineweb-exercise-1/README.md).
The [command reference](../../findings/fineweb-exercise-1/commands.md) maps the
commands to their purpose. Return to the [main README](../../README.md).

## 1. Inspected the existing project and both nodes

Checked the existing tokenizer, dataset, model and training entry points before
adding a new data path. The project already used GPT-2 BPE; this phase did not
replace a character tokenizer. The legacy overlapping sequence windows and
full index shuffle were unsuitable for a corpus this large.

Each node exposed eight B200 GPUs, 256 logical CPUs and about 4 TiB RAM. The
150 FineWeb 100BT Parquet files were already downloaded onto the prepared NVMe
filesystem on each node. Downloading and preparing that filesystem were earlier
phases; this phase started with those files available. GPU availability and
topology were checked before the bounded GPU tests.

The input inventory pinned dataset revision
`9bb295ddab0e05d785b879661af7260fed5140fc`, containing
302,553,442,153 Parquet bytes per node. Pinning an inventory makes it possible
to tell whether later runs used the same input.

## 2. Added a separate FineWeb implementation

Created the [fineweb package](../../fineweb/README.md),
[configuration](../../configs/fineweb/prepare.json),
[tests](../../tests/fineweb/test_pipeline.py) and
[findings directory](../../findings/fineweb-exercise-1/README.md).

| Files | What was added |
|---|---|
| `prepare.py`, `manifest.py`, `merge.py` | Document processing, integrity metadata and immutable dataset snapshots |
| `replicate.py`, `watch_verify.py`, `verify.py` | Direct node-to-node mirroring and independent artifact verification |
| `dataset.py`, `sampler.py` | Memory-mapped sequences, distributed batch assignment and consumed-data cursor |
| `train.py` | Separate single-GPU/DDP integration entry point using the existing model |
| `monitor.py`, `status.py`, `collect_build.py` | Resource sampling, progress and final build evidence |
| `benchmark_input.py`, `launch_input_checks.py`, `analyze.py` | Two-node input checks, orchestration and measurement summaries |

The original `data.py`, `train.py`, `train_ddp.py` and shared `model.py` were not
changed by this phase. FineWeb uses `python -m fineweb.train`.

## 3. Created an isolated environment on NVMe

Created `/mnt/ullm-data/cache/fineweb-venv` on each node, connected it through a
`.pth` file to the existing pinned training environment, and installed
`pyarrow==23.0.0` and `psutil==7.2.2` from
[requirements.txt](../../fineweb/requirements.txt).

This retained Torch 2.11.0+cu128, tiktoken 0.14.0 and NumPy 2.5.4 without
upgrading the original training environment. The new environment depends on that
original environment remaining present. Dataset caches, tokenizer tables and
temporary files were directed to NVMe. Imports/dependencies were checked before
processing real input.

## 4. Defined train/validation membership per document

For every nonempty `text` value:

1. Encode the exact text as UTF-8, without normalization.
2. Compute SHA-256.
3. Interpret the first eight digest bytes as a big-endian integer, modulo 10,000.
4. Assign buckets 0–99 to validation and the remaining buckets to training.

This gives approximately 1% validation **documents**, with membership independent
of worker count, input batching or node. Exact duplicate text always goes into
the same split. It is not deduplication: copies remain, and near-duplicate
documents can still cross splits. Null/empty documents are counted and skipped.

## 5. Implemented bounded, parallel tokenization

[prepare.py](../../fineweb/prepare.py) reads only the Parquet `text` column in
128-row Arrow batches. Separate source files are processed by a bounded pool
using the `spawn` multiprocessing method, with one tokenizer thread per worker.
The corpus is never loaded into one Python list. Individual unusually large
documents can still increase a worker's memory use.

Each document is encoded with GPT-2 `encode_ordinary_batch`, then token 50,256
is appended as end-of-document (EOD). Literal special-token spellings inside web
text are encoded as ordinary text; EOD is added explicitly by the pipeline.

## 6. Made document-boundary behavior explicit

Training and validation have separate packed token streams. The existing causal
attention mask permits a token to attend to earlier documents within the same
sequence. EOD marks a boundary in the token stream; it does not create an
attention barrier. Document-isolated attention was not implemented in this phase.

## 7. Added compact shards and a document audit index

GPT-2's 50,257 token IDs fit in little-endian `uint16`, so stored tokens use two
bytes each. Shards are capped at 32 million tokens, or 64 MB; final shards may
be shorter. IDs are converted to `int64` when a training batch is requested.
A shard is a storage unit, not a GPU microbatch.

Each retained document also gets a packed 57-byte `documents.idx` record:

| Field | Bytes | Purpose |
|---|---:|---|
| SHA-256 digest | 32 | Recheck stable split membership |
| Split | 1 | Training or validation |
| Source row | 8 | Trace the document to its input row |
| Split-local token offset | 8 | Locate its packed tokens |
| Token length, including EOD | 8 | Audit coverage and token accounting |

## 8. Made publication and preparation restartable

A worker writes into `work/source-NNNNN.partial/`, flushes/fsyncs artifacts and
metadata, and atomically renames the completed directory into `sources/`.
Manifests and replication consume only published sources.

On restart, verified completed sources are reused. An interrupted source is
rebuilt from its beginning. A published source with a checksum mismatch is
rejected rather than silently reused. This is source-file recovery, not
resumption from the last token written.

## 9. Tested correctness and deliberately injected failures

The final [nine-test suite](../../tests/fineweb/test_pipeline.py) passed on both
nodes. Several behaviors are checked within one test:

| Test | What it exercised |
|---|---|
| Deterministic parallel build | Different batch sizes/worker counts produce the same manifest; duplicate text has stable membership |
| Exact document tokens | GPT-2 token IDs, explicit EOD, Unicode and literal special-token text |
| Interrupted source/retry | Patch `ShardWriter.add` to raise `RuntimeError('injected writer failure')`; verify no partial source is published, then retry and reuse completed output; overwrite the first two bytes of a completed shard with `b'XX'` and require a `ValueError` reporting an integrity failure |
| Cross-shard sequence reads | Correct input/target shift and sequence stride when reads cross physical shards |
| Source-group shuffle | Preserve within-source token continuity when training order changes |
| 16-rank assignment | Disjoint sequence IDs, epoch transitions, declared tails and cursor compatibility |
| Worker prefetch/restore | Prefetched but unconsumed batches are replayed after cursor reconstruction |
| Manifest tampering | Modified snapshot contents fail identity checks |
| Late snapshot arrival | Readiness does not regress because hash filenames sort differently |

An initial multiprocessing/fork warning was addressed by using `spawn` for the
source worker pool. These injected failures test the data pipeline; they are
separate from the earlier single-GPU CUDA debugging experiments.

The command used on each node was:

```bash
/mnt/ullm-data/cache/fineweb-venv/bin/python -m unittest discover -s tests/fineweb -v
```

## 10. Checked the implementation against a small real-Parquet input

Processed the first 2,000 documents from each of two source files into a
separate implementation-check build: **4,000 documents and 2,776,259 GPT-2
tokens**. Verified checksums, document split decisions and token/index accounting.

The resulting manifest was
`7f5945404f1b45cc84eab570f1996fa660af3bc4ba3d1f8985335c2d73e112c5`.
This small build made it possible to debug the complete path before preparing
all 150 sources.

## 11. Prepared the full corpus across the two nodes

Sorted the source inventory and assigned even source indices to node A and odd
indices to node B: 75 files per node, 32 source workers per node, 128-row batches.
[run_prepare.sh](../../fineweb/run_prepare.sh) records progress, resources and
the preparation exit status.

```bash
# Node A; use 1 instead of 0 on node B.
bash fineweb/run_prepare.sh 0 /mnt/ullm-data/tokenized/fineweb/gpt2-v1
```

| Recorded preparation result | Node A | Node B |
|---|---:|---:|
| Wall time, including monitor shutdown | 995.29 s | 995.34 s |
| Own-source token throughput | 51.67M tokens/s | 51.64M tokens/s |
| Source-worker CPU time | 24,765.74 s | 24,796.56 s |
| Peak sampled process-tree RSS | 4.99 GB | 5.01 GB |

Input Parquet files were largely cached in RAM. These numbers include
tokenization, hashing and publication; they are not cold-NVMe bandwidth or a
worker-count optimization study. Corpus readiness also required mirroring and
verification afterward. Both preparation jobs exited successfully.

## 12. Mirrored and independently verified the complete build

The coordinator on A pulled completed B sources, verified them, formed the
canonical union and pushed artifacts/manifests to B. B independently verified
the mirrored checksums and document index/split accounting. A temporary SSH key
was restricted to rsync within the build directory and to the originating node.

Both nodes verified the same complete 150-source manifest:
`9b08e06a77f65a9601778c34d44ba62386b79c23ba99a095eb9bcbc3567e90f8`.
Intermediate immutable manifests remain separate and explicitly incomplete.

| Final artifact count on each node | Value |
|---|---:|
| Retained documents | 147,639,585 |
| Training tokens | 101,806,196,600 |
| Validation tokens | 1,027,063,162 |
| Total tokens, including EOD | 102,833,259,762 |
| Token shards | 3,395 |
| Token bytes | 205,666,519,524 |
| Document-index bytes | 8,415,456,345 |

The advertised “100BT” name does not determine the exact token count under our
tokenizer/EOD policy. Approximately 3.26 TB remained free on each data filesystem
at completion. Far-position reads passed in both splits, including the last
complete sequence and training offsets beyond 32-bit range. Counts and
verification results are recorded in
[build-results.json](../../findings/fineweb-exercise-1/build-results.json).

## 13. Implemented scalable sequence loading and rank assignment

[dataset.py](../../fineweb/dataset.py) exposes shards as one logical token
stream, uses a cumulative length index, and caches at most 16 open memmaps per
dataset process. It avoids constructing a full list of sequence offsets.

For context length `T`, sample `i` reads `T+1` tokens starting at `i*T`. For example:

```text
stream:   a b c d e f g
T = 3
sample 0: inputs [a b c] -> targets [b c d]
sample 1: inputs [d e f] -> targets [e f g]
```

Targets do not repeat between adjacent samples. Reads can cross shards. The
final `source-groups-v1` ordering shuffles whole source groups with `seed + epoch`
while preserving shard order within each source. This preserves documents
that span shards; validation order stays fixed.

[sampler.py](../../fineweb/sampler.py) constructs each global batch by arithmetic
and gives each rank a different contiguous slice. Loader workers fetch the IDs
assigned to them. Identical files on both nodes provide local reads; they do not
cause ranks to train on identical sequence IDs. Incomplete token tails and
fewer than one global batch of leftover sequences per epoch are explicitly
reported/dropped to keep rank step counts equal.

## 14. Tracked consumed data separately from worker prefetch

The cursor advances only after a successful optimizer update. It records the
manifest, ordering version, sequence length, seed, local batch, world size and
next global batch. Reconstructing the sampler replays prefetched but unconsumed
work; incompatible cursor settings are rejected.

The trainer atomically saves model, optimizer, scheduler and data cursor at
completion. Full distributed checkpoint loading, per-rank RNG recovery and
elastic world-size changes were not implemented. The tested guarantee here is
data-cursor reconstruction, not complete training recovery.

## 15. Validated trainer integration with short smoke tests

Used the shared Transformer with the separate FineWeb trainer solely to check
data integration. These runs are included as pipeline acceptance evidence,
not as instructions or results for a full training experiment:

| Check | Input | GPUs / updates | Model and batch | Result |
|---|---|---|---|---|
| Initial single-GPU | Small implementation build | 1 / 8 | Width 192, six layers, context 128, batch 2, BF16 | Training loss 10.834 to 10.476; final validation 10.491 |
| Initial distributed | Small implementation build | 16 / 4 | Width 96, two layers, four heads, context 128, local batch 2/global 32, BF16 | Training loss 10.841 to 10.724; final validation 10.708; identical replicas |
| Final distributed | Complete corpus, final ordering | 16 / 4 | Same small distributed configuration; 5,060,832 parameters | Final validation 10.70723; identical replicas; consumed cursor at batch 4 |

The final run consumed only `4 * 32 * 128 = 16,384` training token positions.
It proves that the complete corpus can feed the distributed trainer. It does
not establish language quality, convergence or realistic model scaling.
See [integration-final.json](../../findings/fineweb-exercise-1/integration-final.json).

## 16. Measured the actual GPU input path on all 16 ranks

The first short input check used a 64-source snapshot while preparation was
still running and used an earlier shard-ordering prototype. Its evidence is
retained as
[input-concurrent-prototype.json](../../findings/fineweb-exercise-1/input-concurrent-prototype.json).
It is not a controlled before/after comparison with the final run.

After preparation and mirroring finished, repeated the check on the complete
corpus with final source-group ordering:

- Two nodes, eight ranks per node.
- Context 2,048, local batch 32, global batch 512.
- Two loader workers per rank, prefetch factor two, pinned host buffers.
- Eight warmup batches and 512 measured batches per phase, totaling
  536,870,912 measured token positions per phase.
- Checked assigned IDs and shifted targets for every batch on every rank.

The launcher invocation for those final input settings is below. `SSH_A`,
`SSH_B`, `MANIFEST` and `LOCAL_RUN` are runtime values; `MANIFEST` must name the
same complete snapshot on both nodes. Use a fresh tag for each launch.

```bash
python3 -m fineweb.launch_input_checks \
  --node-a "$SSH_A" --node-b "$SSH_B" --manifest "$MANIFEST" \
  --output "$LOCAL_RUN" --tag fineweb-input-final \
  --batches 512 --local-batch 32 --workers 2 --prefetch 2
```

| Final input metric | Advisory eviction | Warm pass |
|---|---:|---:|
| Median loader wait | 1.160 ms | 1.093 ms |
| p95 loader wait | 2.344 ms | 1.498 ms |
| Median host-to-GPU transfer, CUDA events | 0.101 ms | 0.100 ms |
| p95 host-to-GPU transfer | 0.220 ms | 0.219 ms |
| Physical disk reads on each node | 1,092,194,304 bytes | 0 |

`advise-cold` requests `POSIX_FADV_DONTNEED`; it cannot guarantee cold storage.
The disk counters support actual reads in that pass and cached reads in the
warm pass. Node-wide counters overlap rank intervals and must not be summed
across ranks. These are input-only measurements using CUDA-event transfer timing,
not a PyTorch profiler trace or end-to-end model training throughput. This window
does not scan the whole corpus.

Topology and CPU affinity were recorded: GPUs 0–3 were near NUMA node 0 and
GPUs 4–7 near NUMA node 1, with NV18 links between GPUs. Worker affinity was
not optimized. Pinned memory means page-locked transfer buffers, not NUMA binding.
See [input-final.json](../../findings/fineweb-exercise-1/input-final.json).

## 17. Cleaned up and saved the execution evidence

Removed temporary peer firewall rules used by the distributed checks and
verified original rule contents on both nodes. The initial cleanup checker
falsely flagged changing OUTPUT traffic counters; it was corrected to ignore
counters/timestamps and attempt cleanup on both nodes before reporting errors.
Confirmed removal of the temporary mirroring private key and authorization.

The implementation was synced to both nodes, legacy training files remained
unchanged, and GPUs were idle when the November 26 checks ended. These statements
describe that execution, not current node accessibility or GPU utilization.

Raw logs and binary integration artifacts were retained under ignored
`runs/fineweb-exercise-1-2026-11-26/` locally and
`/mnt/ullm-data/checks/fineweb-exercise-1/` on the nodes. The committed
[findings](../../findings/fineweb-exercise-1/README.md),
[command reference](../../findings/fineweb-exercise-1/commands.md) and JSON summaries
provide the compact reviewable record; the corpus and raw run artifacts are not
committed. Node addresses are omitted from the published report.

[metadata.json](../../findings/fineweb-exercise-1/metadata.json) records the
execution's source fingerprints and Git base. Those hashes describe the files
at execution time; documentation edits and the later publishing commit do not
rewrite that historical provenance.

This page ends at corpus preparation and input-pipeline acceptance. Sustained
model training/scaling, full distributed checkpoint recovery and any
scheduler/Slurm integration are separate work; training configuration, results
and quality evaluation will belong in separate documentation if undertaken.
