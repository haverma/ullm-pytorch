# FineWeb: from Parquet documents to distributed training batches

For a new chat or the next phase, start with the
[project handoff](../docs/fineweb/HANDOFF.md).

This is the separate Exercise 1 input pipeline. `data.py`, `train.py`, and
`train_ddp.py` retain their Tiny Shakespeare behavior. The shared Transformer
is still `model.py`. FineWeb enters through `python -m fineweb.train`.

**Scope:** data preparation, tokenization and input-pipeline validation. The
trainer commands and short runs here are integration smoke tests. A sustained
FineWeb model-training run, its recipe and quality/performance evaluation are
outside this phase and will be documented separately if undertaken.

For the implementation and execution account, read the
[step-by-step walkthrough](../docs/fineweb/README.md). For measurements and
limitations, read the [recorded findings](../findings/fineweb-exercise-1/README.md).

## Conceptual breakdown

```text
pinned list of 150 downloaded Parquet files
       | sorted list; source index modulo 2 determines owner
       +---------------------+----------------------+
       | node A: even indices| node B: odd indices  |
       | bounded Arrow reads| bounded Arrow reads  |
       | document hash split| document hash split  |
       | GPT-2 BPE + EOD     | GPT-2 BPE + EOD      |
       +---------------------+----------------------+
                  complete source directories
                              |
             canonical immutable manifest + SHA-256 checks
                              |
              identical token shards on both local NVMes
                              |
             logical token stream -> sequence positions
                              |
             disjoint global batches -> rank -> loader workers
                              |
                pinned CPU tensors -> GPU -> model
```

### 1. A document is the unit of splitting

The Parquet `text` column contains documents, not token IDs or training batches.
`prepare.py` reads 128 rows at a time, selects only `text`, and sends separate
source files to a bounded process pool. At most the active batches/documents and
small output buffers are held by each worker; the corpus is never materialized
as a Python list. A very large individual document still requires memory for
that document. Workers use `spawn` and one tokenizer thread each.

For every nonempty document, hash the exact UTF-8 text with SHA-256. Interpret
the first eight digest bytes as a big-endian integer and take modulo 10,000.
Buckets 0–99 go to validation; the rest go to training. This is approximately
1% of **documents**, not a promise of exactly 1% of tokens. No text normalization
is applied. Null/empty documents are counted and skipped.

Splitting happens before packing. Identical text has the same hash and therefore
the same membership even across source files and nodes. Documents are **not
deduplicated**; exact copies within one split remain. Near-duplicate documents
can cross splits. This pipeline does not claim to eliminate that leakage.

### 2. Text becomes a token stream, then shards

Keep the existing GPT-2 BPE tokenizer, vocabulary size 50,257. Use
`encode_ordinary_batch` so literal special-token spellings inside web text are
encoded as text. Append token 50,256 explicitly at each document's end.

Concatenate documents separately for train and validation. Store IDs as
little-endian unsigned 16-bit integers: every GPT-2 ID fits, and storage is two
bytes per token. Convert IDs to int64 only for a requested training batch.
The configured shard cap is 32 million tokens (64 MB); final shards may be shorter.
Shards are storage units, not GPU microbatches or attention heads.

Each source also writes `documents.idx`, a packed 57-byte record per retained
document: SHA-256 digest (32 bytes), split (1), source row (8), split-local token
offset (8), and token length including EOD (8). This supports document membership
and token-accounting audits without retaining another text copy.

**Attention policy:** packed sequences may attend across document boundaries.
The existing model uses a causal mask over the sequence. EOD is a learned token,
not an attention mask. Isolating documents would require different masking/model
support and a new recorded policy; it is intentionally not implied here.

### 3. Publication is the boundary between work and usable data

Workers write under `work/source-NNNNN.partial/`. Shards and metadata are flushed
and fsynced. Only after that source is complete is the directory atomically
renamed into `sources/source-NNNNN/`. Neither training manifests nor replication
read the work directory. A task lock prevents two workers publishing one source.

On restart, valid completed source outputs are checksum-verified and reused.
An interrupted source's unpublished scratch directory is rebuilt. Recovery is
at **source-file granularity**, not the last token or shard. A complete but
corrupt source fails verification rather than being silently accepted.

The build ID hashes the pinned source list, revision, and semantic configuration.
Source records contain a SHA-256 of the actual Parquet file, document counts,
token counts, and artifact checksums. The name `100BT` does not determine our
token count; the final manifest does.

### 4. Both nodes prepare, then both nodes can read the same dataset

Node A owns even source indices; node B owns odd indices. Worker count and task
completion order do not change the output names, tokens, or manifest ordering.
`replicate.py` pulls completed outputs into A, verifies them, pushes the union
to B, and only then copies the new manifest to B. Transfer uses rsync temporary
files and no deletion/in-place rewriting. A temporary SSH key is restricted to
rsync within the build directory and to the source node. Completion removes the
key and its authorization. A failed campaign may require explicit cleanup.

`watch_verify.py` independently verifies newly mirrored checksums and document
split/index accounting before recording local readiness. Each snapshot is an
immutable JSON file named by its content hash. Absolute machine paths, timestamps,
and performance metrics are excluded from canonical dataset identity.

An intermediate snapshot can contain completed sources while preparation
continues. Missing source indices are explicit. Training pins one snapshot; it
does not hot-add shards. A new snapshot changes dataset identity and cannot be
silently substituted when restoring a consumed-data cursor.

### 5. Sequences are positions in a logical token stream

`dataset.py` treats a split's shards as one logical stream. It stores a cumulative
shard-length index and opens at most 16 memmaps per dataset process. Training
shuffles **source groups** deterministically with `seed + epoch`, retaining shard
order within each source; it does not build a random permutation of billions of
token offsets. This preserves a document that spans physical shards. Joining
source groups joins an EOD to the start of a document. Validation order is fixed.

For context length `T`, sequence `i` reads tokens `[i*T : i*T+T+1]`:

```text
tokens:   a b c d e f g
T = 3
sample 0: x=[a b c]  y=[b c d]
sample 1: x=[d e f]  y=[e f g]
```

The shared boundary token provides context; target positions do not repeat
between adjacent sequences. Reads can cross physical shard boundaries. Unlike
the legacy one-token sliding window, the stride is `T`.

For `N` tokens there are `floor((N-1)/T)` complete sequences. The remaining
incomplete token tail is reported. To keep equal batch counts on all ranks,
each epoch also drops fewer than one global batch of complete sequences. That
policy is explicit; an audit must not label the declared tail as accidental loss.

### 6. Global ranks own different sequence positions

`sampler.py` constructs a global microbatch of `local_batch * world_size`
sequences by arithmetic. Rank `r` receives its contiguous `local_batch` slice.
The PyTorch map-style loader dispatches those indices to its workers; workers
do not independently walk the corpus. No full-corpus index shuffle is allocated.

The dataset is mirrored for locality, while sequence assignment is global.
Having the same files on every GPU host does not mean every rank reads the same
training examples. Distinct sequence positions can still contain duplicate text
already present in the source corpus.

### 7. Consumed data is different from prefetched data

Workers can read several batches ahead. Those reads are not training progress.
The trainer advances `next_global_batch` only after the corresponding optimizer
update succeeds. Reconstructing a sampler from that cursor replays prefetched
but unconsumed batches instead of skipping them.

The cursor records the manifest ID, ordering version, context length, seed, local batch, world size,
and next global batch. The trainer saves model/optimizer/scheduler state and the
cursor atomically at completion, but **does not yet implement full distributed
checkpoint restore**, per-rank RNG recovery, or elastic world-size changes.
Those belong to Exercise 5; data-cursor reconstruction is tested here.

## Modules and measurements

| Module | Responsibility |
|---|---|
| `prepare.py` | Parquet batches, split/tokenization, source-atomic publication |
| `manifest.py` | Portable identities, checksums, atomic JSON writes |
| `merge.py` | Canonical snapshots with explicit source coverage |
| `replicate.py`, `watch_verify.py` | Direct mirroring and independent local integrity checks |
| `dataset.py`, `sampler.py` | Memmaps, target shifts, rank/worker assignment, cursor arithmetic |
| `verify.py` | SHA-256, stable split, document offsets, token accounting |
| `monitor.py` | Preparation process-tree CPU/RAM and node disk counters |
| `benchmark_input.py` | Actual GPU input path, per-batch ID/shift audit, loader wait and CUDA-event H2D timing |
| `train.py` | FineWeb integration into the shared Transformer, single process or DDP |
| `status.py`, `collect_build.py`, `analyze.py` | Live coverage, final build evidence/far-position probes, per-rank measurement summaries |

Preparation metrics live beside completed sources in `metrics.json` and under
`status/node-*-resources.jsonl`. Publication counters advance in source-sized
steps; per-source elapsed/CPU/token counts are better throughput evidence.
Node-wide disk/CPU counters include concurrent preparation and replication.
Process-tree RSS sums can count shared pages more than once.

Input benchmarks report per-rank loader wait, CUDA-event transfer time,
host-process RSS, prefetch settings, CPU affinity, and node disk/CPU deltas.
Pinned memory means page-locked host buffers for transfers; it does not bind
loader workers to a CPU or NUMA node. The launcher records current GPU/NIC/CPU
topology; affinity optimization is a later measured change.
`warm` performs an untimed read pass first. `advise-cold` requests
`POSIX_FADV_DONTNEED` before the measured pass; this is advisory, not a guarantee
of a cold device read. Physical disk-read counters must support any cold-storage
claim. Node counters from different ranks overlap and must not be summed.
These synchronized input-only timings are not end-to-end training throughput.

## Environment and commands

Use the existing pinned Torch 2.11/CUDA environment with the extra dependencies
in `fineweb/requirements.txt`. On the B200 nodes an isolated NVMe venv at
`/mnt/ullm-data/cache/fineweb-venv` uses a `.pth` link to the existing training
venv's packages and adds Arrow/psutil without changing that training venv. It
therefore depends on the original venv remaining present. Tokenizer tables and
temporary files also reside on NVMe. No Torch upgrade is required.

From the repository root on each node:

```bash
source ~/.config/ullm/storage-env.sh
export TIKTOKEN_CACHE_DIR=/mnt/ullm-data/cache/tiktoken
PY=/mnt/ullm-data/cache/fineweb-venv/bin/python

# Implementation tests, including interruption/corruption and worker prefetch.
"$PY" -m unittest discover -s tests/fineweb -v

# Long-running preparation: node A uses 0, node B uses 1.
bash fineweb/run_prepare.sh 0 /mnt/ullm-data/tokenized/fineweb/gpt2-v1

# A manifest includes complete sources only; require all 150 at final publication.
"$PY" -m fineweb.merge --root /mnt/ullm-data/tokenized/fineweb/gpt2-v1
"$PY" -m fineweb.verify --manifest /path/to/manifests/HASH.json

# The existing torchrun rendezvous/network settings are supplied by the launcher.
"$PY" -m torch.distributed.run --standalone --nproc_per_node=8 \
  -m fineweb.benchmark_input --manifest /path/to/manifests/HASH.json \
  --output /mnt/ullm-data/checks/fineweb-input/example --cache-mode warm

# Explicitly bounded integration check, not the Exercise 2 performance workload.
"$PY" -m fineweb.train --manifest /path/to/manifests/HASH.json \
  --run-dir /mnt/ullm-data/checks/fineweb-train/example --steps 20
```

Use the **same manifest hash** on both nodes for a multi-node launch. Match
world size, local batch, sequence length, and seed across ranks. Both input
benchmark and trainer check rank agreement on dataset identity.

## Acceptance checks

Tests exercise deterministic output under different batching/parallelism,
whole-document split accounting, literal EOD strings, cross-shard target shifts,
unpublished interrupted writes, corruption rejection, manifest tampering,
16-rank assignment, epoch tails, and prefetched-but-unconsumed cursor restore.
The few-record real-Parquet check is an implementation check, not a new training
dataset milestone. Corpus preparation runs over all 150 files afterward.

See [recorded execution and findings](../findings/fineweb-exercise-1/README.md)
for what actually ran, completed checks, and measurement limitations.
