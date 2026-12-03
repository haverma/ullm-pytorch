# FineWeb Exercise 1 — data preparation and input-validation findings

**Scope:** corpus preprocessing, tokenization, replication, verification and
input-pipeline validation. The short trainer runs below are integration smoke
tests, not a sustained FineWeb model-training experiment. Any full training
recipe, convergence/quality evaluation and training-performance results belong
in separate documentation if that work is undertaken.

Implementation date: November 26, 2026, Pacific time. Code and conceptual
explanation: [fineweb/README.md](../../fineweb/README.md).
For the full implementation and execution sequence, see the
[step-by-step walkthrough](../../docs/fineweb/README.md).

## What changed

Added an independent FineWeb package and configuration. The original Tiny
Shakespeare data/training modules and shared model implementation were not
modified. The new entry point supports both one process and torchrun/DDP.
This is corpus-input integration, not the realistic-model scaling study.

The source is the existing 150-file FineWeb 100BT download, revision
`9bb295ddab0e05d785b879661af7260fed5140fc` (302,553,442,153 Parquet bytes per node).
The full build ID is
`031930815222483d979894a6dfcc396ec4efdbd495a9d9fc00351966dbd30a65`.

**Completed:** both nodes independently verified the same full 150-source
manifest:
`9b08e06a77f65a9601778c34d44ba62386b79c23ba99a095eb9bcbc3567e90f8`.

| Corpus result | Actual value on each node |
|---|---:|
| Retained documents | 147,639,585 |
| Empty/null documents skipped | 0 |
| Training tokens | 101,806,196,600 |
| Validation tokens | 1,027,063,162 |
| Total GPT-2 tokens, including EOD | 102,833,259,762 |
| Token shards | 3,395 |
| Token bytes | 205,666,519,524 |
| Document-index bytes | 8,415,456,345 |

Counts, source ownership, provenance, full Parquet-row coverage, dtype byte
counts and mirrored identity agree. Checksum and document-split/index checks
were performed incrementally for all 150 sources on each node. See the
[machine-readable build results](build-results.json).

Preparation uses GPT-2 BPE/tiktoken 0.14.0, little-endian uint16 tokens, a stable
whole-document hash split (approximately 1% validation documents), explicit EOD,
and causal attention permitted across packed documents. Exact duplicates share
split membership but are not removed; near-duplicate leakage is not eliminated.

## Checks already completed

- Tests passed on both nodes for deterministic parallel construction,
  interruption/retry, corruption rejection, target shifts across shards,
  manifest tampering, 16-rank assignment, epoch tails, and prefetch/cursor restore.
  The final nine-test suite also checks source-group continuity and rejects
  restoring a cursor with changed data, ordering version, seed or layout.
  It also verifies that late-arriving snapshots cannot regress local readiness
  merely because their hash filenames sort in a different order.
- The real-Parquet implementation check processed 2,000 documents from each of
  two source files: **4,000 documents, 2,776,259 actual GPT-2 tokens**.
- Its manifest is
  `7f5945404f1b45cc84eab570f1996fa660af3bc4ba3d1f8985335c2d73e112c5`.
  SHA-256 checks, document split decisions, and token/index accounting passed.
- Single-GPU integration: eight updates with BF16 autocast, context 128,
  local batch 2, the existing default 192-wide/six-layer model. Training loss
  was finite (10.834 to 10.476); final validation loss 10.491. These few updates
  validate wiring, not language quality or convergence.
- Full 16-GPU integration: two nodes × eight ranks, four updates, context 128,
  local batch 2/global batch 32, two layers/width 96/four heads, BF16 autocast.
  Training loss 10.841 to 10.724, final validation 10.708. Final parameter
  hashes agreed across all replicas. This uses the implementation-check
  snapshot and is explicitly a bounded integration test.
- The temporary peer firewall rules were removed and original rule contents
  verified on both nodes. An initial cleanup checker compared live OUTPUT
  chain counters and falsely flagged a change; it was corrected to ignore
  counters/timestamps and to attempt cleanup on every node before reporting errors.

## Corpus preparation and replication

Full preparation was started on both nodes after implementation checks, with
32 source workers each and 128-row Arrow batches. Node A owns the 75 even
source indices; node B owns the 75 odd indices. Source publication is atomic;
restart repeats an interrupted source, retaining verified complete sources.

Artifacts live at `/mnt/ullm-data/tokenized/fineweb/gpt2-v1` on each node:

| Path under build root | Meaning |
|---|---|
| `build.json` | Pinned source inventory and preprocessing identity |
| `work/` | Unpublished, rebuildable source work |
| `sources/source-*/` | Complete shards, document index, receipt, and source metrics |
| `manifests/HASH.json` | Immutable snapshots of completed sources |
| `status/node-N.log` | Source assignments and completion/reuse messages |
| `status/node-N-resources.jsonl` | CPU/RAM/node disk sampling |
| `status/node-N.exit` | Preparation exit status, written when process exits |
| `status/replication.log` | Canonical merge and direct rsync progress on A |
| `status/mirror-verification.log` | Independent checksum/split verification on B |
| `status/replica-verified.json` | Locally verified snapshot identity and coverage |

Preprocessing and mirroring completed successfully. Both node preparation jobs
exited 0, each contributing exactly its 75 assigned source files. Intermediate
snapshots remain available and have `complete=false`; use the final hash above
for the complete corpus. Reads at five sequence positions across both train and
validation streams passed, including the last complete sequence and training
token offsets beyond 32-bit range.

| Preparation evidence | Node A | Node B |
|---|---:|---:|
| Wall time, including monitor shutdown | 995.29 s | 995.34 s |
| Own-source throughput | 51.67M tokens/s | 51.64M tokens/s |
| Source-worker CPU time | 24,765.74 s | 24,796.56 s |
| Peak sampled process-tree RSS | 4.99 GB | 5.01 GB |

These are observations at 32 workers per node, not a worker-count optimization
sweep. Input Parquet files were largely cached in host RAM: these rates are not
cold-NVMe preprocessing bandwidth. Source throughput includes tokenization,
hashing and publication; overall corpus readiness also includes subsequent
mirroring and independent verification. Approximately 3.26 TB remained free
on each data filesystem after preparation.

The mirroring key is restricted to rsync within this build directory and to
the originating node. The canonical coordinator and mirror verifier remove the
temporary private key/authorization when the full corpus finishes. Cleanup was
confirmed: no private key remains on A and no matching authorization remains
on either node. These coordinators make no scheduler or firewall changes.

## Input measurements and interpretation

The final count is 102.833B GPT-2 tokens, not exactly 100B. Node disk counters
include other concurrent activity and cannot be summed across rank reports.

The first 16-rank input test ran while preparation continued, using the
64-source snapshot `4a21e988579fe48a0b9b15ae5ce100e25c472d0d5b23ba1b6d3076723029e9df`.
It checked every batch's assigned IDs and shifted targets. Median loader wait
was 0.731 ms after advisory eviction versus 0.693 ms warm; median H2D was
0.075 versus 0.072 ms. Eviction-pass node disk reads were 44.7/46.1 MB, versus
zero during the warm pass. These preliminary results used the initial
individual-shard ordering prototype. They are retained in
[input-concurrent-prototype.json](input-concurrent-prototype.json), alongside
[the initial integration summary](integration-prototype.json).

Final ordering shuffles whole source groups, preserving shard order within a
source so that documents spanning shard boundaries retain token continuity.
Its cursor ordering version is `source-groups-v1`. The final measurements below
use this ordering and the complete corpus, after preparation and replication
finish. Do not attribute differences from the preliminary short test to a
single optimization: dataset snapshot, ordering and measurement window changed.

### Final full-corpus 16-rank input check

Two nodes × eight GPUs, context 2,048, local batch 32, global batch 512,
two loader workers per rank, prefetch factor two. Each phase ran eight warmup
batches and 512 measured batches (536,870,912 measured token positions across
the 16 ranks). Both phases used the same full manifest and final ordering.

| Input metric | Advisory eviction | Warm pass |
|---|---:|---:|
| Median loader wait | 1.160 ms | 1.093 ms |
| p95 loader wait | 2.344 ms | 1.498 ms |
| Median CUDA-event H2D time | 0.101 ms | 0.100 ms |
| p95 CUDA-event H2D time | 0.220 ms | 0.219 ms |
| Node A physical disk reads during sampled interval | 1,092,194,304 bytes | 0 |
| Node B physical disk reads during sampled interval | 1,092,194,304 bytes | 0 |

All 16 ranks checked their IDs and shifted targets for every batch, including
warmup. The disk counters support actual reads in the eviction pass and cached
reads in the warm pass. Read-ahead can fetch bytes beyond one rank's requested
positions; disk bytes are not a count of unique training samples. Preparation
and mirroring had finished for this final comparison. See
[input-final.json](input-final.json) for settings, per-rank-derived timing
summaries and the explicitly labelled input-only throughput estimator.

The recorded topology on both nodes has NV18 links among the eight GPUs;
GPUs 0–3 are near NUMA node 0 and GPUs 4–7 near NUMA node 1. CPU affinity was
recorded, not optimized. Pinning transfer buffers does not bind workers to NUMA.

### Final full-corpus trainer integration

Repeated the bounded four-update, 16-GPU integration on the **complete** corpus
using final source-group ordering. The model had 5,060,832 parameters, context
128 and global batch 32; this is not the next realistic performance workload.
Final validation loss was 10.70723, all replicas had identical final parameter
hashes, and the saved cursor identified the full manifest, ordering version and
next consumed global batch 4. See [integration-final.json](integration-final.json).

No full DDP checkpoint restore, large-model scaling, Slurm scheduling, or
language-quality claim is implied by this integration check. Full model/RNG
recovery remains a separate exercise. All temporary peer firewall rules from
the input and training launches were removed; rule contents matched the
original configuration after ignoring normal traffic counters/timestamps.

Advisory eviction alone does not prove a cold physical read. The checked input
window is a subset of the addressable full corpus; it is not a sustained scan
of all 102.833B tokens, a GPU training throughput result, or proof that input
will remain sufficient for a future billion-parameter workload.

Raw command output, test logs, topology, per-rank measurements and binary
integration artifacts are kept under ignored
`runs/fineweb-exercise-1-2026-11-26/` locally and
`/mnt/ullm-data/checks/fineweb-exercise-1/` remotely. Addresses stay in local
operational logs, not this report. See [commands](commands.md).
