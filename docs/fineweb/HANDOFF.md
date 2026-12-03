# Handoff: continue after FineWeb data preparation

Updated December 3, 2026. This is the starting point for a new chat. It captures
the project state needed to continue; node addresses, identities and credentials
must be supplied separately. No fresh SSH or GPU-health check was performed
while writing this handoff.

## Goal and working preferences

Extend `ullm-pytorch` from a small language-model workload into practical GPU
training/infrastructure experiments on two B200 nodes. Keep FineWeb processing
separate from the original Tiny Shakespeare workflow. Explain major steps and
findings in chat, and retain actual commands/output in an activity log that the
user can follow with `tail -F`.

Keep implementation under an appropriate code/experiment directory, analysis
under `findings/`, theory under `concepts/`, and bulk artifacts/raw logs under
ignored `runs/` or node-local NVMe. Keep public addresses, credentials and node
identities out of published findings. Use fresh output directories and preserve
earlier results.

## Repository and authoritative reading order

- Local repository: `/Users/harshver/workspace/personal/ullm-pytorch`.
- Remote: [haverma/ullm-pytorch](https://github.com/haverma/ullm-pytorch), branch `master`.
- FineWeb implementation/evidence was published in `45b19fd`; scope was clarified
  in `c96f2e7`. Later documentation commits may follow those revisions.
- [Preparation walkthrough](README.md): all 17 implementation/execution steps.
- [Conceptual guide](../../fineweb/README.md): data format, ordering and commands.
- [Findings](../../findings/fineweb-exercise-1/README.md): actual results and limits.
- [Command reference](../../findings/fineweb-exercise-1/commands.md) and
  [execution metadata](../../findings/fineweb-exercise-1/metadata.json): runtime
  versions, historical source hashes and dataset identity.

The preparation walkthrough ends at input-pipeline acceptance. Document future
sustained training recipes, results, profiling and quality evaluation on a
**separate page**, linked back to the prepared dataset.

## Completed work and the exact dataset to reuse

The November 26 execution prepared all 150 downloaded Parquet sources, mirrored
the completed token artifacts and independently verified the same full manifest
on both nodes. The filesystems are local to each node, not shared storage.

| Item | Recorded value |
|---|---|
| Dataset | `HuggingFaceFW/fineweb`, `sample/100BT/*.parquet` |
| Source revision | `9bb295ddab0e05d785b879661af7260fed5140fc` |
| Build ID | `031930815222483d979894a6dfcc396ec4efdbd495a9d9fc00351966dbd30a65` |
| Complete manifest ID | `9b08e06a77f65a9601778c34d44ba62386b79c23ba99a095eb9bcbc3567e90f8` |
| Training tokens | 101,806,196,600 |
| Validation tokens | 1,027,063,162 |
| Retained documents / token shards | 147,639,585 / 3,395 |
| Stored token / document-index bytes per node | 205,666,519,524 / 8,415,456,345 |
| Tokenizer / storage | GPT-2 BPE, vocabulary 50,257; little-endian `uint16` |
| Split | SHA-256 of exact UTF-8 document text; first eight bytes big-endian modulo 10,000; buckets 0–99 validation |
| Packing | Explicit EOD 50,256; causal attention can cross document boundaries |
| Ordering | `source-groups-v1`; shuffle source groups using seed + epoch, preserve within-source shard order |

Exact duplicates have consistent split membership but are not removed;
near-duplicate leakage is not eliminated. Source-file preparation is restartable;
published outputs are checksum verified. There is no reason to retokenize the
corpus merely to continue training with this same data policy.

## Recorded node paths and environment

These paths were used on **both** nodes; check that they still exist:

| Purpose | Path |
|---|---|
| Remote checkout | `/home/ubuntu/ullm-pytorch` |
| NVMe filesystem | `/mnt/ullm-data` |
| Shell storage/cache setup | `/home/ubuntu/.config/ullm/storage-env.sh` |
| FineWeb Python | `/mnt/ullm-data/cache/fineweb-venv/bin/python` |
| Downloaded Parquet | `/mnt/ullm-data/datasets/fineweb` |
| Pinned download inventory | `/mnt/ullm-data/checks/fineweb-100bt/manifest.json` |
| Token build root | `/mnt/ullm-data/tokenized/fineweb/gpt2-v1` |
| Complete manifest | `<build root>/manifests/<complete manifest ID>.json` |
| Local verification receipt | `<build root>/status/replica-verified.json` |
| Remote acceptance-test evidence | `/mnt/ullm-data/checks/fineweb-exercise-1/` |
| Local raw evidence | `<local repository>/runs/fineweb-exercise-1-2026-11-26/` |

Recorded runtime: Torch 2.11.0+cu128, tiktoken 0.14.0, NumPy 2.5.4,
PyArrow 23.0.0, psutil 7.2.2. The FineWeb venv uses a `.pth` link to the
pre-existing training venv; it is not self-contained. Do not replace it with an
arbitrary Torch/CUDA upgrade. Each node exposed eight B200 GPUs during the runs;
the next experiment need not use all sixteen GPUs.

NVMe contains the prepared corpus. Verify the mount before writing; provisioning
or formatting disks is not part of resuming this work. Temporary mirroring keys
and peer firewall exceptions were removed at the end of the recorded tests.
SSH accessibility alone does not establish NCCL peer connectivity.

## What the code supports today

| Capability | Actual state |
|---|---|
| FineWeb trainer | `python -m fineweb.train`; single process or torchrun/DDP, shared `model.py` |
| Precision | Optional BF16 autocast via `--bf16`; eager execution |
| Batch size | `--local-batch` is per rank; current global batch = local batch × world size |
| Optimizer updates | One microbatch per update; no gradient accumulation or `no_sync` integration |
| Model configuration | CLI controls sequence length, width, heads and layers |
| Data position | Tested consumed-data cursor, advanced after successful optimizer updates |
| Checkpoints | Atomic rank-0 save at completion, including model/optimizer/scheduler/cursor |
| Training recovery | No full checkpoint-load/resume path, per-rank RNG recovery, or periodic checkpointing |
| Measurements | Input-only loader wait and CUDA-event H2D timing; basic trainer metrics |
| Profiling | FineWeb trainer has no dedicated PyTorch trace/profiling option yet |
| Launching | Direct torchrun; `fineweb.launch_input_checks` orchestrates bounded two-node acceptance checks, not arbitrary training campaigns |
| Scheduler | No Slurm integration for this phase |

The legacy `train.py`, `train_ddp.py` and
[single-GPU lab](../../experiments/single_gpu/README.md) have different features
and measurement contracts. Do not assume a feature in those files also exists
in `fineweb/train.py`, or use the legacy trainer against FineWeb without an
explicit integration change.

Nine pipeline tests passed on each node during the recorded execution. The
final full-corpus trainer check used 16 GPUs, context 128, local batch 2,
width 96, four heads and two layers: 5,060,832 parameters, **four updates and
16,384 training token positions**. Validation loss was 10.70723 and replicas
matched. This establishes integration, not convergence or useful model quality.
The 512-batch input checks at context 2,048 were input-only, not model training.

## First actions in a new chat

1. Obtain current SSH endpoints from the user. Inspect local and remote Git state
   before syncing; preserve unrelated edits and record the exact source revision.
2. On each node, verify the NVMe mount, required paths, free space, runtime imports,
   GPU availability and existing jobs. Historical completion is not current health.
3. Read the local verification receipt and pinned manifest on both nodes. Confirm
   the expected manifest/build IDs and source coverage. Use `fineweb.status` for
   a quick inventory; it does not itself recheck all checksums. If integrity is
   uncertain, run `fineweb.verify`, allowing for a full artifact/index scan.
4. Run the pipeline tests and a fresh bounded acceptance check as appropriate.
   Recheck peer transport for a multi-node launch. Record selected NIC/transport
   from actual NCCL logs rather than assuming RDMA from the hardware alone.
5. Agree the next experiment's model, token budget, topology, evaluation sample
   and measurement boundaries before starting a sustained workload.

Useful on-node commands, from `/home/ubuntu/ullm-pytorch`:

```bash
source ~/.config/ullm/storage-env.sh
findmnt --mountpoint /mnt/ullm-data
nvidia-smi
PY=/mnt/ullm-data/cache/fineweb-venv/bin/python
ROOT=/mnt/ullm-data/tokenized/fineweb/gpt2-v1
MANIFEST="$ROOT/manifests/9b08e06a77f65a9601778c34d44ba62386b79c23ba99a095eb9bcbc3567e90f8.json"
"$PY" -m fineweb.status --root "$ROOT"
"$PY" -m unittest discover -s tests/fineweb -v
"$PY" -m fineweb.train --help

# Full integrity scan if needed; potentially substantial I/O.
# "$PY" -m fineweb.verify --manifest "$MANIFEST"
```

## Suggested continuation, not an already executed training plan

1. **Establish a real FineWeb pilot baseline.** Choose an explicit model and
   bounded token budget, fix validation coverage, and record learning behavior
   and throughput. The old 1,300-update Tiny Shakespeare optimum does not transfer
   to FineWeb. A small pilot budget is an engineering choice, not a convergence
   guarantee.
2. **Extend and compare the training path.** Add gradient accumulation with
   correct loss scaling and DDP synchronization, useful phase timing, and
   profiling in separate diagnostic runs. Compare one GPU, one-node multi-GPU
   and two-node runs at controlled global batch/token budgets; the final
   acceptance test's 16-GPU layout is not a required starting layout.
3. **Implement distributed recovery before expensive runs.** Add periodic atomic
   checkpoints and loading, per-rank RNG and consumed-cursor restoration. Verify
   interrupted/resumed versus uninterrupted runs, including prefetched data.
4. **Then extend the infrastructure.** Containers, Slurm scheduling, distributed
   failure drills and persistent observability are later directions. Inference,
   serving/routing and fleet operations are broader project ideas, not completed
   capabilities or fixed commitments for the next phase.

Model size, context length, batch/accumulation, learning-rate schedule, training
token budget and scheduler adoption have not been finalized for sustained
FineWeb training. Make those choices explicitly rather than inheriting the
small integration-test defaults. Create code and findings directories for that
experiment, and a separate training page when there is a concrete run to record.

## Local-only material and provenance caveats

At handoff, earlier two-node helpers/findings, storage scripts/findings and
`docs/ai-infrastructure-next-steps.md` remained local and uncommitted, along with
two main-README links to that earlier work. A fresh clone will not contain that
material unless it is published later. The planning draft predates the completed
FineWeb work; its unchecked items and suggested paths are not current status.
Inspect `git status` before relying on it or committing other work.

Committed JSON summaries are the compact evidence. Ignored raw logs, traces,
checkpoints, source Parquet and token shards do not travel with a Git clone.
Execution fingerprints in `metadata.json` describe the November 26 files;
subsequent README changes do not represent reruns of those experiments.

## Prompt to paste into the new chat

> Continue the ullm-pytorch project. Read
> `/Users/harshver/workspace/personal/ullm-pytorch/docs/fineweb/HANDOFF.md`
> and its linked FineWeb docs first. The complete corpus was prepared and
> verified; sustained FineWeb model training has not been done. I will provide
> current node endpoints separately. Inspect the existing state, then help
> choose and execute the next training phase. Keep its documentation separate
> from the preprocessing walkthrough. Explain major steps and findings in chat,
> and log actual commands/output so I can follow with tail.
