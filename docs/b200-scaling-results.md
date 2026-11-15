# B200 single-GPU versus DDP: 1,300-step comparison

## Result

Two B200s provided the lowest median time for this workload: **17.40 seconds**,
versus **19.23 seconds** on one B200 and **18.66 seconds** on four. This is a
**1.11x throughput increase** over one GPU, not a 2x increase. Four GPUs did not
improve on two. Final validation losses differed by less than 0.00005.

Measurements were collected on a B200 node with NVIDIA driver 580.126.20, PyTorch 2.11.0+cu128, CUDA runtime 12.8, and
NCCL 2.28.9. GPU topology reports NV18 connections between the GPUs used.
These are single-node NVLink experiments; they do not test cross-node RDMA.

## Controlled workload

- Original TinyLM: embedding dimension 192, six heads, six layers; FP32 eager.
- Seed 42, Tiny Shakespeare/GPT-2 tokenization, sequence length 128.
- Global batch **32** in every configuration: per-rank batches 32, 16, and 8.
- **1,300 optimizer steps / 5,324,800 training token positions** in every run.
- Same learning rate, cosine schedule, initialization, and global batch stream.
- Same validation batches every 100 steps, 80-token text generation, weight
  logging, and checkpoints at steps 500, 1,000, and 1,300.
- Three sequential unprofiled runs per GPU count. Separate full-length
  diagnostic runs capture only five warmed-up steps, updates 23–27.
- One CPU intra-op thread per worker in all measured configurations.

## Timing and quality

| GPUs | Batch per GPU | Median trainer runtime | Runtime range | Tokens/sec | Speedup | Final validation loss |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32 | 19.23 s | 18.80–19.30 s | 276,959 | 1.00x | 3.609478 |
| 2 | 16 | 17.40 s | 17.25–17.61 s | 306,094 | 1.11x | 3.609433 |
| 4 | 8 | 18.66 s | 18.03–18.81 s | 285,284 | 1.03x | 3.609430 |

Trainer runtime includes setup, distributed initialization where applicable,
validation, generation, logging, and checkpoint writes. Interpreter/import and
torchrun parent startup are excluded. Timings exclude the final DDP replica
checksum audit. Profiled run times are not included in this table.

The original loop's elapsed metric at step 1,300, before the final validation
and checkpoint, had medians of **17.87 / 13.79 / 13.13 seconds** for 1/2/4 GPUs.
That suggests more improvement inside the loop than the whole-job result, but
still includes earlier validation, generation, logging, and checkpoints: it is
not an isolated training-step benchmark.

At the same per-GPU pricing, GPU-seconds were approximately **19.23 / 34.79 /
74.66** for 1/2/4 GPUs. Two GPUs minimize elapsed time among the tested choices;
one minimizes GPU resource use. No provider pricing was assumed.

In the first single-GPU run, the lowest sampled validation loss was **3.609129
at step 1,200**, followed by **3.609478 at step 1,300**. The experiment retained
1,300 steps as requested. This does not establish a universal optimal stopping
point, particularly because the schedule depends on the configured total steps.

## How gradients are calculated and synchronized

This experiment uses **single-node, multi-GPU DDP**, with one complete
12,343,488-parameter model and optimizer per GPU. It splits examples across
GPUs, not Transformer blocks: each rank runs all six blocks on its own local
batch. Global batch 32 becomes 16 examples per rank on two GPUs or eight on four.

Every update follows this sequence in [train_ddp.py](../train_ddp.py):

1. Clear gradients and run forward on each rank's local batch.
2. Compute local gradients with `loss.backward()`. DDP hooks launch NCCL
   all-reduces as buckets of gradients become ready, overlapping communication
   with the remaining backward computation where possible.
3. Complete the required gradient synchronization before clipping and the
   optimizer update. With equal local batch sizes and mean-reduced losses,
   DDP's averaged gradients represent the global batch's mean gradient, up to
   floating-point reduction differences.
4. Each rank clips the synchronized gradients and independently applies the
   same optimizer/scheduler update, keeping model replicas aligned.

Communication therefore happens **during backward on every training update**;
it is not deferred to `optimizer.step()`. Faster ranks can wait for peers in
corresponding collectives. Communication that remains after gradient computation
extends backward's critical path. This is separate from explicit barriers after
rank-0 evaluation/generation and checkpoint writes.

**These measured DDP runs do not use microbatch accumulation.** If accumulation
were added, ordinary DDP backward would synchronize on every microbatch. To
synchronize once per accumulated update, wrap both forward and backward for all
but the final microbatch in `ddp.no_sync()`, scale losses appropriately, and
perform one optimizer update after the final synchronized backward. This is an
extension to try, not an optimization included in the reported timings.

See PyTorch's [DDP design notes](https://docs.pytorch.org/docs/2.11/notes/ddp.html)
and [`no_sync()` reference](https://docs.pytorch.org/docs/2.11/generated/torch.nn.parallel.DistributedDataParallel.html#torch.nn.parallel.DistributedDataParallel.no_sync).

## Why more GPUs provide only a small runtime gain

The controlled comparison is **strong scaling**: total work stays fixed while
more GPUs share it. Two GPUs improve whole-job runtime from 19.23 to 17.40 s
(1.11x); four take 18.66 s (1.03x). Four are slower than two, though still slightly
faster than one. Several costs limit the benefit:

- **Less computation per GPU, similar gradient payload.** The local batch falls
  from 32 to 16 to eight, but every replica still synchronizes gradients for the
  full model. Its FP32 gradients contain about 49.37 MB (47.09 MiB) of values per
  update; this is the tensor payload, not an exact count of bytes transmitted by
  NCCL. Smaller local matrix operations can also use GPUs less efficiently.
- **Communication and rank waiting.** NCCL work overlaps backward only to the
  extent permitted by bucket readiness and available computation. The small
  model/local batches provide limited work to hide it. The profiles below show
  higher NCCL durations on several four-GPU ranks; those durations include peer
  waiting and cannot be interpreted as pure NVLink transfer latency.
- **Serial work and coordination.** Rank 0 alone performs validation, generation,
  logging, and checkpoint writes. Other ranks wait at evaluation/checkpoint
  barriers or subsequent collectives. Logged losses also use a separate scalar
  all-reduce, and logging explicitly synchronizes CUDA.
- **Setup relative to a short run.** Distributed initialization and DDP setup are
  included in trainer runtime. With jobs lasting only about 17–19 seconds, these
  costs matter; they are amortized differently in longer runs.

The profiles support reduced per-rank computation, but do not assign an exact
fraction of whole-job time to each cost. Kernel-duration sums are not wall time,
so adding compute and NCCL columns does not reconstruct runtime. A larger
workload or longer run may scale differently and requires another controlled
measurement. These results do not measure cross-node network overhead.

## Memory

| GPUs | Maximum per-rank peak allocated | Maximum per-rank peak reserved |
|---:|---:|---:|
| 1 | 3.51 GiB | 4.26 GiB |
| 2 | 2.94 GiB | 4.52 GiB |
| 4 | 2.74 GiB | 3.48 GiB |

These are PyTorch allocator peaks, not total physical GPU consumption or
aggregate memory across all ranks. Rank 0 evaluates the full validation batch,
so its memory peak is higher than the training-only workers. For example, the
first two-GPU run's rank-1 peak allocation was approximately 1.88 GiB. DDP
replicates parameters, gradients, and optimizer state; only the batch/activation
work is split. NCCL memory outside the allocator may be absent from these peaks.

## What the profiles show

| Configuration/rank | GPU kernel time per captured step | NCCL kernel time per captured step |
|---|---:|---:|
| Single GPU | 11.290 ms | 0 |
| Two GPUs, rank 0 | 6.517 ms | 0.126 ms |
| Two GPUs, rank 1 | 8.499 ms | 2.053 ms |
| Four GPUs, rank 0 | 11.313 ms | 6.975 ms |
| Four GPUs, rank 1 | 4.426 ms | 0.184 ms |
| Four GPUs, rank 2 | 10.086 ms | 5.802 ms |
| Four GPUs, rank 3 | 9.596 ms | 5.312 ms |

The single-GPU trace is dominated by matrix multiplication, with additional
softmax and attention kernels. DDP traces contain explicit
`ncclDevKernel_AllReduce_Sum_f32_RING_LL` kernels, confirming gradient
communication on the GPUs.

Excluding NCCL events, kernel time falls from approximately **11.29 ms** on
one GPU to **6.4 ms per rank** on two and **4.3 ms per rank** on four. The
distributed work split is doing useful compute reduction. However, NCCL event
durations vary strongly between ranks and grow on several ranks in the
four-GPU capture. They can include waiting for peers, not just data movement.

Interpretation: this small FP32 model/global batch offers limited work per GPU.
Communication, rank coordination, initialization, and serial validation and
generation constrain the time-to-solution gain. Four GPUs are an inefficient
choice for this exact experiment. The profile does **not** establish a network
fault or measure pure NVLink transfer latency.

Kernel durations above are sums over a five-step diagnostic capture. Kernels
can overlap with each other, especially NCCL and backward compute; these sums
are not additive wall-clock step times. Profiling adds overhead, and this
short early-training capture does not characterize every stage of the run.

## Correctness evidence

- Eight actual input/target batches matched the original trainer's batches,
  partitioned into the expected rank slices.
- Full-model gradient comparison against a single-GPU full-batch computation
  passed; maximum absolute gradient error was **6.7055e-7**. Both losses were
  **10.8803920746** for that check batch.
- Every completed DDP run verified identical final parameter checksums across
  ranks. Each GPU-count configuration reproduced its final validation loss
  across the three unprofiled runs in this environment.
- FP32 reduction order differs across GPU counts, so trajectories are close
  rather than bit-exact. This experiment validates the current model/workload;
  it is not a general recovery or numerical-stability test.

## Reproduce and inspect

Compact [experiment evidence](experiments/b200-1300/README.md) is committed
alongside this report, including per-run summaries, validation curves, profile
aggregates, correctness results, and raw-trace hashes. General explanations live
separately in [concepts/](../concepts/README.md).

See [distributed-training.md](distributed-training.md) for the implementation,
commands, timing definitions, and limitations. The original `train.py`,
`model.py`, and `data.py` were unchanged. `train_ddp.py` is a separate entry
point; distributed resume is explicitly unsupported in this version.

Raw outputs are retained locally and on the node under `runs/comparison-1300/`:

- `comparison.json`: all timing aggregates and per-rank profile summaries.
- `single*/`, `ddp2*/`, `ddp4*/`: metrics, sampled weights, and run summaries.
- `single-profile/profiler/trace.json`: single-GPU trace.
- `ddp2-profile/profiler/rank-*/trace.json`: two-GPU traces.
- `ddp4-profile/profiler/rank-*/trace.json`: four-GPU traces.
- `correctness.log`, `topology.txt`, and `requirements.txt`: validation/environment evidence.

Checkpoints remain on the node under `checkpoints/comparison-1300/`. Large run
outputs and checkpoints remain ignored by Git. Source hashes are recorded in
each run summary.

Next performance experiments should establish a new controlled baseline before
trying BF16, larger global batches, accumulation, or compilation. Those changes
may change both hardware efficiency and training behavior; their benefits should
not be credited to DDP in this fixed-workload comparison.
