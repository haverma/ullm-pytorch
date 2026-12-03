# Commands and purpose

All commands run from `/home/ubuntu/ullm-pytorch` on a node unless stated
otherwise. `$PY` means `/mnt/ullm-data/cache/fineweb-venv/bin/python`.
Node addresses are passed at execution time and omitted here.

| Command | What it does |
|---|---|
| `source ~/.config/ullm/storage-env.sh` | Require the mounted NVMe and place dataset caches/temp files there |
| `python3 -m venv --system-site-packages /mnt/ullm-data/cache/fineweb-venv` | Create the separate FineWeb environment; setup then adds a `.pth` link to the pinned training environment's site-packages |
| `$PY -m pip install -r fineweb/requirements.txt` | Add pinned Arrow and psutil without changing the training venv |
| `$PY -m unittest discover -s tests/fineweb -v` | Exercise data correctness, deterministic output, failure/retry and cursor reconstruction |
| `$PY -m fineweb.prepare ... --max-records-per-source 2000 --source-limit 2` | Read a few real records as an implementation check, under a distinct build identity/output directory |
| `bash fineweb/run_prepare.sh 0` / `1` | Prepare the full corpus with disjoint even/odd source ownership; record progress and resources |
| `$PY -m fineweb.replicate --root ROOT --peer PEER --identity KEY --known-hosts HOSTS --watch --remove-key-on-complete` | On A, pull completed B sources, verify, push canonical artifacts and immutable manifests directly to B |
| `$PY -m fineweb.watch_verify --root ROOT --authorized-key-tag TAG` | On B, verify mirrored artifacts before local readiness; remove temporary authorization on final completion |
| `$PY -m fineweb.merge --root ROOT --require-complete` | Demand all expected source receipts and publish a final canonical snapshot |
| `$PY -m fineweb.verify --manifest MANIFEST` | Verify SHA-256 and document split/token accounting |
| `$PY -m fineweb.status --root ROOT` | Show published/verified coverage and distinguish unpublished bytes |
| `$PY -m fineweb.train --manifest MANIFEST --run-dir DIR --steps 8 --eval-interval 4 --eval-batches 2 --bf16` | Run the bounded single-GPU data/trainer integration check |
| `python3 -m fineweb.launch_input_checks --node-a SSH_A --node-b SSH_B --manifest MANIFEST --output LOCAL_RUN --tag TAG --integration-only` | Client-side orchestration of the four-update 16-GPU integration check; temporary peer rules are removed afterward |
| `python3 -m fineweb.launch_input_checks --node-a SSH_A --node-b SSH_B --manifest MANIFEST --output LOCAL_RUN --tag TAG` | Run 16-rank advisory-cold and warm input/H2D checks on the same pinned corpus snapshot |
| `python3 -m fineweb.analyze --root LOCAL_RUN --output SUMMARY.json` | Summarize per-rank timings without double-counting node I/O |

## Live progress

On node A:

```bash
tail -n 30 -F /mnt/ullm-data/tokenized/fineweb/gpt2-v1/status/node-0.log
tail -n 30 -F /mnt/ullm-data/tokenized/fineweb/gpt2-v1/status/replication.log
```

On node B, use `node-1.log` and `mirror-verification.log`. An immutable snapshot
can be used before the full build completes, once both nodes have verified
that exact snapshot. Neither training nor validation silently adopts newer data.
