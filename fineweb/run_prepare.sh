#!/usr/bin/env bash
# Launch with nohup; source ownership is index modulo two, independent of workers.
set -euo pipefail
NODE_INDEX=${1:?node index 0 or 1}
OUTPUT=${2:-/mnt/ullm-data/tokenized/fineweb/gpt2-v1}
source "$HOME/.config/ullm/storage-env.sh"
export TIKTOKEN_CACHE_DIR=/mnt/ullm-data/cache/tiktoken
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUTPUT/status"
exec 9>"$OUTPUT/status/node-$NODE_INDEX.lock"
flock -n 9 || { echo 'Preparation already running'; exit 1; }
echo "$$" > "$OUTPUT/status/node-$NODE_INDEX.pid"
rm -f "$OUTPUT/status/node-$NODE_INDEX.exit"
trap 'rc=$?; echo "$rc" > "$OUTPUT/status/node-$NODE_INDEX.exit"' EXIT
/mnt/ullm-data/cache/fineweb-venv/bin/python -u -m fineweb.prepare \
    --source-manifest /mnt/ullm-data/checks/fineweb-100bt/manifest.json \
    --source-root /mnt/ullm-data/datasets/fineweb --output "$OUTPUT" \
    --config configs/fineweb/prepare.json --node-index "$NODE_INDEX" \
    --nodes 2 --workers "${FINEWEB_PREP_WORKERS:-32}" --batch-rows 128 &
PREP_PID=$!
/mnt/ullm-data/cache/fineweb-venv/bin/python -u -m fineweb.monitor \
    --pid "$PREP_PID" --root "$OUTPUT" \
    --output "$OUTPUT/status/node-$NODE_INDEX-resources.jsonl" &
MONITOR_PID=$!
trap 'kill "$PREP_PID" 2>/dev/null || true; wait "$PREP_PID" 2>/dev/null || true; exit 143' TERM INT
wait "$PREP_PID"
wait "$MONITOR_PID"
