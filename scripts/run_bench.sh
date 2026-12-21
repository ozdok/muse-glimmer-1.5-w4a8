#!/usr/bin/env bash
set -euo pipefail
I=vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${WORK_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
REPO="${BASE_REPO_DIR:-$WORK/../muse-glimmer-1.5-30b-rtx3090}"
CACHE="${MODEL_CACHE_DIR:-$HOME/.cache}/muse-glimmer"
OV=()
while read -r src dst; do
  case "$src" in humming_config.py|*.cuh|muse_w4a8.py) OV+=(-v "$REPO/patches/w4a8/$src:$dst:ro") ;; esac
done < "$REPO/patches/w4a8/mounts.txt"
docker rm -f muse-w4a8-bench >/dev/null 2>&1 || true
docker run --rm --name muse-w4a8-bench --gpus "\"device=0\"" --ipc=host \
  -v "$REPO":/w:ro -v "$WORK":/work:ro -v "$CACHE":/root/.cache "${OV[@]}" \
  -e HUMMING_CACHE_DIR=/root/.cache/humming -e HUMMING_TMP_DIR=/root/.cache/humming-tmp \
  -e TRITON_CACHE_DIR=/root/.cache/triton -e PYTHONUNBUFFERED=1 \
  --entrypoint python3 "$I" /work/scripts/bench_w4a8_all.py
echo "BENCH_EXIT:$?"
