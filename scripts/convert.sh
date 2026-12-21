#!/usr/bin/env bash
set -euo pipefail
I=vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
REPO="${BASE_REPO_DIR:-../muse-glimmer-1.5-30b-rtx3090}"
MODELS="${MODELS_DIR:-$HOME/models}"
R="docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -v $REPO/quant:/q:ro -v $REPO/tests:/t:ro -v $MODELS:/m --entrypoint python3 $I -I"
echo "=== [1/4] convert_humming target ==="
$R /q/convert_humming.py --src /m/Muse-Glimmer-1.5-30B-INT4 --out /m/muse-glimmer-1.5-30b-w4a16 --vision none
echo "=== [2/4] make_lmhead4 --embed ==="
$R /q/make_lmhead4.py /m/Muse-Glimmer-1.5-30B-INT4 /m/muse-glimmer-1.5-30b-w4a16 /m/muse-glimmer-1.5-30b-w4a16-lmh4-emb4 --embed
echo "=== [3/4] convert_humming dflash2 assistant ==="
$R /q/convert_humming.py --src /m/Muse-Glimmer-1.5-30B-INT4-assistant --out /m/muse-glimmer-1.5-30b-dflash2-w4a16 --extra-skip kernel_projection,hidden_projection
echo "=== [4/4] verify_conversion ==="
$R /t/verify_conversion.py /m/Muse-Glimmer-1.5-30B-INT4 /m/muse-glimmer-1.5-30b-w4a16
echo "CONVERT_EXIT:0"
