#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${MODEL_PATH:?Set MODEL_PATH to a verified Fast-RUA checkpoint}"
: "${SAM3_PATH:?Set SAM3_PATH to the verified Hugging Face-format SAM3 directory}"
test -f "$MODEL_PATH/.verified.json"
test -f "$SAM3_PATH/.verified.json"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
exec .venv/bin/python -m nexarm_fastrua.gpu_server --model "$MODEL_PATH" --sam3 "$SAM3_PATH" --port "${PORT:-18880}"
