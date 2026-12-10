#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export CC="${CC:-/usr/bin/gcc-13}"
export CXX="${CXX:-/usr/bin/g++-13}"
export CUDAHOSTCXX="$CXX"
export MAX_JOBS="${MAX_JOBS:-4}"
export PATH="$CUDA_HOME/bin:$PATH"
.venv/bin/python -m pip install --no-deps --no-build-isolation -r deploy/requirements-fast-kernels.txt
.venv/bin/python -c 'from transformers.models.qwen3_5.modeling_qwen3_5 import is_fast_path_available; print("Qwen fast kernels:",is_fast_path_available)'
