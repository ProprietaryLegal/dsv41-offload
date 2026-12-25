#!/usr/bin/env bash
set -euo pipefail
source ~/.config/dsv41/paths.sh
: "${KX_MXFP4_ROOT:?set to lane checkout containing offload/}"
exec 9>"$HOME/dsv41-offload/locks/gpu-00000001.lock"
flock -w 1800 9
export CUDA_VISIBLE_DEVICES=GPU-00000001-0000-0000-0000-000000000000
export KX_MXFP4_LOCKED=1
export OMP_NUM_THREADS=8
export MAX_JOBS=2
export CUDA_HOME=/usr/local/cuda-12.6
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=8.6
export TORCH_EXTENSIONS_DIR="$HOME/dsv41-offload/kx-mxfp4/extensions"
export TRITON_CACHE_DIR="$HOME/dsv41-offload/kx-mxfp4/triton-cache"
cd "$KX_MXFP4_ROOT"
exec timeout --signal=TERM --kill-after=15 840 "$HOME/dsv41-offload/e/venv/bin/python" "$@"
