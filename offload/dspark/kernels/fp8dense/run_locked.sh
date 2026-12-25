#!/usr/bin/env bash
set -euo pipefail
source ~/.config/dsv41/paths.sh
: "${KX_FP8DENSE_ROOT:?set to lane checkout containing offload/}"
exec 9>"$HOME/dsv41-offload/locks/gpu-00000001.lock"
flock -w 1800 9
export CUDA_VISIBLE_DEVICES=GPU-00000001-0000-0000-0000-000000000000
export KX_FP8DENSE_LOCKED=1
export OMP_NUM_THREADS=8 MAX_JOBS=2
export CUDA_HOME=/usr/local/cuda-12.6
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=8.6
export TORCH_EXTENSIONS_DIR="$HOME/dsv41-offload/kx-fp8dense/extensions"
cd "$KX_FP8DENSE_ROOT"
exec timeout --signal=TERM --kill-after=5 830 "$HOME/dsv41-offload/e/venv/bin/python" "$@"
