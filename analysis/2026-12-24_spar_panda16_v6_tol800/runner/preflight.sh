#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
exec 8>prep.lock
flock -n 8
trap 'echo "$?" > "$here/preflight.exit"' EXIT
sha256sum -c --quiet core.sha256 data.sha256
echo "INPUTS VERIFIED"
test "$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits|awk -F, '$1<500 && $2==0{n++}END{print n}')" = 8
export PYTHONPATH="/dev/shm/czl/think_train/lib/python3.10/site-packages:$here/code"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export TMPDIR="$here/tmp" XDG_CACHE_HOME="$here/cache" TRITON_CACHE_DIR="$here/cache/triton"
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$here/cache/torch/kernels"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
date -Is
/root/envs/rsibench-vllm/bin/torchrun --nproc_per_node=8 --master_port=29854 code/full.py
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
date -Is
