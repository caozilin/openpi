export PYTHONPATH="/dev/shm/czl/think_train/lib/python3.10/site-packages:$PWD/code"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/cache" TRITON_CACHE_DIR="$PWD/cache/triton"
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$PWD/cache/torch/kernels"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/root/envs/rsibench-vllm/bin/python
TORCHRUN=/root/envs/rsibench-vllm/bin/torchrun
