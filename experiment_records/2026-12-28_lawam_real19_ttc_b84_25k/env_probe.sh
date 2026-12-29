source /mnt/SharedData/czl/runs/lawam70_20261217/env.sh
export CKPT=/mnt/SharedData/czl/checkpoints/lawam/pretrain/lawam_pretrain/final_model/pytorch_model.pt
export DATA=/mnt/SharedData/czl/lerobot/caozilin
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$RUN:$ROOT/LaWAM:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1 HF_HOME="$RUN/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_CACHE_PATH="$RUN/cudacache" TRITON_CACHE_DIR="$RUN/triton" TORCHINDUCTOR_CACHE_DIR="$RUN/inductor"
export TMPDIR="$RUN/tmp" XDG_CACHE_HOME="$RUN/cache" TORCH_HOME="$RUN/torch"
export ACTION7_ROOT="$RUN" OPTROOT="/home/czl/runs/lawam_real19_dual_ttc_b84_1228_optimizer" MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
