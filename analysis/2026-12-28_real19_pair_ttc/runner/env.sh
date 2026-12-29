run=/root/czl/runs/real19_pair_ttc_20261228
bench=/dev/shm/czl/pi05_1221_token_a800_bench6_20261226
scratch=/run/czl-pi05-real19-1228
cd "$bench"
source env.sh
cd "$run"
export PYTHONPATH="$run:$run/code/src:$run/code/packages/openpi-client/src:$run/code/scripts:$bench/site-packages"
export HF_DATASETS_CACHE="$scratch/hf" HF_DATASETS_OFFLINE=1
export JAX_COMPILATION_CACHE_DIR="$scratch/jax-cache" XDG_CACHE_HOME="$scratch/cache"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
export TMPDIR="$scratch/tmp"
unset repo
