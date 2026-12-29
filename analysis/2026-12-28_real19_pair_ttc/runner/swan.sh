#!/bin/bash
set -eu
umask 077
base=$(dirname "$(realpath "$0")")
job=$1
action=${2:-run}
[[ "$job" = tokens || "$job" = original || "$job" = spar ]]
wrapper=/root/czl/think/cosft_episode_20261221/run_swan.sh
test "$(sha256sum "$wrapper" | cut -d' ' -f1)" = 27c87fddfcd6a40d6571b8e790448cc22c08c90fdf28658b5647464e92a1b3ba
source <(head -n 8 "$wrapper") /root/czl/think/cosft_episode_20261221/run_8gpu_2000_v2 >/dev/null 2>&1
cd "$base"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ "$action" == "--verify" ]]; then exec /dev/shm/czl/think_train/bin/python -B -u swan.py "$job" --verify; fi
exec 8>"$job/swan.lock"; flock -n 8
exec /dev/shm/czl/think_train/bin/python -B -u swan.py "$job"
