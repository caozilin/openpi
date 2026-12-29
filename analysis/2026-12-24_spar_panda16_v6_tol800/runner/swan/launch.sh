#!/usr/bin/env bash
set -eu
umask 077
wrapper=/root/czl/think/cosft_episode_20261221/run_swan.sh
test "$(sha256sum "$wrapper" | cut -d' ' -f1)" = 27c87fddfcd6a40d6571b8e790448cc22c08c90fdf28658b5647464e92a1b3ba
source <(head -n 8 "$wrapper") /root/czl/think/cosft_episode_20261221/run_8gpu_2000_v2
cd "$(dirname "$0")"
if [[ "$#" == 0 ]]; then exec 8>swan.lock; flock -n 8; fi
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec /dev/shm/czl/think_train/bin/python -B -u record.py "$@"

