#!/bin/bash
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source /dev/shm/czl/franka_panda16_continuous_20261223/env_panda16.sh
export PYTHONPATH="$here/code:/root/czl/spar:$PYTHONPATH"
export LD_LIBRARY_PATH="/dev/shm/czl/osmesa_root/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=osmesa PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 LP_NUM_THREADS=1
exec nice -n 12 "$TASKTOL_VENV/bin/python" -u "$here/generate.py" "$@"
