#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 8>sequence.lock
flock -n 8 || exit 2
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR=/dev/shm/czl/spar_panda16_v6_tol800_20261224/tmp
mkdir -p "$TMPDIR"
export VLLM_RPC_BASE_PATH="$TMPDIR"
exec /dev/shm/czl/tasktol/venv/bin/python -u sequence.py "$@"
