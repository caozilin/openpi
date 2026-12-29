#!/bin/bash
set -eu
RUN=$(cd "$(dirname "$0")" && pwd)
cd "$RUN/sim"
L=/mnt/SharedData/czl/runs/libero_singleview15k_ipopt_400_20261213
export LD_LIBRARY_PATH="$L/native/usr/lib:$L/native/usr/lib/x86_64-linux-gnu"
export PYTHONPATH="$RUN/extra:$RUN/sim" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export NUMBA_CACHE_DIR="$RUN/cache" MPLCONFIGDIR="$RUN/mpl"
exec "$L/sim-env/bin/python" -u "$@"
