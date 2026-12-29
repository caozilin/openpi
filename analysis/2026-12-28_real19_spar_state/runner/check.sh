#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
source env.sh
export CUDA_VISIBLE_DEVICES=""
"$PY" code/selftest.py
"$PY" code/grouping.py
"$PY" -c 'import full,torch;assert hasattr(torch._C,"_host_emptyCache");print("Full trainer imports OK")'
