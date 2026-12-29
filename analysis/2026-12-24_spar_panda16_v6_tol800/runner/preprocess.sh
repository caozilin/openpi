#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec 7>prepare.lock
flock -n 7
test ! -e training_request.json
sha256sum --quiet -c replay.sha256 build.sha256
(cd labels1221 && sha256sum --quiet -c ../labels.sha256)
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
export PYTHONPATH="/dev/shm/czl/think_train/lib/python3.10/site-packages:$PWD/code"
py=/root/envs/rsibench-vllm/bin/python
nice -n 10 "$py" -B -u build_view.py
nice -n 10 "$py" -B -u token_check.py
echo 'Preprocess complete'
