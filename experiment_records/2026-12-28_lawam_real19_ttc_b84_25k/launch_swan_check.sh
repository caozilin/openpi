#!/bin/bash
set -e
export PYTHONPATH=/mnt/SharedData/czl/runs/libero_mix20_balanced_singleview_7gpu_20261213/logging-runtime
exec /home/czl/openpi/.venv/bin/python -B ../cloud_check.py
