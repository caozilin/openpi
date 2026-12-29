#!/bin/bash
set -eo pipefail
umask 077
cd "$(dirname "$0")"
exec 9>swan.lock
flock -n 9 || exit 73
sha256sum --quiet -c sync.sha256
test -e current
echo $$ > swan.pid
awk '{print $22}' /proc/$$/stat > swan.ticks
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=/mnt/SharedData/czl/runs/libero_mix20_balanced_singleview_7gpu_20261213/logging-runtime
PY=/home/czl/openpi/.venv/bin/python
if test ! -s swan.id; then
    "$PY" -B -c 'import secrets,string; print("".join(secrets.choice(string.ascii_lowercase+string.digits) for _ in range(8)))' >swan.id
fi
while true; do
    date
    sha256sum --quiet -c sync.sha256
    if "$PY" -B sync_resume.py publish; then
        for delay in 10 30 90; do
            sleep "$delay"
            if timeout 420 "$PY" -B sync_resume.py final; then
                date
                echo 0 > swan.exit
                exit 0
            fi
        done
    fi
    echo 'Retrying cloud readback and missing points in 120 s'
    sleep 120
done
