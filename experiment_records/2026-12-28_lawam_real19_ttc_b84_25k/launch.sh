#!/bin/bash
set -eo pipefail
umask 077
cd "$(dirname "$0")"
export RUN=$PWD MODE=$1
case "$MODE" in trial|production) ;; *) exit 72;; esac
exec 9>"$RUN/train.lock"
flock -n 9 || exit 73
export WORK="$RUN/$MODE"
mkdir "$WORK"
trap 'echo $? > "$WORK/exit.status"' EXIT
echo $$ >"$WORK/pid"
awk '{print $22}' /proc/$$/stat >"$WORK/start_ticks"
date
echo checking >"$WORK/phase"
sha256sum -c request.sha256 >"$WORK/code.verify"
sha256sum --quiet -c inputs.sha256
test "$(cat verify.exit)" = 0
test "$(wc -l <data.verify)" = 468
source ./env_probe.sh
test "$(df -BG --output=avail .|tail -1|tr -cd '0-9')" -gt 85
test "$(df -BG --output=avail "$OPTROOT"|tail -1|tr -cd '0-9')" -gt 110
test "$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)" -gt 105
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 PYTHONUNBUFFERED=1
if [ "$MODE" = production ]; then
    test "$(cat trial/exit.status)" = 0
    test "$(cat trial/phase)" = completed
fi
cd "$WORK"
echo waiting_gpu >phase
while true; do
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits >gpu.csv
  nvidia-smi --query-compute-apps=pid --format=csv,noheader |xargs -r ps -o user,pid,comm -p >owners
  if awk -F, '$1+0==NR-1 && $2+0<900 && $3+0<=10 {n++} END{exit NR!=7 || n!=7}' gpu.csv &&
     awk 'NR>1 && !($1=="zt" && $3=="anydesk"){exit 1}' owners; then break; fi
  sleep 15
done
mkdir outputs probes "$OPTROOT/$MODE"
touch metrics.jsonl
if [ "$MODE" = production ]; then
    mkdir swanlab
    PYTHONPATH=/mnt/SharedData/czl/runs/libero_mix20_balanced_singleview_7gpu_20261213/logging-runtime /home/czl/openpi/.venv/bin/python -B -u "$RUN/record.py" 9>&- >swan.log 2>&1 &
    echo $! >swan.pid
fi
echo training >phase
cd "$ROOT/LaWAM"
"$ROOT/.venv/bin/python" -m torch.distributed.run --standalone --nproc-per-node=7 "$RUN/train.py" >"$WORK/train.log" 2>&1 &
trainer=$!
echo "$trainer" >"$WORK/torchrun.pid"
wait "$trainer"
cd "$WORK"
echo auditing >phase
sha256sum -c outputs.sha256 >checkpoints.verify
for d in outputs/step_* "$OPTROOT/$MODE"/step_*; do (cd "$d"; sha256sum -c files.sha256) >>checkpoints.verify; done
"$ROOT/.venv/bin/python" -B "$RUN/audit.py" >final_audit.json
echo completed >phase
date
