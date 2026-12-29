#!/bin/bash
set -eo pipefail
umask 077
cd "$(dirname "$0")"
export RUN="$PWD"
exec 9>train.lock
flock -n 9 || exit 73
test ! -e pid && test ! -e metrics.jsonl || exit 74
trap 'echo $? > "$RUN/exit.status"' EXIT
echo $$ >pid
awk '{print $22}' /proc/$$/stat >start_ticks
date
echo checking >phase
sha256sum -c request.sha256 >code.verify
sha256sum --quiet -c inputs.sha256
test "$(cat verify.exit)" = 0
test "$(wc -l <data.verify)" = 4123
test "$(df -BG --output=avail .|tail -1|tr -cd '0-9')" -gt 320
test "$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)" -gt 120
source ./env_probe.sh
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 PYTHONUNBUFFERED=1
echo waiting_gpu >phase
while true; do
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits >gpu.csv
  nvidia-smi --query-compute-apps=pid --format=csv,noheader |xargs -r ps -o user,pid,comm -p >owners
  if awk -F, '$1+0==NR-1 && $2+0<900 && $3+0<=10 {n++} END{exit NR!=7 || n!=7}' gpu.csv &&
     awk 'NR>1 && $3!="anydesk" && !($1=="lky" && $3=="soffice.bin"){exit 1}' owners; then break; fi
  sleep 20
done
mkdir outputs swanlab
touch metrics.jsonl
PYTHONPATH=/mnt/SharedData/czl/runs/libero_mix20_balanced_singleview_7gpu_20261213/logging-runtime /home/czl/openpi/.venv/bin/python -B -u record.py 9>&- >swan.log 2>&1 &
echo $! >swan.pid
echo training >phase
cd "$ROOT/LaWAM"
"$ROOT/.venv/bin/python" -m torch.distributed.run --standalone --nproc-per-node=7 "$RUN/train.py" >"$RUN/train.log" 2>&1 &
trainer=$!
echo "$trainer" >"$RUN/torchrun.pid"
wait "$trainer"
cd "$RUN"
echo auditing >phase
sha256sum -c outputs.sha256 >checkpoints.verify
for d in outputs/step_*; do (cd "$d"; sha256sum -c files.sha256) >>checkpoints.verify; done
"$ROOT/.venv/bin/python" -B audit.py --final >final_audit.json
echo completed >phase
date
