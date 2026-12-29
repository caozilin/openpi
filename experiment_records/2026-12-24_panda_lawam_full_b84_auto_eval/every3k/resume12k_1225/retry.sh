#!/bin/bash
set -eo pipefail
umask 077
cd "$(dirname "$0")"
export RUN="$PWD" TRAIN=/home/czl/runs/panda_lawam_full_b84_25k_1224
exec 8>stage.lock
flock -n 8 || exit 73
test ! -e current || exit 74
test "$PWD" = "/home/czl/runs/panda_lawam_full_b84_auto_eval_1224_every3k_resume12k_1225"
while ! test -s prepare.status; do sleep 3; done
exec 7</home/czl/runs/panda_lawam_full_b84_auto_eval_1224_every3k/stage.lock
flock -w 10 7 || exit 75
test "$(cat prepare.status)" = 0
sha256sum --quiet -c launch.sha256
    sha256sum --quiet -c retry.sha256
sha256sum --quiet -c resume_inputs.sha256
test "$(wc -l < metrics.jsonl)" -eq 12000
LOG="$RUN/logs"
mkdir -p "$LOG" outputs swanlab tmp cache mpl
echo "$LOG" > current
echo $$ >pid
awk '{print $22}' /proc/$$/stat >start_ticks
trap 'echo $? > "$RUN/exit.status"' EXIT
phase() {
    date
    echo "$1"|tee "$RUN/phase"
}
phase checking
sha256sum -c request.sha256
(cd "$TRAIN"; sha256sum --quiet -c request.sha256; sha256sum --quiet -c inputs.sha256)
source "$TRAIN/env_probe.sh"
short_tmp=$(mktemp -d /home/czl/runs/p12tmp.XXXXXXXX)
export TMPDIR="$short_tmp"
printf '%s\n' "$TMPDIR" > "$RUN/tmp.path"
"$ROOT/.venv/bin/python" -B - <<'CHECK'
import multiprocessing.reduction as mp, os, tempfile
assert tempfile.gettempdir()==os.environ["TMPDIR"]
with open("config.json","rb") as fp:
    os.close(mp.DupFd(fp.fileno()).detach())
print("short TMPDIR socket test passed",flush=True)
CHECK
export PYTHONPATH="$RUN:$TRAIN:$PYTHONPATH" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
PY="$ROOT/.venv/bin/python"
(cd sim; sha256sum --quiet -c "$RUN/sim.sha256")
(cd "$DATA"; sha256sum --quiet -c "$RUN/inputs.sha256")
(cd "$ROOT/LaWAM"; sha256sum --quiet -c "$TRAIN/starvla.sha256")
(cd "$(dirname "$(dirname "$CKPT")")"; sha256sum --quiet -c "$TRAIN/base.sha256")
CUDA_VISIBLE_DEVICES="" bash sim.sh "$RUN/check.py"
wait_for_cards(){
    phase "waiting_gpu_$1"
    while true; do
        nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits > "$LOG/$1.gpu"
        nvidia-smi --query-compute-apps=pid --format=csv,noheader > "$LOG/$1.pids"
        if [[ -s "$LOG/$1.pids" ]]; then
            xargs -r ps -o user,pid,comm -p < "$LOG/$1.pids" > "$LOG/$1.owners" || { sleep 15; continue; }
        else
            echo USER > "$LOG/$1.owners"
        fi
        if awk -F, '$1+0==NR-1 && $2+0<900 && $3+0<=10 {n++} END{exit NR!=7 || n!=7}' "$LOG/$1.gpu" &&
           awk 'NR>1 && $3!="anydesk" && !($1=="lky" && $3=="soffice.bin"){exit 1}' "$LOG/$1.owners" &&
           test "$(df -BG --output=avail "$RUN"|tail -1|tr -cd '0-9')" -gt 320 &&
           test "$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)" -gt 120; then break; fi
        sleep 30
    done
    sha256sum --quiet -c request.sha256
    sha256sum --quiet -c launch.sha256
    sha256sum --quiet -c retry.sha256
}
evaluate(){
    local stage=$1
    local pass gpu p rc
    local -a pids
    for pass in 1 2; do
        wait_for_cards "eval_${stage}_$pass"
        phase "eval_${stage}_$pass"
        cd "$ROOT/LaWAM"
        pids=()
        for gpu in {0..6}; do
            CUDA_VISIBLE_DEVICES=$gpu "$PY" -B -u "$RUN/worker.py" "$gpu" "$stage" > "$LOG/$stage.$pass.gpu$gpu.log" 2>&1 &
            p=$!
            pids+=("$p")
            awk '{print $1,$22}' "/proc/$p/stat" >> "$LOG/$stage.$pass.workers"
        done
        rc=0
        for p in "${pids[@]}"; do wait "$p" || rc=1; done
        cd "$RUN"
        if [[ $rc == 0 ]]; then break; fi
    done
    test "$rc" = 0
    test "$(grep -h '^DONE ' "$LOG"/"$stage"."$pass".gpu?.log|wc -l)" = 7
    phase "auditing_$stage"
    python3 -B audit.py "$stage"
}
phase resumed_12000
previous=12000
for next in 15000 18000 21000 24000 25000; do
    wait_for_cards "train_$next"
    export RESUME_STEP="$previous" STOP_STEP="$next" SEGMENT="$LOG/train_$next"
    mkdir "$SEGMENT"
    phase "training_$next"
    cd "$ROOT/LaWAM"
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 "$PY" -m torch.distributed.run --standalone --nproc-per-node=7 "$RUN/train.py" >"$SEGMENT/train.log" 2>&1 &
    pid=$!
    echo "$pid" > "$SEGMENT/torchrun.pid"
    awk '{print $22}' "/proc/$pid/stat" > "$SEGMENT/start_ticks"
    wait "$pid"
    cd "$RUN"
    phase "checking_$next"
    CUDA_VISIBLE_DEVICES="" "$PY" -B gate.py "$next"
    evaluate "$next"
    previous=$next
done
phase selecting
python3 -B audit.py select
evaluate final
phase verifying
sha256sum -c outputs.sha256 >checkpoint.verify
sha256sum request.sha256 launch.sha256 retry.sha256 resume_inputs.sha256 handoff.json outputs.sha256 metrics.jsonl metrics_*.json weights_*.json selection.json episodes_*.json summary_*.json > results.sha256
sha256sum --quiet -c results.sha256
phase completed
