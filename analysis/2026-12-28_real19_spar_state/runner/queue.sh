#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$(realpath "$0")")"
test "$PWD" = /root/czl/runs/real19_pair_ttc_20261228/spar
exec 9>queue.lock
flock -n 9
test ! -e train.pid && test ! -e metrics.jsonl && test ! -e train.exit || exit 12
status(){
  echo "$(date -Is) $*" |tee stage.tmp
  mv stage.tmp stage
}
trap 'v=$?; echo "$(date -Is) $v" >queue.exit; if ((v!=0)); then status FAILED "$v"; fi' EXIT
source env.sh
export CUDA_VISIBLE_DEVICES=""
sha256sum --quiet -c core.sha256
status WAITING_FOR_DATA
while :; do
  count=$(find state_view/data/chunk-000 -maxdepth 1 -name 'episode_*.parquet' -type f|wc -l)
  echo "$(date -Is) received $count/380"
  if ((count==380)); then break;fi
  ((count<380))
  sleep 30
done
status CHECKING_DATA
sha256sum -c data.sha256 >data.check
"$PY" -u code/verify.py inputs
"$PY" -u code/recount.py >recount.log 2>&1
grep -q '^ENCODED 275 ' recount.log
date -Is > verified
status WAITING_FOR_PI05
until [[ -e ../original/train.exit && -e ../tokens/train.exit ]]; do sleep 30; done
"$PY" code/verify.py pair
status WAITING_FOR_RESOURCES
while :; do
  gpus=$(python3 ../select_gpus.py 8 gpu)
  test "$gpus" = 0,1,2,3,4,5,6,7
  mem=$(awk '/MemAvailable:/ {print int($2/1048576)}' /proc/meminfo)
  disk=$(df -B1 --output=avail . |tail -1)
  echo "$(date -Is) available host GiB $mem disk bytes $disk"
  if ((mem>=205 && disk>=16*1024**3)); then break;fi
  sleep 90
done
sha256sum -c --quiet core.sha256 data.sha256
# Private volatile restart store. This mount never resizes a shared filesystem.
test ! -e restart
mkdir -m 700 restart
mount -t tmpfs -o size=204G,mode=0700,nodev,nosuid,noexec tmpfs "$PWD/restart"
mountpoint -q "$PWD/restart"
test "$(findmnt -n -o FSTYPE --target "$PWD/restart")" = tmpfs
export CUDA_VISIBLE_DEVICES="$gpus"
test "$(python3 ../select_gpus.py 8 preflight)" = "$gpus"
status PREFLIGHT
rc=0
"$TORCHRUN" --standalone --nproc_per_node=8 code/full.py >preflight.log 2>&1 || rc=$?
echo "$rc" > preflight.exit
if ((rc!=0)); then exit "$rc";fi
"$PY" - <<'PY'
import json,math
from pathlib import Path
rows=[json.loads(x[7:]) for x in Path("preflight.log").read_text().splitlines() if x.startswith("UPDATE ")]
assert [r["step"] for r in rows]==[1,2,3]
assert all(math.isfinite(r["grad_norm"]) and math.isfinite(r["loss"]) for r in rows)
lens=json.loads(Path("lengths.json").read_text())["episodes"]
assert set(rows[1]["episode_ids"])=={x["episode"] for x in sorted(lens,key=lambda x:-x["total_tokens"])[:16]}
print("STRESS_VERIFIED",rows[1]["global_true_tokens"],rows[1]["peak_alloc_MiB"])
PY
status WAITING_FOR_FORMAL
test "$(python3 ../select_gpus.py 8 formal)" = "$gpus"
while (( $(awk '/MemAvailable:/ {print int($2/1048576)}' /proc/meminfo) < 205 )); do sleep 30; done
test "$(python3 ../select_gpus.py 8 formal)" = "$gpus"
status TRAINING
trap 'v=$?; echo "$(date -Is) $v" >queue.exit; echo "$v" > train.exit; if ((v!=0)); then status FAILED "$v";fi' EXIT
"$TORCHRUN" --standalone --nproc_per_node=8 code/train.py 0 >train.log 2>&1 &
pid=$!
echo "$pid" >train.pid
awk '{print $22}' "/proc/$pid/stat" > start_ticks
wait "$pid"
"$PY" code/verify.py final
status DONE
