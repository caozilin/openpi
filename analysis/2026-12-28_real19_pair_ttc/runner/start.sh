#!/bin/bash
set -euo pipefail
umask 077
cd /root/czl/runs/real19_pair_ttc_20261228
exec 9>pair.lock
flock -n 9
trap 'rc_exit=$?; echo "$(date -Is) $rc_exit" > pair.exit' EXIT
source env.sh
test "$(cat prepare.exit)" = 0 && test "$(cat check.exit)" = 0 || exit 2
sha256sum -c inputs.sha256 >inputs.check
sha256sum -c code.sha256 >code.final.check
sha256sum original/effective-config.json tokens/effective-config.json pairing.json original/normalization/caozilin/*/norm_stats.json tokens/normalization/caozilin/*/norm_stats.json > run.sha256
test ! -e launched
test "$(df -B1 --output=avail .|tail -1)" -gt $((43*1024**3))
test "$(df -B1 --output=avail /run|tail -1)" -gt $((5*1024**3))
test "$(awk '/MemAvailable/ { print $2 }' /proc/meminfo)" -gt 125000000
test ! -d original/checkpoints && test ! -d tokens/checkpoints || exit 3
python3 archive.py test > archive-test.log 2>&1
devices=$(python3 select_gpus.py 8 gpu)
test "$devices" = 0,1,2,3,4,5,6,7
date -Is >launched
start_train(){
  local job=$1 cards=$2 pid rc
  echo "$cards" >"$job/gpus"
  CUDA_VISIBLE_DEVICES="$cards" JAX_PLATFORMS=cuda python3 -u pair.py train "$job" >"$job/train.log" 2>&1 &
  pid=$!
  echo "$pid" >"$job/train.pid"
  awk '{print $22}' "/proc/$pid/stat" >"$job/start_ticks"
  echo "$(date -Is) $job $pid $cards"
  rc=0
  wait "$pid" || rc=$?
  echo "$rc" >"$job/train.exit"
  echo "$(date -Is) $job $rc"
  return "$rc"
}
start_train original 0,1,2,3 &
p0=$!
start_train tokens 4,5,6,7 &
p1=$!
rc=0
wait "$p0" || rc=$?
wait "$p1" || rc=$?
exit "$rc"
