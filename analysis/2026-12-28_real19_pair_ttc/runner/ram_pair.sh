#!/bin/bash
set -euo pipefail
umask 077
cd /root/czl/runs/real19_pair_ttc_20261228
exec 9>pair.lock
flock -n 9
trap 'rc_exit=$?; echo "$(date -Is) $rc_exit" > pair.exit' EXIT
source env.sh
test "$(cat prepare.exit)" = 0 && test "$(cat check.exit)" = 0 || exit 2
sha256sum -c --quiet ram.sha256
sha256sum -c --quiet inputs.sha256
sha256sum -c --quiet run.sha256
sha256sum -c --quiet code.sha256
test ! -e launched && test ! -f original/train.pid && test ! -f tokens/train.pid || exit 4
test ! -f original/train.exit && test ! -f tokens/train.exit || exit 5
test ! -f original/metrics.jsonl && test ! -f tokens/metrics.jsonl || exit 6
python3 archive.py test > archive-test-ram.log 2>&1
python3 -Bu ram_policy.py gate pair formal
sha256sum -c --quiet ram.sha256
sha256sum -c --quiet inputs.sha256
sha256sum -c --quiet run.sha256
sha256sum -c --quiet code.sha256
python3 -Bu ram_policy.py gate pair launch
date -Is >launched
start_train(){
  local job=$1 cards=$2 pid rc
  echo "$cards" >"$job/gpus"
  CUDA_VISIBLE_DEVICES="$cards" JAX_PLATFORMS=cuda python3 -Bu ram_policy.py pi "$job" train >"$job/train.log" 2>&1 &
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
