#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$(realpath "$0")")/.."
(cd retry_02 && sha256sum --quiet -c retry.sha256)
cd spar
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
sha256sum --quiet -c core.sha256 data.sha256
(cd .. && sha256sum --quiet -c ram.sha256)
sha256sum --quiet -c ../retry_02/continuation.sha256
"$PY" -B ../retry_02/check_handoff.py
"$PY" -B ../retry_02/preflight_check.py
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
status WAITING_FOR_FORMAL
(cd .. && sha256sum -c --quiet ram.sha256 && python3 -Bu ram_policy.py gate spar formal)
status TRAINING
trap 'v=$?; echo "$(date -Is) $v" >queue.exit; echo "$v" > train.exit; if ((v!=0)); then status FAILED "$v";fi' EXIT
"$TORCHRUN" --standalone --nproc_per_node=8 ../retry_02/run.py formal >train.log 2>&1 &
pid=$!
echo "$pid" >train.pid
awk '{print $22}' "/proc/$pid/stat" > start_ticks
wait "$pid"
"$PY" code/verify.py final
status DONE
