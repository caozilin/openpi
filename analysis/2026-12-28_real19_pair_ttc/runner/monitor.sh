#!/bin/bash
set -eu
umask 077
cd /root/czl/runs/real19_pair_ttc_20261228
exec 8>monitor.lock;flock -n 8
while :; do
 date -Is
 nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader || true
 df -B1 / /run /dev/shm
 grep '^MemAvailable:' /proc/meminfo
 for d in original tokens spar; do
   echo "$d"
   for f in train.pid train.exit metrics.jsonl swan/logged.step;do if [[ -s "$d/$f" ]];then echo "$f";tail -1 "$d/$f";fi;done
   if [[ -d "$d/weights" ]];then du -sB1 "$d"/weights/* || true; fi
 done
 if [[ -e tokens/train.exit && -e original/train.exit && -e spar/train.exit ]]; then exit 0; fi
 sleep 1800
done
