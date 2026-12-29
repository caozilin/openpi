#!/bin/bash
set -euo pipefail
umask 077
cd /root/czl/runs/real19_pair_ttc_20261228
exec 8>prepare.lock
flock -n 8
trap 'echo $? > prepare.exit' EXIT
source env.sh
test $(df -B1 --output=avail /run|tail -1) -gt $((14*1024**3))
test $(df -B1 --output=avail .|tail -1) -gt $((43*1024**3))
test $(awk '/MemAvailable:/ {print $2}' /proc/meminfo) -gt 130000000
mkdir -p "$scratch"/{hf,tmp,jax-cache,cache} original tokens
if ! test -d code; then
  cp -r /root/czl/runs/panda_1221_tokens_6733_dp6_bs192_10k_20261226/code code
fi
cp tasktol_real_dataset.py code/src/openpi/shared/
sha256sum -c code.sha256 > code.check
(cd "$bench"; sha256sum --strict -c base.sha256) >base.check
python3 -u prepare.py
