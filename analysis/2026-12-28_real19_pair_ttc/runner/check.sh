#!/bin/bash
set -euo pipefail
umask 077
cd /root/czl/runs/real19_pair_ttc_20261228
exec 7>check.lock
flock -n 7
trap 'echo $? > check.exit' EXIT
source env.sh
test "$(cat prepare.exit)" = 0
python3 -u pair.py check original
python3 -u pair.py check tokens
