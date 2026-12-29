#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
export RUN=$PWD
exec 8>verify.lock
flock -n 8 || exit 73
test ! -e verify.pid || exit 74
trap 'echo $? > "$RUN/verify.exit"' EXIT
echo $$ >verify.pid
awk '{print $22}' /proc/$$/stat >verify.ticks
mkdir -p tmp cache hf triton inductor cudacache torch
source ./env_probe.sh
sha256sum -c inputs.sha256
test "$(df -BG --output=avail . | tail -1 | tr -cd '0-9')" -gt 100
(cd "$ROOT/LaWAM"; sha256sum -c "$RUN/starvla.sha256") > official.verify
(cd "$(dirname "$(dirname "$CKPT")")"; sha256sum -c "$RUN/base.sha256") >base.verify
(cd "$DATA"; sha256sum -c "$RUN/dataset.sha256") >data.verify
wc -l official.verify base.verify data.verify
test "$(wc -l <data.verify)" -eq 468
date
"$ROOT/.venv/bin/python" -B -c 'import torch,cv2,pyarrow as pq; print(torch.__version__,cv2.__version__,pq.__version__)'
PYTHONPATH=/mnt/SharedData/czl/runs/libero_mix20_balanced_singleview_7gpu_20261213/logging-runtime /home/czl/openpi/.venv/bin/python -B -c 'import swanlab; print(swanlab.__version__)'
