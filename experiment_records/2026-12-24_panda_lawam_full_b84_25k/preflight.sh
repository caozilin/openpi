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
mkdir -p tmp cache
source ./env_probe.sh
sha256sum -c inputs.sha256
test "$(df -BG --output=avail . | tail -1 | tr -cd '0-9')" -gt 320
(cd "$ROOT/LaWAM"; sha256sum -c "$RUN/starvla.sha256") > official.verify
(cd "$(dirname "$(dirname "$CKPT")")"; sha256sum -c "$RUN/base.sha256") >base.verify
(cd "$DATA"; sha256sum -c "$RUN/dataset.sha256") >data.verify
wc -l official.verify base.verify data.verify
test "$(wc -l <data.verify)" -eq 4123
date
