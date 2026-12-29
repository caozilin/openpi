#!/bin/bash
set -euo pipefail
cd /root/czl/runs/real19_pair_ttc_20261228
umask 077
sha256sum -c --quiet ram.sha256
sha256sum -c --quiet inputs.sha256
sha256sum -c --quiet run.sha256
sha256sum -c --quiet code.sha256
(cd spar && sha256sum -c --quiet core.sha256)
python3 -B ram_policy.py test
python3 -B - <<'PY'
import ram_policy as r
s=r.sample()
print('HEADROOM',s,flush=True)
assert s['host']>48*r.G
for k in ['pair','spar']:
    for name in r.MOUNTS[k]:assert not (r.ROOT/name).exists()
PY
(
 source env.sh
 python3 -Bu ram_policy.py pi original probe
 python3 -Bu ram_policy.py pi tokens probe
)
(
 cd spar
 source env.sh
 export CUDA_VISIBLE_DEVICES="" LOCAL_RANK=0
 "$PY" -Bu ../ram_policy.py spar probe
)
echo "$(date -Is) RAM_PROBE_OK"
