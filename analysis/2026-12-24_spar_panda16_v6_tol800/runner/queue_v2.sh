#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test "$PWD" = /dev/shm/czl/spar_panda16_v6_tol800_20261224
exec 7>queue.lock
flock -n 7 || exit 2
stamp=$(date +%s)
trap 'echo $? > queue_"$stamp".exit' EXIT
old=/run/czl-spar-p16-full-1224
phase(){ echo "$(date -Is) $*"; }
sha256sum --quiet -c patch.sha256 queue.sha256 check.sha256 frozen.sha256 core.sha256 replay.sha256 build.sha256
test ! -e pipeline.done
phase waiting_for_validation
while ! test -s check/check_v2.exit;do sleep 15;done
test "$(cat check/check_v2.exit)" = 0
test -s check/verified.json
phase waiting_for_v5_full_evaluations
until test -s "$old/pipeline.done" && ! systemctl is-active --quiet czl-spar-p16-final700-1224;do sleep 20;done
python3 -B - <<'PY'
import json,hashlib
from pathlib import Path
old=Path('/run/czl-spar-p16-full-1224')
prior=json.loads((old/'dataset_comparison.json').read_bytes())
for name,step in [('random',500),('dataset',700)]:
    a=prior[name]
    assert a['best']==step and a['full_episodes']==800 and a['reused']==40 and a['additional']==760
    f=old/f'{name}_full/step_{step}/summary.json'
    s=json.loads(f.read_bytes())
    assert len(s['cases'])==800 and len(set((e['task'],e['seed']) for e in s['cases']))==800
    assert s['checkpoint_sha256']==a['checkpoint_sha256']
    assert s['successes']==sum(r['success'] for r in s['cases'])==a['full_successes']
assert len((old/'metrics.jsonl').read_bytes().splitlines())==700
assert json.load(open('check/verified.json'))['reset_checks']==1600
assert hashlib.sha256((old/'training_request.json').read_bytes()).hexdigest()==json.load(open('training_request.json'))['parent_sha256']
PY
phase waiting_for_eight_idle_gpus
idle(){ nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits |awk -F, '$1<500 && $2==0{n++}END{print n}'; }
until test "$(idle)" = 8;do sleep 20;done
df -h /dev/shm /run
nvidia-smi --query-gpu=index,gpu_name,memory.used,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
test "$(df -B1 --output=avail .|tail -1)" -gt "$((145*1024*1024*1024))" || test -e train_100.ok
mkdir -p /run/czl-spar-v6-1224
bash screen_v2/run.sh --check
if ! test -s preflight.exit;then
 phase preflight
 bash preflight.sh >>preflight.log 2>&1
fi
test "$(cat preflight.exit)" = 0
python3 -B - <<'PY'
import json,math
rows=[json.loads(l[7:]) for l in open('preflight.log') if l.startswith('UPDATE ')]
assert len(rows)==3
L=json.load(open('lengths.json'))['episodes']
assert sorted(rows[1]['episode_ids'])==sorted(sorted(range(800),key=lambda i:L[i]['total_tokens'],reverse=True)[:16])
assert all(math.isfinite(x['loss']) and math.isfinite(x['grad_norm']) for x in rows)
assert all(rows[0][k]==v for k,v in json.load(open('expected.json'))[0].items())
PY
phase swanlab
(cd swan;sha256sum --quiet -c swan.sha256)
if ! test -s swan/finished.step && ! systemctl is-active --quiet czl-spar-v6-swan-1224;then
 systemd-run --unit=czl-spar-v6-swan-1224 --working-directory="$PWD" -p Restart=on-failure -p RestartSec=90s /bin/bash -c 'exec bash swan/launch.sh >>swan.log 2>&1'
fi
phase train_and_evaluate
bash job_v2/run.sh >>driver.log 2>&1
test -s pipeline.done
phase complete
