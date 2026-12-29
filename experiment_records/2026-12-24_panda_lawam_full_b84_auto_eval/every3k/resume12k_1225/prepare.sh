#!/bin/bash
set -eo pipefail
umask 077
export RUN="$PWD" TRAIN=/home/czl/runs/panda_lawam_full_b84_25k_1224 PRIOR=/home/czl/runs/panda_lawam_full_b84_auto_eval_1224_every3k
test "$RUN" = "/home/czl/runs/panda_lawam_full_b84_auto_eval_1224_every3k_resume12k_1225"
exec 9>prepare.lock
flock -n 9
test ! -e current
trap 'echo $? > prepare.status' EXIT
exec 7<"$PRIOR/stage.lock"
flock -n 7
date
test "$(df -BG --output=avail .|tail -1|tr -cd '0-9')" -gt 420
(cd "$PRIOR"
sha256sum -c - <<'SHA'
c070a3bedcbe13c2c96e4da87eafd8cf6435a583e2710ede3e5563baac78bf25  request.sha256
82c7405d97a54093502988ea48564c1f79b0a7821568358c4f8b2985feaaf595  metrics.jsonl
SHA
sha256sum --quiet -c request.sha256
cp request.sha256 $(awk '{print $2}' request.sha256) handoff.json outputs.sha256 "$RUN/"
for step in 3000 6000 9000 12000; do
 cp "summary_$step.json" "episodes_$step.json" "metrics_$step.json" "$RUN/"
 if [ "$step" != 12000 ]; then cp "weights_$step.json" "$RUN/"; fi
done
head -12000 metrics.jsonl > "$RUN/metrics.jsonl")
mkdir -p tmp cache mpl outputs probes episodes/{dataset,mini_random}
ln -s "$PRIOR/extra" extra
ln -s "$PRIOR/sim" sim
for n in 06000 09000 12000; do ln -s "$PRIOR/outputs/step_$n" outputs/; done
for n in {3500..12000..500}; do ln -s "$PRIOR/probes/$n" probes/; done
for g in dataset mini_random; do for n in 3000 6000 9000 12000; do ln -s "$PRIOR/episodes/$g/$n" "episodes/$g/"; done; done
sha256sum --quiet -c request.sha256
sha256sum --quiet -c outputs.sha256
source "$TRAIN/env_probe.sh"
export PYTHONPATH="$RUN:$TRAIN:$PYTHONPATH" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=""
PY="$ROOT/.venv/bin/python"
"$PY" -B preflight.py
"$PY" -B gate.py 12000
python3 -B - <<'PY'
from common import *
p=Path(os.environ['PRIOR'])
assert read(R/'weights_12000.json')['sha']==read(p/'weights_12000.json')['sha']
assert checkpoint(12000).resolve()==(p/'outputs/step_12000').resolve()
for n in [3000,6000,9000,12000]:
 s=read(R/f'summary_{n}.json')
 f=R/f'episodes_{n}.json'
 assert digest(f)==s['episodes_sha'] and s['model_sha']==read(R/f'weights_{n}.json')['sha'] and s['plan_sha']==digest(R/'plan.json')
 for g,rows in read(f).items():
  assert len(rows)==40 and sum(x['success'] for x in rows)==s['groups'][g]['success']
  for x in rows:
   assert digest(root(g,n)/x['task']/str(x['seed'])/'result.json')==x['hashes']['receipt']
print('prior receipts passed 320')
PY
sha256sum request.sha256 metrics.jsonl outputs.sha256 handoff.json summary_*.json episodes_*.json weights_*.json metrics_*.json > resume_inputs.sha256
date
