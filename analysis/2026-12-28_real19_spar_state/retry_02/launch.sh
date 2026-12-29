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
test ! -e preflight.log && test ! -e preflight.exit || exit 15
export CUDA_VISIBLE_DEVICES=""
sha256sum --quiet -c core.sha256
test -s verified && grep -q '^ENCODED 275 ' recount.log
(cd .. && sha256sum -c --quiet ram.sha256)
sha256sum -c --quiet data.sha256
"$PY" ../retry_02/check_handoff.py
status WAITING_FOR_RESOURCES
(cd .. && python3 -Bu ram_policy.py gate spar preflight)
sha256sum -c --quiet core.sha256 data.sha256
"$PY" code/verify.py inputs
(cd .. && python3 -Bu ram_policy.py gate spar launch)
gpus=0,1,2,3,4,5,6,7
export CUDA_VISIBLE_DEVICES="$gpus"
test "$(python3 ../select_gpus.py 8 preflight)" = "$gpus"
status PREFLIGHT
rc=0
"$TORCHRUN" --standalone --nproc_per_node=8 ../retry_02/run.py preflight >preflight.log 2>&1 || rc=$?
echo "$rc" > preflight.exit
if ((rc!=0)); then exit "$rc";fi
"$PY" - <<'PY'
import json,math
from pathlib import Path
rows=[json.loads(x[7:]) for x in Path("preflight.log").read_text().splitlines() if x.startswith("UPDATE ")]
assert [r["step"] for r in rows]==[1,2,3]
assert "MOMENTS_VERIFIED" in Path("preflight.log").read_text()
assert rows[1]["global_episodes"]==16
assert all(r["groups"] and all(v>0 and math.isfinite(v) for v in r["groups"].values()) for r in rows[:2])
assert all(math.isfinite(r["grad_norm"]) and math.isfinite(r["loss"]) for r in rows)
lens=json.loads(Path("lengths.json").read_text())["episodes"]
assert set(rows[1]["episode_ids"])=={x["episode"] for x in sorted(lens,key=lambda x:-x["total_tokens"])[:16]}
print("STRESS_VERIFIED",rows[1]["global_true_tokens"],rows[1]["peak_alloc_MiB"])
PY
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
