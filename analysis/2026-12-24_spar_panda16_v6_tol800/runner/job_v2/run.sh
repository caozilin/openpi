#!/bin/bash
set -euo pipefail
root=$(dirname "$(cd "$(dirname "$0")" && pwd)")
cd "$root"
test "$root" = /dev/shm/czl/spar_panda16_v6_tol800_20261224
exec 9>driver.lock
flock -n 9 || exit 2
stamp=$(date +%s)
trap 'echo "$?" > "$root/driver_$stamp.exit"' EXIT
phase(){ echo "$(date -Is) $*"|tee -a phases.log; }
test ! -e pipeline.done
test "$(cat preflight.exit)" = 0
sha256sum --quiet -c frozen.sha256 core.sha256 data.sha256
python3 -B - <<'PY'
import json,subprocess
c=json.load(open('training_request.json'))
assert subprocess.check_output(['openssl','dgst','-sha256',c['base_local_path']+'/model.safetensors'],text=True).split()[-1]==c['base_safetensors_sha256']
PY
phase verified
idle(){ nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits |awk -F, '$1<500 && $2==0{n++}END{print n}'; }
for step in {100..800..100};do
 if ! test -s "train_$step.ok";then
  need=26
  if ((step==100)); then
    need=145
    test ! -e restart/live_0.pt
  else
    test -s "archived_$((step-100)).json"
  fi
  test "$(df -B1 --output=avail . |tail -1)" -gt "$((need*1024*1024*1024))"
  for j in {1..180};do if test "$(idle)" = 8;then break;fi; sleep 5;done
  test "$(idle)" = 8
  phase training "$step"
  (export PYTHONPATH="/dev/shm/czl/think_train/lib/python3.10/site-packages:$root/code"
   export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
   export TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache" TRITON_CACHE_DIR="$root/cache/triton"
   export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
   /root/envs/rsibench-vllm/bin/torchrun --nproc_per_node=8 --master_port=29867 job/train.py "$step"
  ) >> "train_$step.log" 2>&1
 fi
 test -s "train_$step.ok"
 test -s "receipt_$step.json"
 test "$(wc -l <metrics.jsonl)" -ge "$step"
 if ((step==800));then cp receipt_800.json final_checkpoint.json;echo 0 > train.exit;fi
 for j in {1..180};do if test -f screen/screen.sha256;then break;fi;sleep 5;done
 (cd screen;sha256sum --quiet -c screen.sha256)
 if ((step>=100));then
   if ! test -s "eval/step_$step/summary.json";then
     phase evaluating "$step"
     bash screen_v2/run.sh "$step" >> "eval_$step.log" 2>&1
   fi
   test -s "eval/step_$step/summary.json"
   phase evaluated "$step"
   cat "eval/step_$step/scores.json"
 fi
 if ! test -s "archived_$step.json";then
    phase archiving "$step"
    /root/envs/rsibench-vllm/bin/python -B screen/pack.py "$step"
 fi
 test -s "archived_$step.json"
done
phase selecting_and_evaluating 800
bash screen_v2/run.sh final >> final_eval.log 2>&1
test -s final_summary.json
date -Is > pipeline.done
phase completed 800
