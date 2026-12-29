#!/bin/bash
set -eo pipefail
umask 077
cd "$(dirname "$0")"
test "$PWD" = "/home/czl/runs/panda_lawam_full_b84_auto_eval_1224_every3k_resume12k_1225"
test ! -e failed_launch_1
test "$(cat pid)" = 88537
test "$(cat logs/train_15000/torchrun.pid)" = 89141
test "$(cat exit.status)" = 1
test "$(cat swan.exit)" = 0
test "$(cat swan.id)" = pwjpx6yv
test ! -d outputs/step_15000
test ! -e logs/train_15000/first_batch.json
test "$(wc -l < metrics.jsonl)" = 12000
test ! -d /proc/88537 && test ! -d /proc/89141 && test ! -d /proc/88945 || exit 33
flock -n stage.lock true
flock -n swan.lock true
sha256sum --quiet -c retry.sha256
sha256sum --quiet -c launch.sha256
sha256sum --quiet -c sync.sha256
sha256sum --quiet -c resume_inputs.sha256
mkdir failed_launch_1
mv logs controller.log pid phase start_ticks exit.status current swan.pid swan.ticks swan.log swan.final.json swan.exit failed_launch_1/
date
nohup setsid bash retry.sh >controller.log 2>&1 </dev/null &
echo "controller $!"
for i in {1..20}; do if [ -s current ]; then break; fi; sleep 1; done
test -s current
nohup setsid bash sync_watch.sh >swan.log 2>&1 </dev/null &
echo "swan $!"
