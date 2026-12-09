#!/bin/bash
#   state runs > 5 frames: checks/state_drift.py), feed share 0.6, w_tri 2.5 (trustworthy s4 metric labels),
#   clip depth labels > 80 m ignored (MidAir far field). 3000 steps.
# Waits for the t1 pipeline (train, eval, v3b feed rerun). 45-min turns under the GPU lock.
E=/var/tmp/realism-94445/enc
source $E/tools/env.sh
export PYTHONUNBUFFERED=1
cd $E
until grep -q "EXIT" logs/temporal-eval-v3b-feeds2.log 2>/dev/null; do sleep 60; done
COMMON="--clip-bs 8 --feed-bs 3 --feed-len 24 --feed-frac 0.6 --w-tri 2.5 --clip-max-depth 80 --w-len 1.0 --lr 2e-4 --lr-base 3e-5 --warmup 200 --val-every 500 --max-minutes 45"
turns() {   # name log args...
  local name=$1 log=$2; shift 2
  while true; do
    flock $E/gpu.lock $PY temporal/ttrain.py --name $name $COMMON "$@" >> $log 2>&1
    rc=$?
    echo "$(date '+%F %T') turn ended rc=$rc" >> $log
    [ $rc -eq 3 ] || return $rc
    sleep 30
  done
}
turns teacher-t-v2a logs/temporal-train-t2a.log --steps 3000 --init-temporal ckpt/teacher-t-v1/best.pt || { echo "EXIT 2a failed" >> logs/temporal-eval-t2.log; exit 1; }
DEV=cuda VARIANTS=v3b,t_carry,t_reset5 flock $E/gpu.lock $PY temporal/checks/state_drift.py ckpt/teacher-t-v2a/best.pt r3-v7f-dev:sim-forest7-721-000-0000,yaw-dev:sim-ProcTHOR-Train-96-0000,s3-dev:sim-ProcTHOR-Train-140-0000,real2-dev:euroc-V1_01_easy-00 600 > logs/temporal-drift-t2a.log 2>&1
turns teacher-t-v2 logs/temporal-train-t2.log --steps 3000 --cov-k 3 --w-cov 1.0 --cov-pts 256 --init-temporal ckpt/teacher-t-v2a/best.pt || { echo "EXIT 2b failed" >> logs/temporal-eval-t2.log; exit 1; }
flock $E/gpu.lock $PY temporal/embed_eval.py --ckpt ckpt/teacher-t-v2/best.pt --out temporal/results/t2 --feed-frames 100000 > logs/temporal-eval-t2.log 2>&1
echo "EXIT $?" >> logs/temporal-eval-t2.log
