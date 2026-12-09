#!/bin/bash
# same objective as 2a; then the full eval on the FINAL checkpoint (last.pt: the clip val score does not see the feed-depth fix).
E=/var/tmp/realism-94445/enc
source $E/tools/env.sh
export PYTHONUNBUFFERED=1
cd $E
COMMON="--clip-bs 8 --feed-bs 3 --feed-len 24 --feed-frac 0.6 --w-tri 2.5 --clip-max-depth 80 --w-len 1.0 --lr 2e-4 --lr-base 3e-5 --warmup 200 --val-every 500 --max-minutes 45"
while true; do
  flock $E/gpu.lock $PY temporal/ttrain.py --name teacher-t-v2 $COMMON --steps 3000 --cov-k 3 --w-cov 1.0 --cov-pts 256 --init-temporal ckpt/teacher-t-v2a/best.pt >> logs/temporal-train-t2.log 2>&1
  rc=$?
  echo "$(date '+%F %T') turn ended rc=$rc" >> logs/temporal-train-t2.log
  [ $rc -eq 3 ] || break
  sleep 30
done
[ $rc -eq 0 ] || { echo "EXIT train failed" >> logs/temporal-eval-t2.log; exit 1; }
DEV=cuda VARIANTS=v3b,t_carry,t_reset5 flock $E/gpu.lock $PY temporal/checks/state_drift.py ckpt/teacher-t-v2/last.pt r3-v7f-dev:sim-forest7-721-000-0000,yaw-dev:sim-ProcTHOR-Train-96-0000,s3-dev:sim-ProcTHOR-Train-140-0000 600 > logs/temporal-drift-t2.log 2>&1
flock $E/gpu.lock $PY temporal/embed_eval.py --ckpt ckpt/teacher-t-v2/last.pt --out temporal/results/t2 --feed-frames 100000 > logs/temporal-eval-t2.log 2>&1
echo "EXIT $?" >> logs/temporal-eval-t2.log
