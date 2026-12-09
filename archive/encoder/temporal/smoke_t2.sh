#!/bin/bash
E=/var/tmp/realism-94445/enc
source $E/tools/env.sh
export PYTHONUNBUFFERED=1
cd $E
cp ckpt/teacher-t-v1/last.pt /dev/shm/t1_for_smoke.pt
flock $E/gpu.lock $PY temporal/ttrain.py --name teacher-t-smoke2 --smoke 20 --val-every 10 --no-wandb --clip-bs 8 --feed-bs 3 --feed-len 24 --cov-k 3 --init-temporal /dev/shm/t1_for_smoke.pt > logs/temporal-smoke-t2.log 2>&1
echo "EXIT $?" >> logs/temporal-smoke-t2.log
rm -f /dev/shm/t1_for_smoke.pt
rm -rf $E/ckpt/teacher-t-smoke2
