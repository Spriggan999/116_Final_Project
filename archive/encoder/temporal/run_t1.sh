#!/bin/bash
# temporal teacher v1 training turns under the GPU lock (resumes from ckpt/teacher-t-v1/last.pt); then the full embedding eval.
E=/var/tmp/realism-94445/enc
source $E/tools/env.sh
export PYTHONUNBUFFERED=1
cd $E
while true; do
  flock $E/gpu.lock $PY temporal/ttrain.py --name teacher-t-v1 --steps 14000 --clip-bs 8 --feed-bs 3 --feed-len 24 --w-tri 1.0 --max-minutes 45 >> logs/temporal-train-t1.log 2>&1
  rc=$?
  echo "$(date '+%F %T') turn ended rc=$rc" >> logs/temporal-train-t1.log
  [ $rc -eq 3 ] || break
  sleep 30
done
[ $rc -eq 0 ] && flock $E/gpu.lock $PY temporal/embed_eval.py --ckpt ckpt/teacher-t-v1/best.pt --out temporal/results/t1 --feed-frames 100000 > logs/temporal-eval-t1.log 2>&1
echo "EXIT $?" >> logs/temporal-eval-t1.log
