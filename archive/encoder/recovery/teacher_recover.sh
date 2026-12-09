#!/bin/bash
set -u
export PYTHONPATH="${PYTHONPATH-}"
E=/var/tmp/realism-94445/enc
cd "$E"
source tools/env.sh
export PYTHONPATH="$E/pydeps:$E:$PYTHONPATH" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
flock "$E/gpu.lock" "$PY" eval.py --ckpt ckpt/teacher-s-v0/last.pt --splits val --max-batches 12 --probes --probe-steps 400 --baselines --real /var/tmp/realism-94445/real2/feeds/sets/real2-dev --out ckpt/teacher-s-v0/report.json data.workers=2 data.batch_size=16 >> logs/eval-teacher-s-v0-recovery.log 2>&1
rc=$?
echo "evaluation exit=$rc" >> logs/eval-teacher-s-v0-recovery.log
if [ "$rc" -ne 0 ]; then exit "$rc"; fi
bash run_turn.sh configs/teacher-s-smoke-b.yaml 15 data.workers=4 train.ckpt_minutes=1 --hard-minutes 16
