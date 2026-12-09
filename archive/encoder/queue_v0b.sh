#!/bin/bash
# after v0 is stopped: full evaluation of the v0 checkpoint (shakes out eval.py), then train v0b
E=/var/tmp/realism-94445/enc
source $E/tools/env.sh; export PYTHONPATH=$E/pydeps:$E:$PYTHONPATH PYTHONUNBUFFERED=1
cd $E
sleep 60        # let jobs that were already waiting take the lock first
flock $E/gpu.lock $PY eval.py --ckpt ckpt/teacher-s-v0/last.pt --splits val --max-batches 12 --probes --probe-steps 400 --baselines \
      --real /var/tmp/realism-94445/real2/feeds/sets/real2-dev --out ckpt/teacher-s-v0/report.json > logs/eval-teacher-s-v0.log 2>&1
sleep 30
bash run_turn.sh configs/teacher-s-smoke-b.yaml 45 --fresh
