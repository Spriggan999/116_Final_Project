#!/bin/bash
source /var/tmp/realism-94445/enc/tools/env.sh
cd /var/tmp/realism-94445/enc
flock gpu.lock $PY temporal/embed_eval.py --ckpt ckpt/teacher-s-v3b/best.pt --out temporal/results/v3b --feed-frames 100000 > logs/temporal-eval-v3b.log 2>&1
echo "EXIT $?" >> logs/temporal-eval-v3b.log
