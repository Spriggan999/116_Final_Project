#!/bin/bash
source /var/tmp/realism-94445/enc/tools/env.sh; cd /var/tmp/realism-94445/enc
S=/tmp/claude-94445/s/485853223636/scratchpad
flock gpu.lock $PY temporal/embed_eval.py --ckpt $S/teacher-t-smoke.pt --out $S/tsmoke --n-lab 192 --n-real 64 --n-val 64 --n-ho 32 --n-realval 32 --feed-frames 150 --feed-sets real2-dev --max-flights 1 > logs/temporal-smoke-teval.log 2>&1
echo "EXIT $?" >> logs/temporal-smoke-teval.log
