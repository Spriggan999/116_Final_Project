#!/bin/bash
# after the t1 pipeline: re-run v3b feed stats (adds motion read-out metrics) with the saved v3b probes
source /var/tmp/realism-94445/enc/tools/env.sh; cd /var/tmp/realism-94445/enc
until grep -q "EXIT" logs/temporal-eval-t1.log 2>/dev/null; do sleep 60; done
cp temporal/results/v3b/embed_eval.json temporal/results/v3b/embed_eval.before_motion.json
flock gpu.lock $PY temporal/embed_eval.py --ckpt ckpt/teacher-s-v3b/best.pt --out temporal/results/v3b --feeds-only --feed-frames 100000 > logs/temporal-eval-v3b-feeds2.log 2>&1
echo "EXIT $?" >> logs/temporal-eval-v3b-feeds2.log
