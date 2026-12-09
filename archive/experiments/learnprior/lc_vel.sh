#!/usr/bin/env bash
# learning curves of the velocity net (scene fraction, flights-per-scene fraction), val = val,valY
cd /var/tmp/realism-94445/learnprior/py; PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
T=${T:-train,trainY}; V=${V:-val,valY}
run() { local tag=$1; shift; grep -q "\"tag\": \"$tag\"" ../logs/velnet.jsonl 2>/dev/null && return; $PY velnet2.py --train $T --val $V --tag $tag "$@" 2>&1 | tail -1 | cut -c1-200; }
for seed in 0 1; do for fr in 0.03 0.1 0.3 1.0; do run lc_f${fr}_s$seed --frac $fr --seed $seed --steps 20000 --win 60 --h 64; done; done
for seed in 0 1; do run lc_q0.1_s$seed --fflights 0.1 --seed $seed --steps 20000 --win 60 --h 64; run lc_q0.3_s$seed --fflights 0.3 --seed $seed --steps 20000 --win 60 --h 64; done
echo LCDONE
