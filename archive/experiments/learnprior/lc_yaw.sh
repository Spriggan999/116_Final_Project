#!/usr/bin/env bash
cd /var/tmp/realism-94445/learnprior/py; PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
T=${T:-train,trainY}; V=${V:-val,valY}
run() { local tag=$1; shift; grep -q "\"tag\": \"$tag\"" ../logs/velnet.jsonl 2>/dev/null && return; nice $PY velnet2.py --train $T --val $V --tag $tag "$@" 2>&1 | tail -1 | cut -c1-200; }
run ya_w60 --yawaug 1 --win 60 --h 64 --steps 20000
run ya_w60_ngz --yawaug 1 --dropgz 1 --win 60 --h 64 --steps 20000
run ya_w120_ngz --yawaug 1 --dropgz 1 --win 120 --h 128 --steps 30000
run ya_w200_ngz --yawaug 1 --dropgz 1 --win 200 --h 128 --steps 30000
for fr in 0.03 0.1 0.3; do run yalc_f${fr}_s0 --yawaug 1 --dropgz 1 --frac $fr --win 60 --h 64 --steps 20000; done
echo YADONE
