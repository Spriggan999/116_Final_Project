#!/usr/bin/env bash
cd /var/tmp/realism-94445/learnprior/py; PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python; export VN_THREADS=3
run() { local tag=$1; shift; grep -q "\"tag\": \"$tag\"" ../logs/velnet.jsonl 2>/dev/null && return; nice $PY velnet2.py --train train,trainY --val val,valY --tag $tag "$@" 2>&1 | tail -1 | cut -c1-200; }
run tiny_p10_h16 --yawaug 1 --dropgz 1 --win 120 --h 16 --arch pool10 --steps 20000
run tiny_p20_h16 --yawaug 1 --dropgz 1 --win 120 --h 16 --arch pool20 --steps 20000
run tiny_p20_h8 --yawaug 1 --dropgz 1 --win 120 --h 8 --arch pool20 --steps 20000
run tiny_p10_h32 --yawaug 1 --dropgz 1 --win 120 --h 32 --arch pool10 --steps 20000
echo TINYDONE
