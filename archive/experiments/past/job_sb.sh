#!/usr/bin/env bash
# job_sb.sh NAME... : official sandbox (6 fuelzips) for past/wasm/NAME.wasm -> past/sb/NAME.log
source /var/tmp/realism-94445/enc/tools/env.sh
SB=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/msckf/sandbox_eval.py
mkdir -p /var/tmp/realism-94445/past/sb
for n in "$@"; do $PY $SB /var/tmp/realism-94445/past/wasm/$n.wasm /var/tmp/realism-94445/fuelzips/zips/*.zip --workers 6 --out /var/tmp/realism-94445/past/sb/$n > /var/tmp/realism-94445/past/sb/$n.log 2>&1; done
