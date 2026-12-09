#!/bin/bash
# sb.sh NAME [workers]: official sandbox fuel of w/NAME.wasm on the 6 fuelzips -> sb/NAME.txt
cd /var/tmp/realism-94445/router
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
T=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/msckf/sandbox_eval.py
[ -s sb/$1.txt ] && exit 0
$PY $T w/$1.wasm /var/tmp/realism-94445/fuelzips/zips/*.zip --workers ${2:-3} --out /var/tmp/realism-94445/router/sbout > sb/$1.tmp 2>&1 && \mv -f sb/$1.tmp sb/$1.txt
