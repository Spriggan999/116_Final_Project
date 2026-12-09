#!/bin/bash
# sb.sh NAME : official sandbox fuel of vins_hibo/NAME.wasm on the 6 fuelzips -> sb_NAME.txt (3 workers)
W=/var/tmp/realism-94445/hibo
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
D=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches
[ -s $W/sb_$1.txt ] && exit 0
$PY $D/msckf/sandbox_eval.py $D/vins_hibo/$1.wasm /var/tmp/realism-94445/fuelzips/zips/*.zip --workers 3 --out $W/sbout > $W/sb_$1.tmp 2>&1 && \mv -f $W/sb_$1.tmp $W/sb_$1.txt
