#!/bin/bash
# sb.sh NAME... : official sandbox on the 6 fuel zips for solverwork/w/NAME.wasm (skips finished ones); results sb/NAME.json
cd /home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
for n in "$@"; do
  [ -f /var/tmp/realism-94445/solverwork/sb/$n.json ] && continue
  $PY msckf/sandbox_eval.py /var/tmp/realism-94445/solverwork/w/$n.wasm /var/tmp/realism-94445/fuelzips/zips/*.zip --workers 4 --out /var/tmp/realism-94445/solverwork/sb > /var/tmp/realism-94445/solverwork/sb/$n.log 2>&1
done
