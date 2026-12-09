#!/usr/bin/env bash
# fuel.sh: official sandbox (6 fuelzips, 3 workers) for the slow wasm(s), then fuelprof on slow feeds (3 parallel). resumable via outputs
cd /var/tmp/realism-94445/hiy
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
SB=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/msckf/sandbox_eval.py
for w in vins_hi_e5_k_os101_slow vins_hi_e5_k_os101_slow_rt; do
  [ -s sb/$w.log ] && grep -q MEAN sb/$w.log || $PY $SB w/$w.wasm /var/tmp/realism-94445/fuelzips/zips/*.zip --workers 3 --out /var/tmp/realism-94445/hiy/sb/out > sb/$w.log 2>&1
done
