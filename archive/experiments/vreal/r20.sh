#!/usr/bin/env bash
# sandbox fuel (official runner) on the 6 fuel zips + a repeated-frame variant
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
SB=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/msckf/sandbox_eval.py
V=/var/tmp/realism-94445/vreal
until grep -q DONE $V/r19.txt && grep -q DONE $V/r17.txt; do sleep 15; done
cd $V; mkdir -p fuel
for w in tdduph duph tdn03; do $PY $SB $V/$w.wasm /var/tmp/realism-94445/fuelzips/zips/*.zip /dev/shm/vreal_fz/*.zip --workers 2 --out fuel/$w > fuel/$w.log 2>&1; done
$PY $SB /var/tmp/realism-94445/wasm/vins_hi_e5_k_os101.wasm /dev/shm/vreal_fz/*.zip --workers 1 --out fuel/os101dup > fuel/os101dup.log 2>&1
echo DONE > fuel/DONE
