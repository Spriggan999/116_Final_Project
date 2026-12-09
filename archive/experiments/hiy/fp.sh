#!/usr/bin/env bash
# fp.sh: fuelprof per-frame fuel of ref os101 and the slow wasm on slow feeds, 3 at a time (after fuel.sh finishes)
cd /var/tmp/realism-94445/hiy
while kill -0 $(cat fuel.pid) 2>/dev/null; do sleep 20; done
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
FE=/tmp/learned-94445/feeds
REF=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/vins_hix/vins_hi_e5_k_os101.wasm
FEEDS="$FE/normal-dev/sim-ProcTHOR-Train-60-0000 $FE/normal-dev/sim-ProcTHOR-Train-64-0000 $FE/normal-dev2/$(ls $FE/normal-dev2 | head -1) $FE/heldout/sim-ProcTHOR-Train-192-0000 $FE/rd-warehouse-Ldefault/sim-warehouse2-224-000-0001 $FE/rd-forest-Ldefault/sim-forest2-224-000-0000"
for f in $FEEDS; do echo "$REF fp/os101 $f"; echo "w/vins_hi_e5_k_os101_slow.wasm fp/slow $f"; done | xargs -P 3 -L 1 $PY py/fp1.py > fp.log 2>&1
