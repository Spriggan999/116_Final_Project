#!/usr/bin/env bash
P=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python; R=/var/tmp/realism-94445
cd /home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/msckf
Z="$R/fuelzips/zips/fz-forest-sim-forest-109-000-0000.zip $R/fuelzips/zips/fz-room-sim-ProcTHOR-Train-170-0000.zip $R/fuelzips/zips/fz-warehouse-sim-warehouse-109-000-0000.zip $R/real/eps/euroc-mh/euroc-MH_01_easy-01.zip $R/real/eps/euroc-mh/euroc-MH_04_difficult-00.zip $R/real/eps/euroc-mh/euroc-MH_03_medium-00.zip"
for w in "$@"; do nice -n 10 $P sandbox_eval.py $R/final/src/$w.wasm $Z --workers 2 --out $R/final/sb/$w > $R/final/logs/sb_$w.txt 2>&1; echo DONE >> $R/final/logs/sb_$w.txt; done
