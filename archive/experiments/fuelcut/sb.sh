#!/usr/bin/env bash
# sb.sh NAME: official sandbox fuel + ATE for src/NAME.wasm on 3 fuel zips + EuRoC MH_01 moving start
P=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python; R=/var/tmp/realism-94445
cd /home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/msckf
Z="$R/fuelzips/zips/fz-forest-sim-forest-109-000-0000.zip $R/fuelzips/zips/fz-room-sim-ProcTHOR-Train-170-0000.zip $R/fuelzips/zips/fz-warehouse-sim-warehouse-109-000-0000.zip $R/real/eps/euroc-mh/euroc-MH_01_easy-01.zip"
$P sandbox_eval.py $R/fuelcut/src/$1.wasm $Z --workers 3 --out $R/fuelcut/sb/$1 > $R/fuelcut/logs/sb_$1.txt 2>&1; echo DONE >> $R/fuelcut/logs/sb_$1.txt
