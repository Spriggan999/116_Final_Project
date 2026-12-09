#!/usr/bin/env bash
# sb.sh NAME : sandbox fuel+ATE of w/NAME.wasm on 3 fuel zips + EuRoC MH_01 -> logs/sb_NAME.txt
R=/var/tmp/realism-94445; P=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
cd /home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/msckf
Z="$R/fuelzips/zips/fz-forest-sim-forest-109-000-0000.zip $R/fuelzips/zips/fz-room-sim-ProcTHOR-Train-170-0000.zip $R/fuelzips/zips/fz-warehouse-sim-warehouse-109-000-0000.zip $R/real/eps/euroc-mh/euroc-MH_01_easy-01.zip"
$P sandbox_eval.py $R/goats/w/$1.wasm $Z --workers ${W:-4} --out $R/goats/sb > $R/goats/logs/sb_$1.txt 2>&1
