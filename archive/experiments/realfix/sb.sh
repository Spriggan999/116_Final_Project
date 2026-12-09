#!/usr/bin/env bash
# sandbox fuel + ATE (official runner) for refw / ms3z wasm on 3 fuel zips + one EuRoC moving start
P=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python; R=/var/tmp/realism-94445
cd /home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/msckf
Z="$R/fuelzips/zips/fz-forest-sim-forest-109-000-0000.zip $R/fuelzips/zips/fz-room-sim-ProcTHOR-Train-170-0000.zip $R/fuelzips/zips/fz-warehouse-sim-warehouse-109-000-0000.zip $R/real/eps/euroc-mh/euroc-MH_01_easy-01.zip"
for w in refw ms3z; do $P sandbox_eval.py $R/realfix/src/$w.wasm $Z --workers 3 --out $R/realfix/sb/$w > $R/realfix/logs/sb_$w.txt 2>&1; done
echo DONE >> $R/realfix/logs/sb_ms3z.txt
