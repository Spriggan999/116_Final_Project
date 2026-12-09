#!/usr/bin/env bash
# 6-episode sandbox fuel of single-member variant wasms (final/sb9.sh episodes)
P=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python; R=/var/tmp/realism-94445; X=$R/proxy
cd /home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/msckf
Z="$R/fuelzips/zips/fz-forest-sim-forest-109-000-0000.zip $R/fuelzips/zips/fz-room-sim-ProcTHOR-Train-170-0000.zip $R/fuelzips/zips/fz-warehouse-sim-warehouse-109-000-0000.zip $R/real/eps/euroc-mh/euroc-MH_01_easy-01.zip $R/real/eps/euroc-mh/euroc-MH_04_difficult-00.zip $R/real/eps/euroc-mh/euroc-MH_03_medium-00.zip"
for w in "$@"; do $P sandbox_eval.py $X/src/$w.wasm $Z --workers 2 --out /dev/shm/proxy/sb > $X/logs/sb_$w.txt 2>&1; done; echo SBV DONE
