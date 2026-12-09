cd /var/tmp/realism-94445/takeoff; source /var/tmp/realism-94445/enc/tools/env.sh
for ph in 0 50; do RF_PHASE=$ph $PY -I tools/ev.py host_rf_to_base_n0 host_rf_to_eaA_n0 --suite rtest2 --workers 6 --per > logs/rtest2_p$ph.txt 2>&1; done
P=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python; R=/var/tmp/realism-94445
cd /home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/msckf
Z="$R/fuelzips/zips/fz-forest-sim-forest-109-000-0000.zip $R/fuelzips/zips/fz-room-sim-ProcTHOR-Train-170-0000.zip $R/fuelzips/zips/fz-warehouse-sim-warehouse-109-000-0000.zip $R/real/eps/euroc-mh/euroc-MH_01_easy-01.zip"
$P sandbox_eval.py $R/takeoff/src/to_eaA.wasm $Z --workers 4 --out $R/takeoff/sb > $R/takeoff/logs/sb_eaA.txt 2>&1
echo Q8DONE >> $R/takeoff/logs/cand_done.txt
