#!/usr/bin/env bash
set -e
N=$1; X=$2; C=/var/tmp/realism-94445/cheap/c6; R=/var/tmp/realism-94445
M=/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches
source $R/enc/tools/env.sh
B="$(cat $R/fuelwork/FLAGS_mini_lf2.txt)"
bash $M/vins_fast/mini/build_host.sh c6_$N $B $X > $C/logs/bh_$N.txt 2>&1
bash $M/vins_fast/mini/build_wasm.sh $C/w/$N.wasm $B $X > $C/logs/bw_$N.txt 2>&1
cd $M/msckf
Z="$R/fuelzips/zips/fz-room-sim-ProcTHOR-Train-170-0000.zip $R/fuelzips/zips/fz-warehouse-sim-warehouse-109-000-0000.zip $R/fuelzips/zips/fz-forest-sim-forest-109-000-0000.zip"
$PY sandbox_eval.py $C/w/$N.wasm $Z --workers 3 --out $C/sb/$N > $C/logs/sb_$N.txt 2>&1 || true
cd $C
L=$($PY -I ev.py /tmp/learned-94445/bin/host_vmini_c6_$N $N --workers 4 2>&1 | tail -1)
F=$(grep MEAN $C/logs/sb_$N.txt)
echo "$N | $F | $L | flags: $X" >> $C/sweep.txt
echo "$N done"
