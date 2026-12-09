#!/usr/bin/env bash
# wasm-vs-wasm: official sandbox runs (tools/wrun.py) -> /dev/shm/proxy/wc/<tag>/<zip>/estimate.npy
P=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python; R=/var/tmp/realism-94445; X=$R/proxy; U=/home/cc/eecs116/fa26/class/eecs116-aaq/upload
S="$R/fuelzips/zips/fz-forest-sim-forest-109-000-0000.zip $R/fuelzips/zips/fz-room-sim-ProcTHOR-Train-170-0000.zip $R/fuelzips/zips/fz-warehouse-sim-warehouse-109-000-0000.zip"
E="$R/real/eps/euroc-mh/euroc-MH_01_easy-01.zip $R/real/eps/euroc-mh/euroc-MH_04_difficult-00.zip $R/real/eps/euroc-mh/euroc-MH_03_medium-00.zip"
J=()
for z in $S; do J+=("v5|$U/vins_hi_e5_k_os101_dup_mov_far4_fc1_mp2t6_os4_sfv.wasm|$z" "g1|$U/vins_hi_e5_k_os101_dup_mov_far4_fc1_mp2t6_os4_sfv_dkf1_gmf16.wasm|$z" "gF|$X/src/gF.wasm|$z" "gG1R|$X/src/gG1R.wasm|$z"); done
for z in $E; do J+=("e4k1|$U/vins_hi_e4_k_os101_dup_mov_far4_fc1_mp2t6_os4_sfv_nobase_dkf1.wasm|$z" "gF|$X/src/gF.wasm|$z" "gG1R|$X/src/gG1R.wasm|$z"); done
cd /home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/msckf
printf '%s\n' "${J[@]}" | xargs -P 12 -I{} bash -c 'IFS="|" read t w z <<< "{}"; o=/dev/shm/proxy/wc/$t/$(basename $z .zip); [ -f $o/estimate.npy ] || '"$P"' '"$X"'/tools/wrun.py $w $z $o > $o.log 2>&1 || mkdir -p $o; echo "$t $(basename $z .zip) $(tail -n1 $o.log)"'
echo WCMP DONE
