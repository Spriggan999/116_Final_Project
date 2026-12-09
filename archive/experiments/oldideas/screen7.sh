cd /var/tmp/realism-94445/oldideas
until [ -f logs/screen6.done ]; do sleep 30; done
SETS="s3-dev s3-warehouse-dev s3-forest-dev s3-warehouse-dev2 s3-forest-dev2 yaw-dev train-hard train-med r3-v7f-dev r3-v8f-dev"
B="host_rf_c_far4 host_rf_o_mp2t3 host_rf_o_mp2t6 host_rf_o_mp2k5"
for s in rsel2 rdev2; do RF_PHASE=0 bash run.sh s7_${s}_p0 tools/ev.py $B --suite $s --workers 3 --per; done
bash run.sh s7_sims tools/rep.py host_rf_o_mp2t3 host_rf_o_mp2t6 host_rf_o_mp2k5 --phases 0 7 --sets $SETS --workers 3
echo ALLDONE > logs/screen7.done
