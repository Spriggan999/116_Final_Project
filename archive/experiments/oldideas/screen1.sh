cd /var/tmp/realism-94445/oldideas
SETS="s3-dev s3-warehouse-dev s3-forest-dev s3-warehouse-dev2 s3-forest-dev2 yaw-dev train-hard train-med r3-v7f-dev r3-v8f-dev"
C="host_rf_o_rsc15 host_rf_o_rsc10 host_rf_o_slow host_rf_o_mp2 host_rf_o_na4 host_rf_o_iad"
bash run.sh s1_sims tools/rep.py $C --phases 0 7 --sets $SETS --workers 6
for s in rdev2 rsel2; do RF_PHASE=0 bash run.sh s1_$s tools/ev.py host_rf_c_far4 $C --suite $s --workers 6 --per; done
echo ALLDONE > logs/screen1.done
