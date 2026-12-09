cd /var/tmp/realism-94445/oldideas
SETS="s3-dev s3-warehouse-dev s3-forest-dev s3-warehouse-dev2 s3-forest-dev2 yaw-dev train-hard train-med r3-v7f-dev r3-v8f-dev"
for s in rsel2 rdev2; do RF_PHASE=0 bash run.sh s3_${s}_p0 tools/ev.py host_rf_c_far4 host_rf_o_mp2 host_rf_o_mp2_n1 host_rf_o_mp2px1 host_rf_o_mp2k1 host_rf_o_mp2rsc host_rf_c_far4_n1 --suite $s --workers 5 --per; done
for s in rsel2 rdev2; do RF_PHASE=50 bash run.sh s3_${s}_p50 tools/ev.py host_rf_c_far4 host_rf_o_mp2 host_rf_o_mp2_n1 host_rf_c_far4_n1 host_rf_o_rsc15 --suite $s --workers 5 --per; done
bash run.sh s3_sims_a tools/rep.py host_rf_o_mp2 --phases 3 13 --sets $SETS --workers 5
bash run.sh s3_sims_b tools/rep.py host_rf_o_mp2_n1 host_rf_o_mp2_n2 --phases 0 7 3 13 --sets $SETS --workers 5
bash run.sh s3_sims_c tools/rep.py host_rf_o_mp2px1 host_rf_o_mp2k1 host_rf_o_mp2rsc --phases 0 7 --sets $SETS --workers 5
echo ALLDONE > logs/screen3.done
