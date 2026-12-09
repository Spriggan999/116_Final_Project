cd /var/tmp/realism-94445/accuracy2; source /var/tmp/realism-94445/enc/tools/env.sh
$PY tools/rep.py host_rf_fc_far4 host_rf_c_far4 --phases 0 --sets s3-warehouse-dev s3-forest-dev real2-dev yaw-dev --keep --workers 6 > logs/bitid.txt 2>&1
$PY tools/rep.py host_rf_a2dup --phases 0 --sets s3-dev s3-warehouse-dev s3-forest-dev s3-warehouse-dev2 s3-forest-dev2 yaw-dev train-hard train-med r3-v7f-dev r3-v8f-dev --workers 6 > logs/rep_dup.txt 2>&1
for ph in 0 50; do for s in rdev2 rsel2; do RF_PHASE=$ph $PY tools/ev.py host_rf_a2dup host_rf_a2base --suite $s --workers 6 --per > logs/mv_${s}_p$ph.txt 2>&1; RF_PHASE=$ph $PY tools/ev.py host_rf_a2dup_n1 host_rf_a2base_n1 --suite $s --workers 6 --per > logs/mvn1_${s}_p$ph.txt 2>&1; done; done
echo ALLDONE > logs/f2.done
