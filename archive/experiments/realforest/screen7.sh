cd /var/tmp/realism-94445/realforest
M="-DMAH_PRED=2 -DMAH_PRED_RTRIG=6.0f"
./bld.sh host rf_os4_n2 "$M -DRF_OS_ON=1 -DDET_RR0=2"
EV_KEEP=1 EV_TAG=_keep bash run.sh s7_keep tools/ev.py host_rf_rf_os4 --suite rsel2 --workers 9
SETS="s3-dev s3-warehouse-dev s3-forest-dev s3-warehouse-dev2 s3-forest-dev2 yaw-dev train-hard train-med r3-v7f-dev r3-v8f-dev"
bash run.sh s7_sims_a tools/rep.py host_rf_rf_os4 --phases 3 13 --sets $SETS --workers 9
bash run.sh s7_sims_b tools/rep.py host_rf_rf_os4_n1 host_rf_rf_os4_n2 --phases 0 7 3 13 --sets $SETS --workers 9
echo ALLDONE > logs/screen7.done
