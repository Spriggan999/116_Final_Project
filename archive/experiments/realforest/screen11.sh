cd /var/tmp/realism-94445/realforest
M="-DMAH_PRED=2 -DMAH_PRED_RTRIG=6.0f"
./bld.sh host rf_tx7_n1 "$M -DTD_ON=1 -DTD_FIX=0.007 -DTD_XM=1 -DDET_RR0=1"

SETS="s3-dev s3-warehouse-dev s3-forest-dev s3-warehouse-dev2 s3-forest-dev2 yaw-dev train-hard train-med r3-v7f-dev r3-v8f-dev"
bash run.sh s11_sims tools/rep.py host_rf_rf_tx7 --phases 0 7 --sets $SETS --workers 9
for p in 50 0; do for s in rsel2 rdev2; do RF_PHASE=$p bash run.sh s11_${s}_p$p tools/ev.py host_rf_o_mp2t6 host_rf_rf_tx7 host_rf_rf_tx7_n1 --suite $s --workers 9; done; done
echo ALLDONE > logs/screen11.done
