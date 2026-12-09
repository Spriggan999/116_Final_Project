cd /var/tmp/realism-94445/realforest
M="-DMAH_PRED=2 -DMAH_PRED_RTRIG=6.0f"
./bld.sh host rf_osz8 "$M -DRF_OS_ON=1 -DRF_OS_Z=8.0" & ./bld.sh host rf_osz8_n1 "$M -DRF_OS_ON=1 -DRF_OS_Z=8.0 -DDET_RR0=1" &
./bld.sh host rf_osk8 "$M -DRF_OS_ON=1 -DRF_OS_K=8.0" & ./bld.sh host rf_osk8_n1 "$M -DRF_OS_ON=1 -DRF_OS_K=8.0 -DDET_RR0=1" & wait
while [ ! -f logs/screen5.done ]; do sleep 20; done
B="host_rf_o_mp2t6 host_rf_rf_osz8 host_rf_rf_osz8_n1 host_rf_rf_osk8 host_rf_rf_osk8_n1"
for p in 0 50; do for s in rsel2 rdev2; do RF_PHASE=$p bash run.sh s6_${s}_p$p tools/ev.py $B --suite $s --workers 9; done; done
echo ALLDONE > logs/screen6.done
