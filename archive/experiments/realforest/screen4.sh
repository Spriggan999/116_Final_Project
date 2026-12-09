cd /var/tmp/realism-94445/realforest
M="-DMAH_PRED=2 -DMAH_PRED_RTRIG=6.0f"
./bld.sh host rf_os4_n1 "$M -DRF_OS_ON=1 -DDET_RR0=1" & ./bld.sh host rf_g05_n1 "$M -DDPF_SIG_GROW=0.5 -DDET_RR0=1" & wait
while [ ! -f logs/screen3.done ]; do sleep 20; done
B="host_rf_o_mp2t6 host_rf_o_mp2t6_n1 host_rf_rf_os4 host_rf_rf_g05 host_rf_rf_os4_n1 host_rf_rf_g05_n1"
for p in 0 50; do for s in rsel2 rdev2; do RF_PHASE=$p bash run.sh s4_${s}_p$p tools/ev.py $B --suite $s --workers 9 --per; done; done
echo ALLDONE > logs/screen4.done
