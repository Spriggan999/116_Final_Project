cd /var/tmp/realism-94445/realforest
./bld.sh host rf_td "-DMAH_PRED=2 -DMAH_PRED_RTRIG=6.0f -DTD_ON=1 -DTD_EST=1 -DTD_MAX=0.03 -DTD_MAXP=0.03 -DTD_KI=0.3" &
./bld.sh host rf_ds3 "-DMAH_PRED=2 -DMAH_PRED_RTRIG=6.0f -DDPF_SIG=3.0" &
./bld.sh host rf_hi40 "-DMAH_PRED=2 -DMAH_PRED_RTRIG=6.0f -DDPF_ADAPT_HI=40.0" &
wait
B="host_rf_o_mp2t6 host_rf_rf_td host_rf_rf_ds3 host_rf_rf_hi40"
for s in rsel2 rdev2; do bash run.sh s1_${s}_p0 tools/ev.py $B --suite $s --workers 9 --per; done
for td in -0.007 0.007; do for s in rsel2 rdev2; do VR_TD=$td EV_TAG=_vrtd$td bash run.sh s1o_${s}_$td tools/ev.py host_rf_o_mp2t6 --suite $s --workers 9; done; done
echo ALLDONE > logs/screen1.done
