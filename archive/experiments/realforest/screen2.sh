cd /var/tmp/realism-94445/realforest
M="-DMAH_PRED=2 -DMAH_PRED_RTRIG=6.0f"
./bld.sh host rf_def "$M" & ./bld.sh host rf_g05 "$M -DDPF_SIG_GROW=0.5" & ./bld.sh host rf_g10 "$M -DDPF_SIG_GROW=1.0" & ./bld.sh host rf_ds25 "$M -DDPF_SIG=2.5" &
./bld.sh host rf_os4 "$M -DRF_OS_ON=1" & ./bld.sh host rf_os4z4 "$M -DRF_OS_ON=1 -DRF_OS_Z=4.0" & ./bld.sh host rf_hs5 "$M -DRF_HS_ON=1 -DRF_HS=0.5" &
wait
B="host_rf_o_mp2t6 host_rf_rf_def host_rf_rf_g05 host_rf_rf_g10 host_rf_rf_ds25 host_rf_rf_os4 host_rf_rf_os4z4 host_rf_rf_hs5"
for s in rsel2 rdev2; do bash run.sh s2_${s}_p0 tools/ev.py $B --suite $s --workers 9 --per; done
echo ALLDONE > logs/screen2.done
