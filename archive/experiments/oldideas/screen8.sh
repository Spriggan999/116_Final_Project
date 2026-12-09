cd /var/tmp/realism-94445/oldideas
F="-DMAH_PRED=2 -DMAH_PRED_RTRIG=6.0f"
./bld.sh host o_mp2t6_n1 "$F -DDET_RR0=1"; ./bld.sh host o_mp2t6_n2 "$F -DDET_RR0=2"
B="host_rf_c_far4 host_rf_c_far4_n1 host_rf_o_mp2t6 host_rf_o_mp2t6_n1 host_rf_o_mp2t6_n2"
for p in 50 0; do for s in rsel2 rdev2; do RF_PHASE=$p bash run.sh s8_${s}_p$p tools/ev.py $B --suite $s --workers 4 --per; done; done
echo ALLDONE > logs/screen8.done
