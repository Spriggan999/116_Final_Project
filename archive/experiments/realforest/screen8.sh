cd /var/tmp/realism-94445/realforest
while [ ! -f logs/screen7.done ]; do sleep 20; done
B="host_rf_o_mp2t6_n2 host_rf_rf_os4_n2"
for p in 0 50; do for s in rsel2 rdev2; do RF_PHASE=$p bash run.sh s8_${s}_p$p tools/ev.py $B --suite $s --workers 9; done; done
echo ALLDONE > logs/screen8.done
