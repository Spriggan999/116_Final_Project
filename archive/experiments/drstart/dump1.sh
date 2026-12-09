cd /var/tmp/realism-94445/drstart
B="host_rf_rf_os4 host_rf_rf_os4_n1 host_rf_rf_os4_n2"
for p in 0 50; do for s in rsel2 rdev2; do EV_CK=1 RF_PHASE=$p bash run.sh d1_${s}_p$p tools/ev.py $B --suite $s --workers 6 --per; done; done
echo ALLDONE > logs/dump1.done
