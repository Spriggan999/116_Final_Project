cd /var/tmp/realism-94445/oldideas
until [ -f logs/screen4.done ]; do sleep 30; done
B="host_rf_c_far4 host_rf_o_jg host_rf_o_mp2jg host_rf_o_mp2jg_n1 host_rf_o_mp2jg_n2"
for s in rdev2 rsel2; do RF_PHASE=0 bash run.sh s6_${s}_p0 tools/ev.py $B --suite $s --workers 3 --per; done
for s in rdev2 rsel2; do RF_PHASE=50 bash run.sh s6_${s}_p50 tools/ev.py $B --suite $s --workers 3 --per; done
echo ALLDONE > logs/screen6.done
