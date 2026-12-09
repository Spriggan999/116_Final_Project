cd /var/tmp/realism-94445/oldideas
B="host_rf_c_far4 host_rf_o_mp2resc host_rf_o_mp2n4 host_rf_o_mp2r6 host_rf_o_mp2resc_n1 host_rf_o_mp2n4_n1 host_rf_o_mp2r6_n1"
for s in rdev2 rsel2; do RF_PHASE=0 bash run.sh s4_${s}_p0 tools/ev.py $B --suite $s --workers 3 --per; done
echo ALLDONE > logs/screen4.done
