cd /var/tmp/realism-94445/takeoff; source /var/tmp/realism-94445/enc/tools/env.sh
./bld.sh host eaA_n0 "-DEA_ON=1 -DEA_G=0.5 -DEA_Q=0.65 -DEA_T=100 -DDET_RR0=0"
./bld.sh host eaB_n0 "-DEA_ON=1 -DEA_G=0.5 -DEA_Q=0.65 -DEA_NOMOV=1 -DDET_RR0=0"
B="host_rf_to_base_n0 host_rf_to_ea_g5q65_n0 host_rf_to_eaA_n0 host_rf_to_eaB_n0"
for ph in 0 50; do for s in rsel2 rdev2; do RF_PHASE=$ph $PY -I tools/ev.py $B --suite $s --workers 6 --per > logs/real6_${s}_p$ph.txt 2>&1; echo "$(date +%H:%M) real6 $s p$ph" >> logs/cand_done.txt; done; done
./cand.sh eaA "-DEA_ON=1 -DEA_G=0.5 -DEA_Q=0.65 -DEA_T=100"
echo Q6DONE >> logs/cand_done.txt
