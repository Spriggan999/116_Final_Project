cd /var/tmp/realism-94445/takeoff; source /var/tmp/realism-94445/enc/tools/env.sh
until grep -q Q6DONE logs/cand_done.txt; do sleep 20; done
./cand.sh basefr "" "4 5" "5 11"
./cand.sh eaAfr "-DEA_ON=1 -DEA_G=0.5 -DEA_Q=0.65 -DEA_T=100" "4 5" "5 11"
B="host_rf_to_base_n0 host_rf_to_eaA_n0"
for s in rsel2 rdev2; do RF_PHASE=25 $PY -I tools/ev.py $B --suite $s --workers 6 --per > logs/real7_${s}_p25.txt 2>&1; done
echo Q7DONE >> logs/cand_done.txt
