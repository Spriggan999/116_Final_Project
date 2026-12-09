cd /var/tmp/realism-94445/takeoff; source /var/tmp/realism-94445/enc/tools/env.sh
until grep -q Q4DONE logs/cand_done.txt; do sleep 20; done
B="host_rf_to_base_n0 host_rf_to_ea_q65_n0 host_rf_to_ea_g5q65_n0 host_rf_to_ea_g5_n0"
for ph in 0 50; do for s in rsel2 rdev2; do RF_PHASE=$ph $PY -I tools/ev.py $B --suite $s --workers 6 --per > logs/real_${s}_p$ph.txt 2>&1; echo "$(date +%H:%M) real $s p$ph" >> logs/cand_done.txt; done; done
echo Q5DONE >> logs/cand_done.txt
