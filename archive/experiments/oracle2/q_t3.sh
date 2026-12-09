cd /var/tmp/realism-94445/oracle2; source sets.sh
for su in rsel2 rdev2; do RF_PHASE=50 bash run.sh k1_real50_$su tools/ev.py g2_D or_or_k1 --suite $su --workers 7 --per; done
echo > logs/k1r50.done
bash run.sh t3_sims tools/rep.py or_or_Dt3 or_or_Dt3_n1 or_or_Dt3_n2 or_or_t3k1 or_or_t3k1_n1 or_or_t3k1_n2 --phases 0 7 3 13 --sets $SETS --workers 7
echo > logs/t3sims.done
for ph in 0 50; do for su in rsel2 rdev2; do RF_PHASE=$ph bash run.sh t3k1_real${ph}_$su tools/ev.py g2_Dt3 or_or_t3k1 --suite $su --workers 7 --per; done; done
echo > logs/t3real.done
