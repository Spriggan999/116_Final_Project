cd /var/tmp/realism-94445/explore; source sets.sh; source /var/tmp/realism-94445/enc/tools/env.sh
nice -n 5 bash run.sh mg_sims tools/rep.py ex_mg25 --phases 100 200 0 7 --sets $SETS --workers 8
REF=k1_mid bash tools/cmpD.sh mg25_mid ex_mg25_p100 ex_mg25_p200 > logs/mg_cmp.txt 2>&1
REF=k1_p07 bash tools/cmpD.sh mg25_p07 ex_mg25_p0 ex_mg25_p7 >> logs/mg_cmp.txt 2>&1
echo > logs/mg.done
