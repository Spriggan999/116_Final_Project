cd /var/tmp/realism-94445/explore; source sets.sh; source /var/tmp/realism-94445/enc/tools/env.sh
nice -n 5 bash run.sh k1mid_sims tools/rep.py ex_k1 --phases 100 200 --sets $SETS --workers 8
REF=base_mid bash tools/cmpD.sh k1_mid ex_k1_p100 ex_k1_p200 > logs/k1mid_cmp.txt 2>&1
REF=k1_mid bash tools/cmpD.sh v0_mid2 or_v0_p100 or_v0_p200 >> logs/k1mid_cmp.txt 2>&1
echo > logs/k1mid.done
