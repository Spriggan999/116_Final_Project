cd /var/tmp/realism-94445/explore; source sets.sh; source /var/tmp/realism-94445/enc/tools/env.sh
nice -n 5 bash run.sh lk_sims tools/rep.py ex_mp1 ex_lkc ex_lkf --phases 0 7 3 13 --sets $SETS --workers 8
for n in mp1 lkc lkf; do REF=k1_avg4 bash tools/cmpD.sh ${n}_avg4 ex_${n}_p0 ex_${n}_p7 ex_${n}_p3 ex_${n}_p13; done > logs/lk_cmp.txt 2>&1
echo > logs/lk.done
