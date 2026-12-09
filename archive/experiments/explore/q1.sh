cd /var/tmp/realism-94445/explore; source sets.sh
nice -n 5 bash run.sh s1_sims tools/rep.py ex_m1 ex_g6 ex_a1 ex_m07 ex_m15 --phases 0 7 3 13 --sets $SETS --workers 8
for n in m1 g6 a1 m07 m15; do REF=k1_avg4 bash tools/cmpD.sh ${n}_avg4 ex_${n}_p0 ex_${n}_p7 ex_${n}_p3 ex_${n}_p13; done > logs/s1_cmp.txt 2>&1
echo > logs/s1.done
