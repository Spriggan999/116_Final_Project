cd /var/tmp/realism-94445/explore; source sets.sh; source /var/tmp/realism-94445/enc/tools/env.sh
until [ -f logs/fm.done ]; do sleep 20; done
nice -n 5 bash run.sh pr_sims tools/rep.py ex_pr4 ex_pr3n --phases 0 7 3 13 --sets $SETS --workers 8
for n in pr4 pr3n; do REF=k1_avg4 bash tools/cmpD.sh ${n}_avg4 ex_${n}_p0 ex_${n}_p7 ex_${n}_p3 ex_${n}_p13; done > logs/pr_cmp.txt 2>&1
REF=pr3n_avg4 bash tools/cmpD.sh pr4_vs3n ex_pr4_p0 ex_pr4_p7 ex_pr4_p3 ex_pr4_p13 >> logs/pr_cmp.txt 2>&1
echo > logs/pr.done
