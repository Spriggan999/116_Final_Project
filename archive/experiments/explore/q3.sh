cd /var/tmp/realism-94445/explore; source sets.sh; source /var/tmp/realism-94445/enc/tools/env.sh
until [ -f logs/s1.done ]; do sleep 20; done
nice -n 5 bash run.sh lz_sims tools/rep.py ex_lz1 ex_lzs3 ex_lzs1 --phases 0 7 3 13 --sets $SETS --workers 8
for n in lz1 lzs3 lzs1; do REF=k1_avg4 bash tools/cmpD.sh ${n}_avg4 ex_${n}_p0 ex_${n}_p7 ex_${n}_p3 ex_${n}_p13; done > logs/lz_cmp.txt 2>&1
echo > logs/lz.done
nice -n 5 $PY an/pass1.py /tmp/learned-94445/bin/host_rf_or_base /tmp/ex-94445/dl > logs/pass1.txt 2>&1
[ -f /tmp/ex-94445/side_fl/.done ] || { ORACLE_PAR_DEG=1.0 ORACLE_DIL=10 ORACLE_FLOW=1 nice -n 5 $PY an/side_gt.py /tmp/ex-94445/dl /tmp/ex-94445/side_fl --sets $SETS > logs/side_fl.txt 2>&1 && touch /tmp/ex-94445/side_fl/.done; }
ENC_SIDE=/tmp/ex-94445/side_fl nice -n 5 bash run.sh lk3_sims tools/rep.py host_rf_or_lk3 host_rf_or_lk3_n1 --phases 0 7 3 13 --sets $SETS --workers 8
D=""; for n in or_lk3 or_lk3_n1; do for p in 0 7 3 13; do D="$D ${n}_p$p"; done; done; REF=o_mp2t6_avg12 bash tools/cmpD.sh lk3_avg8 $D > logs/lk3_cmp.txt 2>&1
echo > logs/lk3.done
