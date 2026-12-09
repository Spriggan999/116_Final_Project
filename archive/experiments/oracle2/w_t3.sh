cd /var/tmp/realism-94445/oracle2; until [ -f logs/t3sims.done ] && [ -f logs/dkf3.done ]; do sleep 30; done
source /var/tmp/realism-94445/enc/tools/env.sh
D=""; for n in or_or_Dt3 or_or_Dt3_n1 or_or_Dt3_n2; do for p in 0 7 3 13; do D="$D ${n}_p$p"; done; done; $PY tools/avgm.py Dt3_avg12 $D
D=""; for n in or_or_t3k1 or_or_t3k1_n1 or_or_t3k1_n2; do for p in 0 7 3 13; do D="$D ${n}_p$p"; done; done; REF=Dt3_avg12 bash tools/cmpD.sh t3k1_avg12 $D
REF=D_avg12 bash tools/cmpD.sh Dt3_vsD Dt3_avg12
for n in k5 k6; do bash tools/cmpD.sh ${n}_avg4 or_or_${n}_p0 or_or_${n}_p7 or_or_${n}_p3 or_or_${n}_p13; done
