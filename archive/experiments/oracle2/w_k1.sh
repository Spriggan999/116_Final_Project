cd /var/tmp/realism-94445/oracle2; until [ -f logs/dkf2.done ]; do sleep 30; done
head -4 logs/k1_real_rsel2.txt; head -4 logs/k1_real_rdev2.txt
D=""; for n in or_or_k1 or_or_k1_n1 or_or_k1_n2; do for p in 0 7 3 13; do D="$D ${n}_p$p"; done; done; bash tools/cmpD.sh k1_avg12 $D
