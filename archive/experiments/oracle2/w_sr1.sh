cd /var/tmp/realism-94445/oracle2; until [ -f logs/sr1.done ]; do sleep 30; done
D=""; for n in or_sr1 or_sr1_n1; do for p in 0 7 3 13; do D="$D ${n}_f1_p$p"; done; done; bash tools/cmpd.sh sr1_avg8 $D
D=""; for n in or_sr1 or_sr1_n1; do for p in 0 7 3 13; do D="$D ${n}_f0_p$p"; done; done; bash tools/cmpd.sh sr1x_avg8 $D
head -4 logs/sr1_real_rsel2.txt; head -4 logs/sr1_real_rdev2.txt
