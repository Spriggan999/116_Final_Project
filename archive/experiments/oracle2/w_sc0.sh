cd /var/tmp/realism-94445/oracle2; until grep -q DONE logs/sc0_sims.txt 2>/dev/null; do sleep 30; done
D=""; for n in or_sc1 or_sc1_n1; do for p in 0 7 3 13; do D="$D ${n}_f0_p$p"; done; done; bash tools/cmpd.sh sc0_avg8 $D
