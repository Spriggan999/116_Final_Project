cd /var/tmp/realism-94445/oracle2; until grep -q DONE logs/sc2_sims.txt 2>/dev/null; do sleep 30; done
D=""; for n in or_sc1 or_sc1_n1; do for p in 0 7 3 13; do D="$D ${n}_f1_p$p"; done; done; bash tools/cmpd.sh sc1_avg8 $D
D=""; for n in or_sc2 or_sc2_n1; do for p in 0 7 3 13; do D="$D ${n}_f2_p$p"; done; done; bash tools/cmpd.sh sc2_avg8 $D
