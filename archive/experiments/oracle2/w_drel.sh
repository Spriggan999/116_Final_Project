cd /var/tmp/realism-94445/oracle2; until grep -q DONE logs/d3_sims.txt 2>/dev/null; do sleep 30; done
for t in drel d3; do D=""; for n in or_$t or_${t}_n1; do for p in 0 7 3 13; do D="$D ${n}_d_p$p"; done; done; bash tools/cmpd.sh ${t}_avg8 $D; done
