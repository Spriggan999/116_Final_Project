cd /var/tmp/realism-94445/oracle2; until grep -q DONE logs/dco_sims.txt 2>/dev/null; do sleep 30; done
for n in or_dco or_dco_s1 or_dco_s4 or_dco_p1; do bash tools/cmpd.sh ${n}_avg4 ${n}_p0 ${n}_p7 ${n}_p3 ${n}_p13; done
