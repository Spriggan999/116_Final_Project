cd /var/tmp/realism-94445/oracle2; until [ -f logs/sweep2.done ]; do sleep 30; done
for n in sr1 sp3 srdb sr1db; do bash tools/cmpd.sh ${n}_avg4 or_${n}_f1_p0 or_${n}_f1_p7 or_${n}_f1_p3 or_${n}_f1_p13; done
