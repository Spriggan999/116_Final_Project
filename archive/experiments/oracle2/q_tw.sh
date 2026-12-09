cd /var/tmp/realism-94445/oracle2; source sets.sh
until [ -f logs/ig.done ]; do sleep 20; done
nice -n 10 bash run.sh tw_sims tools/rep.py or_or_kg or_or_kb or_or_kbg --phases 0 7 3 13 --sets $SETS --workers 5
echo > logs/tw.done
