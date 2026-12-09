cd /var/tmp/realism-94445/oracle2; source sets.sh
bash run.sh dkf_sims tools/rep.py or_or_k1 or_or_k2 or_or_k3 or_or_k4 --phases 0 7 3 13 --sets $SETS --workers 5
echo > logs/dkf1.done
until [ -f logs/go_dkf ]; do sleep 20; done
bash logs/go_dkf
