cd /var/tmp/realism-94445/oracle2; source sets.sh
export ENC_SIDE=/tmp/or2-94445/side_gt
bash run.sh a_sims tools/rep.py host_rf_or_dpf host_rf_or_dpf_n1 host_rf_or_dpf_n2 --phases 0 7 3 13 --sets $SETS --workers 5 --tag _a
echo ALLDONE > logs/q_a.done
