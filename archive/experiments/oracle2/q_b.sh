cd /var/tmp/realism-94445/oracle2; source sets.sh
until [ -f logs/q_a.done ]; do sleep 20; done
B="host_rf_or_dpf host_rf_or_dpf_n1 host_rf_or_dpf_n2"
ENC_SIDE=/tmp/or2-94445/side_d10 bash run.sh d_sims tools/rep.py $B --phases 0 7 3 13 --sets $SETS --workers 5 --tag _d
for su in rsel2 rdev2; do
  ENC_SIDE=/tmp/or2-94445/side_gt bash run.sh a_real_$su tools/ev.py host_rf_o_mp2t6 host_rf_or_dpf --suite $su --workers 5 --per
  ENC_SIDE=/tmp/or2-94445/side_d10 bash run.sh d_real_$su tools/ev.py host_rf_o_mp2t6 host_rf_or_dpf --suite $su --workers 5 --per
done
ENC_SIDE=/tmp/or2-94445/side_d10 ENC_PERT_BIAS=0.1 bash run.sh bp_sims tools/rep.py $B --phases 0 7 3 13 --sets $SETS --workers 5 --tag _bp
ENC_SIDE=/tmp/or2-94445/side_d10 ENC_PERT_BIAS=-0.1 bash run.sh bm_sims tools/rep.py $B --phases 0 7 3 13 --sets $SETS --workers 5 --tag _bm
ENC_SIDE=/tmp/or2-94445/side_d10 ENC_PERT_DRIFT=0.1 bash run.sh c_sims tools/rep.py $B --phases 0 7 3 13 --sets $SETS --workers 5 --tag _c
echo ALLDONE > logs/q_b.done
