cd /var/tmp/realism-94445/oldideas
until [ -f logs/screen1.done ]; do sleep 30; done
SETS="s3-dev s3-warehouse-dev s3-forest-dev s3-warehouse-dev2 s3-forest-dev2 yaw-dev train-hard train-med r3-v7f-dev r3-v8f-dev"
bash run.sh s2_sims_a tools/rep.py host_rf_o_rsc15 --phases 3 13 --sets $SETS --workers 6
bash run.sh s2_sims_b tools/rep.py host_rf_o_rsc15_n1 host_rf_o_rsc15_n2 --phases 0 7 3 13 --sets $SETS --workers 6
bash run.sh s2_sims_c tools/rep.py host_rf_o_rsc20 host_rf_o_rsc15f5 --phases 0 7 --sets $SETS --workers 6
echo ALLDONE > logs/screen2.done
