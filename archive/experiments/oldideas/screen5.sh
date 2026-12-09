cd /var/tmp/realism-94445/oldideas
until [ -f logs/screen3.done ]; do sleep 30; done
SETS="s3-dev s3-warehouse-dev s3-forest-dev s3-warehouse-dev2 s3-forest-dev2 yaw-dev train-hard train-med r3-v7f-dev r3-v8f-dev"
bash run.sh s5_sims_j tools/rep.py host_rf_o_jg host_rf_o_mp2jg --phases 0 7 --sets $SETS --workers 5
bash run.sh s5_sims_j2 tools/rep.py host_rf_o_mp2jg --phases 3 13 --sets $SETS --workers 5
bash run.sh s5_sims_j3 tools/rep.py host_rf_o_mp2jg_n1 host_rf_o_mp2jg_n2 --phases 0 7 3 13 --sets $SETS --workers 5
bash run.sh s5_sims_a tools/rep.py host_rf_o_rsc15 --phases 3 13 --sets $SETS --workers 5
bash run.sh s5_sims_b tools/rep.py host_rf_o_rsc15_n1 host_rf_o_rsc15_n2 --phases 0 7 3 13 --sets $SETS --workers 5
echo ALLDONE > logs/screen5.done
