cd /var/tmp/realism-94445/oracle2; source sets.sh
P4="--phases 0 7 3 13 --sets $SETS --workers 5"
ENC_SIDE=/tmp/or2-94445/side_d10 ENC_PERT_FBIAS=0.1 bash run.sh sq_sims tools/rep.py host_rf_or_sq0 host_rf_or_sq4 host_rf_or_sq5 host_rf_or_sq0r host_rf_or_sq4r host_rf_or_sqdr $P4 --tag _f1
echo SWEEPDONE > logs/sweep.done
until [ -f logs/go_next ]; do sleep 20; done
bash logs/go_next
P="--phases 0 7 3 13 --sets $SETS --workers 5"
ENC_SIDE=/tmp/or2-94445/side_d10 bash run.sh sc0_sims tools/rep.py host_rf_or_sc1 host_rf_or_sc1_n1 $P --tag _f0
OR_IMU=/tmp/or2-94445/imu OR_CLEAN=1 bash run.sh clean_sims tools/rep.py host_rf_or_tb host_rf_or_tb_n1 $P --tag _clean
OR_IMU=/tmp/or2-94445/imu OR_BIAS=1 bash run.sh bias_sims tools/rep.py host_rf_or_tb host_rf_or_tb_n1 $P --tag _bias
OR_IMU=/tmp/or2-94445/imu bash run.sh grav_sims tools/rep.py host_rf_or_grav host_rf_or_grav_n1 $P
ENC_SIDE=/tmp/or2-94445/side_fl bash run.sh lk3_sims tools/rep.py host_rf_or_lk3 host_rf_or_lk3_n1 $P
OR_IMU=/tmp/or2-94445/imu bash run.sh v0_sims tools/rep.py host_rf_or_v0 host_rf_or_v0_n1 $P
echo ALLDONE > logs/q_c.done
