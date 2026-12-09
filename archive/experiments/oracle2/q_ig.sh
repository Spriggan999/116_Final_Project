cd /var/tmp/realism-94445/oracle2; source sets.sh
P="--phases 0 7 3 13 --sets $SETS --workers 5"
OR_IMU=/tmp/or2-94445/imu OR_BIAS=1 nice -n 10 bash run.sh bias_sims tools/rep.py host_rf_or_tb host_rf_or_tb_n1 $P --tag _bias
OR_IMU=/tmp/or2-94445/imu nice -n 10 bash run.sh grav_sims tools/rep.py host_rf_or_grav host_rf_or_grav_n1 $P
echo > logs/ig.done
