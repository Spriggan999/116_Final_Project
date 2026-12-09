cd /var/tmp/realism-94445/explore; source sets.sh; source /var/tmp/realism-94445/enc/tools/env.sh
OR_IMU=/tmp/or2-94445/imu nice -n 5 bash run.sh v0_sims tools/rep.py host_rf_or_base host_rf_or_v0 --phases 100 200 --sets $SETS --workers 8
REF=x bash tools/cmpD.sh base_mid or_base_p100 or_base_p200 > /dev/null 2>&1
REF=base_mid bash tools/cmpD.sh v0_mid or_v0_p100 or_v0_p200 > logs/v0_cmp.txt 2>&1
echo > logs/v0.done
