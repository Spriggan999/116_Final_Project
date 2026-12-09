cd /var/tmp/realism-94445/realforest
while [ ! -f logs/screen4.done ]; do sleep 20; done
SETS="s3-dev s3-warehouse-dev s3-forest-dev s3-warehouse-dev2 s3-forest-dev2 yaw-dev train-hard train-med r3-v7f-dev r3-v8f-dev"
bash run.sh s5_sims tools/rep.py host_rf_rf_os4 host_rf_rf_g05 --phases 0 7 --sets $SETS --workers 9
echo ALLDONE > logs/screen5.done
