cd /var/tmp/realism-94445/drstart
SETS="s3-dev s3-warehouse-dev s3-forest-dev s3-warehouse-dev2 s3-forest-dev2 yaw-dev train-hard train-med r3-v7f-dev r3-v8f-dev"
bash run.sh s12 tools/rep.py dr_drf dr_drf_n1 dr_drf_n2 --phases 0 7 3 13 --sets $SETS --workers ${W:-3}
echo ALLDONE > logs/sims12.done
