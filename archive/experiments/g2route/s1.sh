#!/usr/bin/env bash
cd /var/tmp/realism-94445/g2route; source /var/tmp/realism-94445/enc/tools/env.sh
SETS="s3-dev s3-warehouse-dev s3-warehouse-dev2 s3-forest-dev s3-forest-dev2 train-hard train-med yaw-dev r3-v7f-dev r3-v8f-dev"
$PY tools/rep.py g2_v4 --phases 0 3 7 13 --sets $SETS --workers 8 > logs/s1.txt 2>&1; echo DONE >> logs/s1.txt
