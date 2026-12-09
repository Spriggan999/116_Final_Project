#!/usr/bin/env bash
cd /var/tmp/realism-94445/proxy; source /var/tmp/realism-94445/enc/tools/env.sh
SETS="s3-dev train-hard s3-warehouse-dev s3-warehouse-dev2 s3-forest-dev s3-forest-dev2 yaw-dev"
nice -n 5 $PY tools/rep.py g2_v4 g2_D g2_DmMP --phases 200 400 --sets $SETS --workers 12 > logs/mov.txt 2>&1; echo DONE >> logs/mov.txt
