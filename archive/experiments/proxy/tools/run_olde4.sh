#!/usr/bin/env bash
cd /var/tmp/realism-94445/proxy; source /var/tmp/realism-94445/enc/tools/env.sh
SETS="s3-dev s3-warehouse-dev s3-warehouse-dev2 s3-forest-dev s3-forest-dev2 train-hard train-med yaw-dev"
PX_RES=/var/tmp/realism-94445/proxy/res_old nice -n 5 $PY tools/rep.py sf_px_e4k1 sf_px_e4k1_n1 sf_px_e4t3k1 sf_px_e4t3k1_n1 --phases 0 3 7 13 --sets $SETS --workers 6 > logs/olde4.txt 2>&1; echo DONE >> logs/olde4.txt
