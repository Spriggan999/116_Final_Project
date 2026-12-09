#!/usr/bin/env bash
cd /var/tmp/realism-94445/g2route; source /var/tmp/realism-94445/enc/tools/env.sh
SETS="s3-warehouse-dev s3-dev train-hard yaw-dev s3-warehouse-dev2"
$PY tools/rep.py g2_DmFAR g2_DmMP g2_DmOS --phases 0 3 7 13 --sets $SETS --workers 10 > logs/s2.txt 2>&1; echo DONE >> logs/s2.txt
