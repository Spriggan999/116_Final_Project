#!/usr/bin/env bash
cd /var/tmp/realism-94445/g2route; source /var/tmp/realism-94445/enc/tools/env.sh
$PY tools/rep.py g2_DmMP --phases 0 3 7 13 --sets s3-forest-dev s3-forest-dev2 train-med r3-v7f-dev r3-v8f-dev --workers 6 > logs/s3a.txt 2>&1
$PY tools/ev.py g2_D g2_DmMP --suite rsel2 --workers 8 --per > logs/s3_rsel2.txt 2>&1
$PY tools/ev.py g2_D g2_DmMP --suite rdev2 --workers 8 --per > logs/s3_rdev2.txt 2>&1
echo DONE >> logs/s3_rdev2.txt
